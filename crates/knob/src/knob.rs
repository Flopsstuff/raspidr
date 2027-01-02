//! The service: the port of `Knob` in src/knob.py. One loop, one thread — it sleeps until a pin changes, the
//! assistant writes to the socket, the battery task reports, or a long press comes due.

use std::error::Error;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use gpiocdev::tokio::AsyncRequest;
use tokio::process::{Child, Command};
use tokio::signal::unix::{signal, SignalKind};
use tokio::sync::mpsc::{unbounded_channel, UnboundedSender};
use tokio::sync::Notify;
use tokio::time::{sleep, sleep_until, timeout, Instant};

use crate::config::{self, Config};
use crate::gauge::Gauge;
use crate::gpio::{self, mono_ns, Input};
use crate::inputs::{Button, Gesture};
use crate::log;
use crate::powerlog::PowerLog;
use crate::ring::{Overlay, RingHandle};
use crate::spi::SpiRing;
use crate::server::{Event, Server};
use crate::sound::Sounds;
use crate::state::{self, State};
use crate::volume::{self, Volume, LEVELS};

const BATTERY_POLL: Duration = Duration::from_secs(60);
/// Reads in a row under the shutdown voltage before the poweroff: a load dip mustn't power it off.
const SHUTDOWN_READS: u32 = 3;
const TICK_GAP: Duration = Duration::from_millis(150);
/// The volume goes to the state file this long after the last step: one write per turn of the knob, not per detent.
const SAVE_DELAY: Duration = Duration::from_secs(2);

pub struct Options {
    /// Watch and talk to the assistant, but change nothing: no volume, no sounds, no ring, no state file, no poweroff.
    pub dry: bool,
    pub socket: PathBuf,
    /// The project directory (the one with `sounds/`).
    pub root: PathBuf,
}

type Reading = Option<(f64, f64)>;

struct Knob {
    dry: bool,
    ring: RingHandle,
    volume: Volume,
    sounds: Sounds,
    server: Server,
    state: PathBuf,
    awake: bool,
    /// When to write the state file because the volume changed.
    save_at: Option<Instant>,
    /// The level the state file holds (0-based): what the mixer has, unless the restore at start failed — then
    /// still the level to restore, so that an unrelated save (the wake word switch) doesn't replace it with the
    /// maximum the mixer was left at. A change of the volume that the mixer takes moves it.
    remembered: usize,
    power_log: Option<PowerLog>,
    soc: Option<f64>,
    volts: Option<f64>,
    low: bool,
    config: Config,
    under: u32, // reads in a row below the shutdown voltage
    charging: bool,
    battery_sent: Option<String>,
    battery_now: Arc<Notify>,
    tick: Option<Child>,
    tick_t: Instant,
}

/// Reads the gauge at start, every BATTERY_POLL and right after `now` is notified (charger plugged in / out).
/// Its own task: a read with retries takes ~0.3 s, up to ~10 s when the gauge is silent, and the loop must keep
/// answering the knob.
async fn battery_task(readings: UnboundedSender<Reading>, now: Arc<Notify>) {
    let mut gauge = Gauge::new();
    loop {
        if readings.send(gauge.read().await).is_err() {
            return;
        }
        let _ = timeout(BATTERY_POLL, now.notified()).await;
    }
}

impl Knob {
    fn wake_line(&self) -> &'static str {
        if self.awake { "wake on" } else { "wake off" }
    }

    fn volume_line(&self) -> String {
        format!("volume {} {LEVELS}", self.volume.level + 1)
    }

    /// The charge is unknown when the gauge doesn't answer; the charger pin is always known.
    fn battery_line(&self) -> String {
        let soc = self.soc.map_or("unknown".to_string(), |soc| format!("{soc:.0}"));
        format!("battery {soc} {}", if self.charging { "charger" } else { "battery" })
    }

    /// To the assistant (it tells Hermes), only when the rounded charge or the power source changed.
    fn send_battery(&mut self) {
        let line = self.battery_line();
        if self.battery_sent.as_deref() != Some(&line) {
            self.server.send(&line);
            self.battery_sent = Some(line);
        }
    }

    fn show_volume(&mut self, bump: bool) {
        self.ring.overlay(Overlay::Volume { level: self.volume.level + 1, levels: LEVELS, bump });
    }

    async fn on_event(&mut self, event: Event) {
        match event {
            Event::Connected(id, tx) => {
                self.server.add(id, tx);
                log!("[KNOB] the assistant connected");
                for line in [self.wake_line().to_string(), self.battery_line(), self.volume_line()] {
                    self.server.send_to(id, &line);
                }
            }
            Event::Line(line) => self.on_line(&line).await,
            Event::Disconnected(id) => {
                self.server.remove(id);
                log!("[KNOB] the assistant disconnected");
                self.ring.set_mode("off");
            }
        }
    }

    async fn on_line(&mut self, line: &str) {
        let (cmd, arg) = line.split_once(' ').unwrap_or((line, ""));
        match cmd {
            "mode" => {
                self.ring.set_mode(arg);
            }
            // the voice model's `mute_microphone`: the same switch as the long press, with its sound and ring
            "wake" if arg == "on" || arg == "off" => {
                log!("[KNOB] the assistant asks for the microphone {arg}");
                if (arg == "on") != self.awake {
                    self.toggle();
                }
            }
            "volume" => {
                // from the assistant (the voice model's tool): the bar on the ring, no tick — it says so itself
                let Some(wanted) = volume::wanted(arg, self.volume.level) else { return };
                let moved = self.volume.set(wanted).await;
                if moved {
                    self.volume_changed();
                }
                self.show_volume(!moved);
                let level = self.volume.level + 1;
                log!("[KNOB] volume {level}/{LEVELS} (asked {arg}){}", if moved { "" } else { " — no change" });
                // `asked` marks the answer to this request: a report of a turn on its way must not pass for it
                self.server.send(&format!("{} asked", self.volume_line()));
            }
            _ => {}
        }
    }

    async fn gesture(&mut self, gesture: Gesture) {
        match gesture {
            Gesture::Press => {
                log!("[KNOB] press");
                self.server.send("press");
            }
            Gesture::Double => {
                log!("[KNOB] double click");
                self.server.send("double");
                self.show_battery();
            }
            Gesture::Long => self.toggle(),
        }
    }

    /// The mixer took a new level: that is the one to remember, written once the knob has come to rest.
    fn volume_changed(&mut self) {
        self.remembered = self.volume.level;
        self.save_at = Some(Instant::now() + SAVE_DELAY);
    }

    /// The wake word switch and the volume, for the next start.
    fn save_state(&mut self) {
        self.save_at = None;
        if self.dry {
            return;
        }
        let state = State { awake: self.awake, volume: Some(self.remembered + 1) };
        if let Err(e) = state::save(&self.state, &state) {
            log!("[KNOB] can't save {}: {e}", self.state.display());
        }
    }

    /// Wake word and microphone off / on.
    fn toggle(&mut self) {
        self.awake = !self.awake;
        self.save_state();
        self.sounds.play(if self.awake { "wake_on" } else { "wake_off" });
        self.ring.overlay(if self.awake { Overlay::WakeOn } else { Overlay::WakeOff });
        self.ring.set_muted(!self.awake);
        self.server.send(self.wake_line());
        log!("[KNOB] wake word {}", if self.awake { "on" } else { "OFF" });
    }

    async fn turn(&mut self, delta: i32) {
        let moved = self.volume.step(delta).await;
        if moved {
            self.volume_changed();
        }
        self.show_volume(!moved); // every step restarts the overlay: the bar holds while turning
        if !self.ring.quiet() {
            let tick_done = self.tick.as_mut().map_or(true, |tick| !matches!(tick.try_wait(), Ok(None)));
            if !moved {
                self.sounds.play("bump");
            } else if self.tick.is_none() || (tick_done && self.tick_t.elapsed() >= TICK_GAP) {
                self.tick = self.sounds.play(if delta > 0 { "tick_up" } else { "tick_down" });
                self.tick_t = Instant::now();
            }
        }
        log!("[KNOB] volume {}/{LEVELS}{}", self.volume.level + 1, if moved { "" } else { " — limit" });
        self.server.send(&self.volume_line());
    }

    async fn on_battery(&mut self, reading: Reading) {
        if let Some(power_log) = self.power_log.as_mut() {
            power_log.record(reading, self.charging);
        }
        self.soc = reading.map(|(soc, _)| soc);
        self.volts = reading.map(|(_, volts)| volts);
        self.send_battery();
        self.check_shutdown().await;
        let limit = if self.low { self.config.low_battery_off() } else { self.config.low_battery };
        // an unknown charge changes nothing: a gauge that didn't answer is no reason to call the battery fine
        let low = !self.charging && self.soc.map_or(self.low, |soc| soc < limit);
        if low != self.low {
            self.low = low;
            self.ring.set_low_battery(low);
            if low {
                self.sounds.play("battery_low");
                log!("[BAT] low battery: {:.0}%", self.soc.unwrap_or(0.0));
            } else {
                log!("[BAT] battery OK");
            }
        }
    }

    async fn check_shutdown(&mut self) {
        let Some(volts) = self.volts else {
            return; // no read — neither a reason to power off nor to reset the count
        };
        let limit = self.config.shutdown_volts;
        if self.charging || volts >= limit {
            if self.under > 0 {
                log!("[BAT] {volts:.2} V — poweroff cancelled");
            }
            self.under = 0;
            return;
        }
        self.under += 1;
        log!("[BAT] {volts:.3} V < {limit:.2} V on battery ({}/{SHUTDOWN_READS})", self.under);
        if self.under >= SHUTDOWN_READS {
            self.shutdown(volts).await;
        }
    }

    /// Battery empty: say goodbye on the ring and with sound, then a clean poweroff (sudo without a password).
    async fn shutdown(&mut self, volts: f64) {
        log!("[BAT] battery empty ({volts:.2} V) — powering off");
        self.ring.overlay(Overlay::Power { plugged: false, forever: true });
        self.sounds.play_wait("battery_low").await;
        self.sounds.play_wait("power_off").await;
        sleep(Duration::from_millis(500)).await;
        self.save_state();
        if self.dry {
            log!("[BAT] dry run — staying on");
            self.under = 0;
            return;
        }
        let _ = Command::new("sudo").args(["-n", "systemctl", "poweroff"]).status().await;
    }

    fn show_battery(&mut self) {
        let Some(soc) = self.soc else {
            self.sounds.play("bump");
            log!("[BAT] charge unknown — the UPS doesn't answer");
            return;
        };
        self.ring.overlay(Overlay::Battery { soc });
        self.sounds.play("battery");
        log!("[BAT] charge {soc:.0}%{}", if self.charging { ", charging" } else { "" });
    }

    fn power_changed(&mut self, charging: bool) {
        if charging == self.charging {
            return; // bounced back
        }
        self.charging = charging;
        self.ring.overlay(Overlay::Power { plugged: charging, forever: false });
        self.sounds.play(if charging { "power_on" } else { "power_off" });
        log!("{}", if charging { "[BAT] charger plugged in" } else { "[BAT] charger unplugged — on battery" });
        self.battery_now.notify_one();
    }
}

pub async fn run(opts: Options) -> Result<(), Box<dyn Error>> {
    let (req, mut decoder) = gpio::open()?;
    let mut button = Button::default();
    if gpio::button_down(&req)? {
        button.edge(true, mono_ns());
    }
    let charging = gpio::charging(&req)?;
    let req = AsyncRequest::new(req);

    // the ring is ours alone: in a dry run it stays with whoever drives it now
    let ring_output = if opts.dry {
        None
    } else {
        match SpiRing::open() {
            Ok(ring) => Some(Box::new(ring) as Box<dyn crate::ring::Output>),
            Err(e) => {
                log!("[LED] ring unavailable: {e}");
                None
            }
        }
    };
    let state = state::path();
    let saved = state::load(&state);
    // the sound card's boot script leaves the speaker at its maximum: put back what the user had
    let mut volume = Volume::read(opts.dry).await;
    let mixer = volume.level;
    let wanted = saved.volume.filter(|level| (1..=LEVELS).contains(level)).map(|level| level - 1);
    let restored = match wanted {
        Some(level) if level != mixer && !opts.dry => volume.set(level as i64).await,
        _ => false,
    };
    let (server, mut events) = Server::listen(&opts.socket)?;
    let battery_now = Arc::new(Notify::new());
    let (readings_tx, mut readings) = unbounded_channel();
    let config = Config::load(&opts.root);
    let mut knob = Knob {
        dry: opts.dry,
        ring: RingHandle::start(ring_output),
        volume,
        sounds: Sounds::new(&opts.root, opts.dry),
        server,
        awake: saved.awake,
        state,
        save_at: None,
        remembered: wanted.unwrap_or(mixer),
        power_log: if opts.dry { None } else { config::power_log(&opts.root).map(PowerLog::new) },
        soc: None,
        volts: None,
        low: false,
        config,
        under: 0,
        charging,
        battery_sent: None,
        battery_now: battery_now.clone(),
        tick: None,
        tick_t: Instant::now(),
    };
    knob.ring.set_muted(!knob.awake);
    log!(
        "[KNOB] volume {}/{LEVELS}{}, wake word {}, socket {}; power: {}; low battery under {}%, poweroff under {:.2} V{}",
        knob.volume.level + 1,
        match wanted {
            _ if restored => format!(" (restored, the mixer was at {}/{LEVELS})", mixer + 1),
            Some(level) if level != mixer && !opts.dry => format!(" (NOT restored to {}/{LEVELS}: the mixer refused)", level + 1),
            _ => String::new(),
        },
        if knob.awake { "on" } else { "OFF" },
        opts.socket.display(),
        if charging { "charger" } else { "battery" },
        config.low_battery,
        config.shutdown_volts,
        if opts.dry { " — DRY RUN: nothing is changed" } else { "" },
    );
    tokio::spawn(battery_task(readings_tx, battery_now));

    let mut term = signal(SignalKind::terminate())?;
    let mut int = signal(SignalKind::interrupt())?;
    loop {
        // the only timer of the knob itself: armed while the button is held and not yet a long press
        let long_press = button.deadline().map(|at| Instant::now() + Duration::from_nanos(at.saturating_sub(mono_ns())));
        let save_at = knob.save_at;
        tokio::select! {
            // in this order: after a stall (amixer, a goodbye sound) a release that is already queued must be
            // seen before the long-press timer, or a short press would turn into a long one
            biased;
            edge = req.read_edge_event() => match decoder.decode(&edge?) {
                Some(Input::Step(delta)) => knob.turn(delta).await,
                Some(Input::Button { down, t_ns }) => {
                    if let Some(gesture) = button.edge(down, t_ns) {
                        knob.gesture(gesture).await;
                    }
                }
                Some(Input::Power { charging }) => knob.power_changed(charging),
                None => {}
            },
            _ = sleep_until(long_press.unwrap_or_else(Instant::now)), if long_press.is_some() => {
                if let Some(gesture) = button.timeout(mono_ns()) {
                    knob.gesture(gesture).await;
                }
            }
            Some(event) = events.recv() => knob.on_event(event).await,
            Some(reading) = readings.recv() => knob.on_battery(reading).await,
            _ = sleep_until(save_at.unwrap_or_else(Instant::now)), if save_at.is_some() => knob.save_state(),
            _ = term.recv() => break,
            _ = int.recv() => break,
        }
    }
    if knob.save_at.is_some() {
        knob.save_state(); // a volume change still waiting for its write
    }
    knob.ring.close().await;
    Ok(())
}
