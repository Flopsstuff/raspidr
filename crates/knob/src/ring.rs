//! The LED ring: 7 WS2812B, LED 0 in the center, 1..6 around it. The port of `Ring` in src/leds.py.
//!
//! `Ring` is the pure part — what to show at a given moment (checked against leds.py in tests/golden/scenario.txt).
//! `RingHandle` + the task behind it do the drawing: they render only while something moves (a mode animation,
//! an overlay, a fade-out) at 25 FPS, and sleep with no timer at all while the ring is static.

use std::time::Duration;

use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver, UnboundedSender};
use tokio::sync::oneshot;
use tokio::time::{sleep_until, Instant};

use crate::frames::{self, Outer, Rgb, OFF};

pub const MODES: [&str; 7] = ["off", "greet", "listen", "think", "think_long", "speak", "error"];
/// The voice is playing: its volume is the feedback, no ticks on top.
const QUIET_MODES: [&str; 2] = ["greet", "speak"];
const MUTED_DOT: Rgb = (160, 0, 0);
const LOW_BATTERY: Rgb = (255, 70, 0);
const BADGE_LED: usize = 0; // the outer LED of the badge
const FADE_S: f64 = 0.4;
const FRAME: Duration = Duration::from_millis(40); // 25 FPS, only while animating

pub type Frame = [Rgb; 7];

/// Knob feedback drawn instead of the mode's outer LEDs until it runs out.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Overlay {
    WakeOn,
    WakeOff,
    /// `level` 1..=levels; `bump` — the knob hit the end of the range.
    Volume { level: usize, levels: usize, bump: bool },
    Battery { soc: f64 },
    /// Charger plugged in / unplugged; `forever` repeats it until the power goes (the empty-battery goodbye).
    Power { plugged: bool, forever: bool },
}

impl Overlay {
    fn frame(&self, t: f64) -> Option<Outer> {
        match *self {
            Overlay::WakeOn => frames::wake_on(t),
            Overlay::WakeOff => frames::wake_off(t),
            Overlay::Volume { level, levels, bump } => frames::volume(level, levels, t, bump),
            Overlay::Battery { soc } => frames::battery(soc, t),
            Overlay::Power { plugged, forever: false } => frames::power(plugged, t),
            Overlay::Power { plugged, forever: true } => frames::power(plugged, t.rem_euclid(1.2)),
        }
    }
}

fn scale(px: Rgb, k: f64) -> Rgb {
    ((px.0 as f64 * k) as u8, (px.1 as f64 * k) as u8, (px.2 as f64 * k) as u8)
}

/// What the ring shows. Times are seconds on any steady clock.
pub struct Ring {
    mode: &'static str,
    mode_start: f64,
    over: Option<(Overlay, f64)>,
    badge: Option<Rgb>,
    status: Rgb,
    last: Frame,
    fade_from: Frame,
}

impl Ring {
    pub fn new() -> Self {
        Self { mode: "off", mode_start: 0.0, over: None, badge: None, status: OFF, last: [OFF; 7], fade_from: [OFF; 7] }
    }

    pub fn set_mode(&mut self, mode: &'static str, now: f64) {
        if mode != self.mode {
            self.fade_from = self.last;
            self.mode = mode;
            self.mode_start = now;
        }
    }

    pub fn overlay(&mut self, overlay: Overlay, now: f64) {
        self.over = Some((overlay, now));
    }

    /// A steady color on BADGE_LED over any animation.
    pub fn set_badge(&mut self, color: Option<Rgb>) {
        self.badge = color;
    }

    /// The center LED.
    pub fn set_status(&mut self, color: Rgb) {
        self.status = color;
    }

    /// The frame for `now`; it becomes the one the next fade-out starts from.
    pub fn frame(&mut self, now: f64) -> Frame {
        let (mode, t) = (self.mode, now - self.mode_start);
        if mode == "error" && t >= 0.9 {
            self.set_mode("off", now);
        }
        let mut outer: Outer = if mode == "off" {
            let k = 0f64.max(1.0 - t / FADE_S);
            std::array::from_fn(|i| scale(self.fade_from[i + 1], k))
        } else {
            let frame = frames::mode(mode, t);
            if t < 0.15 {
                frame.map(|px| scale(px, t / 0.15)) // soft fade-in
            } else {
                frame
            }
        };
        if let Some((overlay, start)) = self.over {
            match overlay.frame(now - start) {
                Some(frame) => outer = frame,
                None => self.over = None,
            }
        }
        if let Some(badge) = self.badge {
            let px = &mut outer[BADGE_LED];
            *px = (px.0.max(badge.0), px.1.max(badge.1), px.2.max(badge.2));
        }
        let mut frame = [self.status; 7];
        frame[1..].copy_from_slice(&outer);
        self.last = frame;
        frame
    }

    /// True while the picture changes with time — a mode animation, an overlay or a fade-out in progress.
    /// False: the last frame stays until the next command, nothing to wake up for.
    pub fn animating(&self, now: f64) -> bool {
        self.over.is_some() || self.mode != "off" || now - self.mode_start < FADE_S
    }
}

enum Command {
    Mode(&'static str),
    Overlay(Overlay),
    Muted(bool),
    LowBattery(bool),
    Close(oneshot::Sender<()>),
}

/// Where frames go: the SPI ring on the Pi.
pub trait Output: Send + 'static {
    fn show(&mut self, frame: &Frame);
}

/// The knob's side of the ring. Commands never block: the task behind draws on its own, so the ring keeps
/// moving while the knob waits for `amixer` or a goodbye sound.
pub struct RingHandle {
    tx: UnboundedSender<Command>,
    mode: &'static str,
}

impl RingHandle {
    /// Starts the ring task on the current runtime. Without an output (no SPI) the ring only keeps its state.
    pub fn start(output: Option<Box<dyn Output>>) -> Self {
        let (tx, rx) = unbounded_channel();
        tokio::spawn(task(rx, output));
        Self { tx, mode: "off" }
    }

    /// False for a name that is not a ring mode.
    pub fn set_mode(&mut self, mode: &str) -> bool {
        let Some(mode) = MODES.iter().find(|m| **m == mode) else { return false };
        self.mode = mode;
        let _ = self.tx.send(Command::Mode(mode));
        true
    }

    pub fn quiet(&self) -> bool {
        QUIET_MODES.contains(&self.mode)
    }

    pub fn overlay(&self, overlay: Overlay) {
        let _ = self.tx.send(Command::Overlay(overlay));
    }

    /// The dim red center while the wake word is off.
    pub fn set_muted(&self, muted: bool) {
        let _ = self.tx.send(Command::Muted(muted));
    }

    /// The steady amber LED of a low battery.
    pub fn set_low_battery(&self, low: bool) {
        let _ = self.tx.send(Command::LowBattery(low));
    }

    /// Dark ring, then the task ends.
    pub async fn close(&self) {
        let (done, wait) = oneshot::channel();
        if self.tx.send(Command::Close(done)).is_ok() {
            let _ = wait.await;
        }
    }
}

async fn task(mut commands: UnboundedReceiver<Command>, mut output: Option<Box<dyn Output>>) {
    let epoch = Instant::now();
    let now = || epoch.elapsed().as_secs_f64();
    let mut ring = Ring::new();
    let mut shown: Option<Frame> = None;
    let mut draw = |ring: &mut Ring, at: f64| {
        let frame = ring.frame(at);
        if shown != Some(frame) {
            shown = Some(frame);
            if let Some(out) = output.as_mut() {
                out.show(&frame);
            }
        }
    };
    draw(&mut ring, now()); // a dark ring from the start, whatever was left on it
    let mut next = Instant::now() + FRAME;
    let mut was_animating = false;
    loop {
        let animating = ring.animating(now());
        if was_animating && !animating {
            draw(&mut ring, now()); // the last frame of a fade-out: fully dark, not almost
        }
        was_animating = animating;
        tokio::select! {
            command = commands.recv() => {
                let at = now();
                match command {
                    Some(Command::Mode(mode)) => ring.set_mode(mode, at),
                    Some(Command::Overlay(overlay)) => ring.overlay(overlay, at),
                    Some(Command::Muted(muted)) => ring.set_status(if muted { MUTED_DOT } else { OFF }),
                    Some(Command::LowBattery(low)) => ring.set_badge(low.then_some(LOW_BATTERY)),
                    Some(Command::Close(done)) => {
                        if let Some(out) = output.as_mut() {
                            out.show(&[OFF; 7]);
                        }
                        let _ = done.send(());
                        return;
                    }
                    None => return,
                }
                draw(&mut ring, at);
                if !animating {
                    next = Instant::now() + FRAME; // waking up: the frame clock starts here
                }
            }
            _ = sleep_until(next), if animating => {
                draw(&mut ring, now());
                next = (next + FRAME).max(Instant::now()); // no catching up after a stall
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frames::tests::parse_pixels;

    fn mode_name(name: &str) -> &'static str {
        MODES.iter().find(|m| **m == name).copied().unwrap()
    }

    fn color(arg: &str) -> Option<Rgb> {
        (arg != "-").then(|| parse_pixels(arg)[0])
    }

    /// The scenario recorded from leds.Ring on a fake clock: same commands at the same moments, same frames.
    #[test]
    fn ring_matches_leds_py() {
        let golden = include_str!("../tests/golden/scenario.txt");
        let mut ring = Ring::new();
        let mut frames = 0;
        for line in golden.lines() {
            let mut words = line.split(' ');
            let kind = words.next().unwrap();
            let now: f64 = words.next().unwrap().parse().unwrap();
            let rest: Vec<&str> = words.collect();
            if kind == "frame" {
                let want = parse_pixels(&rest[1..].join(" "));
                assert_eq!(ring.frame(now).to_vec(), want, "frame at {now}");
                frames += 1;
                continue;
            }
            match rest[..] {
                ["mode", name] => ring.set_mode(mode_name(name), now),
                ["overlay", "wake_on"] => ring.overlay(Overlay::WakeOn, now),
                ["overlay", "wake_off"] => ring.overlay(Overlay::WakeOff, now),
                ["overlay", "volume", level, levels, bump] => ring.overlay(
                    Overlay::Volume { level: level.parse().unwrap(), levels: levels.parse().unwrap(), bump: bump == "1" },
                    now,
                ),
                ["overlay", "battery", soc] => ring.overlay(Overlay::Battery { soc: soc.parse().unwrap() }, now),
                ["overlay", "power", plugged] => ring.overlay(Overlay::Power { plugged: plugged == "1", forever: false }, now),
                ["overlay", "power_forever"] => ring.overlay(Overlay::Power { plugged: false, forever: true }, now),
                ["badge", c] => ring.set_badge(color(c)),
                ["status", c] => ring.set_status(color(c).unwrap()),
                _ => panic!("unknown command: {line}"),
            }
        }
        assert_eq!(frames, 400);
    }

    #[test]
    fn static_ring_needs_no_timer() {
        let mut ring = Ring::new();
        ring.frame(10.0);
        assert!(!ring.animating(10.0), "dark from the start");
        ring.set_status(MUTED_DOT);
        ring.set_badge(Some(LOW_BATTERY));
        assert!(!ring.animating(10.0), "a steady dot and a badge don't move");
        ring.overlay(Overlay::WakeOff, 10.0);
        assert!(ring.animating(10.5));
        ring.frame(11.0); // the overlay is over at 0.9 s
        assert!(!ring.animating(11.0));
        ring.set_mode("listen", 12.0);
        assert!(ring.animating(100.0), "a mode animates until it's switched off");
        ring.set_mode("off", 100.0);
        assert!(ring.animating(100.3), "fading out");
        assert!(!ring.animating(100.4));
    }
}
