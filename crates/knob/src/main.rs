//! RaspiDR peripherals service — the port of src/knob.py (work in progress).
//!
//!     raspidr-knob [--dry-run]   the service: encoder, button, charger pin, battery, volume, sounds, the LED
//!                                ring and the assistant's socket (KNOB_SOCKET, default /tmp/raspidr-knob.sock).
//!                                --dry-run watches and answers the assistant but changes nothing — safe next to
//!                                a running knob.py when KNOB_SOCKET points somewhere else.
//!     raspidr-knob probe         prints what the knob does: steps, presses, charger. A hardware check.
//!
//! Everything is event-driven: kernel edge interrupts for the pins (no pigpiod), one thread asleep in epoll.
//! The decoders and the protocol helpers are pure and tested on the Mac with `cargo test`.
#![cfg_attr(not(target_os = "linux"), allow(dead_code, unused_imports))]

mod config;
mod frames;
mod ws2812;
mod inputs;
mod log;
mod powerlog;
mod ring;
mod server;
mod sound;
mod state;
mod volume;

#[cfg(target_os = "linux")]
mod gauge;
#[cfg(target_os = "linux")]
mod gpio;
#[cfg(target_os = "linux")]
mod knob;
#[cfg(target_os = "linux")]
mod spi;

#[cfg(target_os = "linux")]
fn probe() -> Result<(), Box<dyn std::error::Error>> {
    use std::time::Duration;

    use gpio::{mono_ns, Input};
    use inputs::{Button, Gesture};

    let say = |g: Gesture| match g {
        Gesture::Press => println!("  → PRESS"),
        Gesture::Double => println!("  → DOUBLE CLICK"),
        Gesture::Long => println!("  → LONG PRESS"),
    };
    let (req, mut decoder) = gpio::open()?;
    let mut button = Button::default();
    if gpio::button_down(&req)? {
        button.edge(true, mono_ns());
    }
    println!(
        "lines taken: button {}, charger {} — turn and press the knob (Ctrl-C to stop)",
        if button.is_down() { "pressed" } else { "up" },
        if gpio::charging(&req)? { "in" } else { "out" },
    );

    let (mut total, mut last_ns) = (0i32, 0u64);
    loop {
        let wait = match button.deadline() {
            Some(at) => Duration::from_nanos(at.saturating_sub(mono_ns())),
            None => Duration::from_secs(3600),
        };
        if !req.wait_edge_event(wait)? {
            if let Some(g) = button.timeout(mono_ns()) {
                say(g);
            }
            continue;
        }
        let ev = req.read_edge_event()?;
        match decoder.decode(&ev) {
            Some(Input::Step(d)) => {
                total += d;
                println!("step {d:+}  (total {total:+})");
            }
            Some(Input::Button { down, t_ns }) => {
                let dt_ms = if last_ns == 0 { 0.0 } else { t_ns.saturating_sub(last_ns) as f64 / 1e6 };
                last_ns = t_ns;
                println!("button {}  (+{dt_ms:.0} ms)", if down { "down" } else { "up" });
                if let Some(g) = button.edge(down, t_ns) {
                    say(g);
                }
            }
            Some(Input::Power { charging }) => println!("charger {}", if charging { "plugged in" } else { "unplugged" }),
            None => {}
        }
    }
}

#[cfg(target_os = "linux")]
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["probe"] => probe(),
        [] | ["--dry-run"] => {
            let opts = knob::Options {
                dry: !args.is_empty(),
                socket: std::env::var_os("KNOB_SOCKET").unwrap_or_else(|| server::DEFAULT_SOCKET.into()).into(),
                root: std::env::var_os("RASPIDR_DIR").map(Into::into).or_else(|| std::env::current_dir().ok()).unwrap_or_default(),
            };
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(Into::into)
                .and_then(|rt| rt.block_on(knob::run(opts)))
        }
        _ => {
            eprintln!("usage: raspidr-knob [--dry-run] | raspidr-knob probe");
            std::process::exit(2);
        }
    };
    if let Err(e) = result {
        eprintln!("[KNOB] failed: {e}");
        std::process::exit(1);
    }
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("raspidr-knob drives the Pi's hardware; on this machine only `cargo test` makes sense");
    std::process::exit(2);
}
