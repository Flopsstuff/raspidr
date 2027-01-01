//! The encoder, its button and the UPS power-good pin as kernel edge interrupts (GPIO character device, uAPI v2).
//! No pigpiod and no polling: the kernel wakes us on a pin change and stamps it with the monotonic clock.

use std::time::Duration;

use gpiocdev::line::{Bias, EdgeDetection, EdgeEvent, EdgeKind, Value};
use gpiocdev::Request;

use crate::inputs::Quadrature;

const CHIP: &str = "/dev/gpiochip0";
const ENC_A: u32 = 27;
const ENC_B: u32 = 22;
const ENC_BTN: u32 = 23; // to ground: pressed = low
const POWER: u32 = 4; // UPS-Lite power-good: high = charger connected
const BUTTON_DEBOUNCE: Duration = Duration::from_millis(10);
const POWER_DEBOUNCE: Duration = Duration::from_millis(50); // the charger plug bounces

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Input {
    /// A detent: +1 clockwise, -1 back.
    Step(i32),
    Button { down: bool, t_ns: u64 },
    Power { charging: bool },
}

/// Takes the four lines. The request is the thing to wait on; the decoder turns its events into `Input`s.
pub fn open() -> gpiocdev::Result<(Request, Decoder)> {
    let req = Request::builder()
        .on_chip(CHIP)
        .with_consumer("raspidr-knob")
        .with_kernel_event_buffer_size(256) // a fast spin with bounce is a few hundred edges a second
        .with_lines(&[ENC_A, ENC_B])
        .with_bias(Bias::PullUp)
        .with_edge_detection(EdgeDetection::BothEdges)
        .with_line(ENC_BTN)
        .with_bias(Bias::PullUp)
        .with_edge_detection(EdgeDetection::BothEdges)
        .with_debounce_period(BUTTON_DEBOUNCE)
        // the UPS drives the pin only weakly, and either of the Pi's pulls wins over it: the boot-time pull-up on
        // GPIO4 keeps it high on battery, a pull-down keeps it low on the charger. No pull — it follows the UPS
        .with_line(POWER)
        .with_bias(Bias::Disabled)
        .with_edge_detection(EdgeDetection::BothEdges)
        .with_debounce_period(POWER_DEBOUNCE)
        .request()?;
    let quad = Quadrature::new(req.value(ENC_A)? == Value::Active, req.value(ENC_B)? == Value::Active);
    Ok((req, Decoder { quad }))
}

pub fn button_down(req: &Request) -> gpiocdev::Result<bool> {
    Ok(req.value(ENC_BTN)? == Value::Inactive)
}

pub fn charging(req: &Request) -> gpiocdev::Result<bool> {
    Ok(req.value(POWER)? == Value::Active)
}

pub struct Decoder {
    quad: Quadrature,
}

impl Decoder {
    /// An edge → what it means; None for an encoder edge that completes no detent.
    pub fn decode(&mut self, ev: &EdgeEvent) -> Option<Input> {
        let high = ev.kind == EdgeKind::Rising;
        match ev.offset {
            ENC_A | ENC_B => match self.quad.edge(ev.offset == ENC_A, high) {
                0 => None,
                d => Some(Input::Step(d)),
            },
            ENC_BTN => Some(Input::Button { down: !high, t_ns: ev.timestamp_ns }),
            POWER => Some(Input::Power { charging: high }),
            _ => None,
        }
    }
}

/// CLOCK_MONOTONIC in nanoseconds — the clock the kernel stamps edge events with.
pub fn mono_ns() -> u64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: `ts` is a valid timespec for the call to fill in.
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
}
