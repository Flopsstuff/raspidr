//! The gate on quiet — `QuietGate` of src/wakeword.py, decision for decision.
//!
//! Frames quieter than the noise floor + the margin do not reach the models: they go into a short pre-roll.  The
//! first loud frame releases the pre-roll, so the models still see the pause before the phrase and its onset, and
//! the gate stays open for `HOLD_S` after the last loud frame.  The floor follows the noise down fast and up slowly
//! (about 0.3 dB a second), so a steady fan or hum closes the gate again.  Loudness is measured in the speech band
//! only: with a full-band level, low hum hid quiet or distant phrases (docs/power_efficiency.md).

use std::collections::VecDeque;
use std::sync::Arc;

use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};

use crate::{FRAME, RATE};

const HOLD_S: f64 = 1.5;
const PREROLL_S: f64 = 1.0;
const MIN_DBFS: f64 = -65.0;
const BAND_HZ: (f64, f64) = (300.0, 4000.0);

pub struct Gate {
    margin: f64,
    min_rms: f64,
    hold: usize,
    pending: VecDeque<Vec<i16>>,
    preroll: usize,
    floor: Option<f64>,
    left: usize, // frames the gate stays open
    /// Frames that came in and frames that went on to the models, for the statistics.
    pub seen: u64,
    pub fed: u64,
    fft: Arc<dyn Fft<f64>>,
    window: Vec<f32>,
    norm: f64,
    band: (usize, usize),
    buffer: Vec<Complex<f64>>,
}

impl Gate {
    pub fn new(margin_db: f64) -> Self {
        let frame_s = FRAME as f64 / RATE as f64;
        // numpy.hanning: symmetric, zero at both ends
        let window: Vec<f32> =
            (0..FRAME).map(|n| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * n as f64 / (FRAME - 1) as f64).cos()) as f32).collect();
        let power: f64 = window.iter().map(|w| (*w as f64) * (*w as f64)).sum();
        let bin = RATE as f64 / FRAME as f64;
        Self {
            margin: 10f64.powf(margin_db / 20.0),
            min_rms: 32768.0 * 10f64.powf(MIN_DBFS / 20.0),
            hold: (HOLD_S / frame_s) as usize,
            pending: VecDeque::new(),
            preroll: (PREROLL_S / frame_s) as usize,
            floor: None,
            left: 0,
            seen: 0,
            fed: 0,
            fft: FftPlanner::new().plan_fft_forward(FRAME),
            norm: 2.0 / (FRAME as f64 * power), // band power → the scale of a plain RMS²
            band: ((BAND_HZ.0 / bin).ceil() as usize, (BAND_HZ.1 / bin).floor() as usize),
            window,
            buffer: vec![Complex::new(0.0, 0.0); FRAME],
        }
    }

    /// RMS of the frame in the speech band.
    pub fn level(&mut self, frame: &[i16]) -> f64 {
        for ((slot, sample), window) in self.buffer.iter_mut().zip(frame).zip(&self.window) {
            *slot = Complex::new((*sample as f32 * window) as f64, 0.0);
        }
        self.fft.process(&mut self.buffer);
        let power: f64 = self.buffer[self.band.0..=self.band.1].iter().map(|c| c.norm_sqr()).sum();
        (power * self.norm).sqrt()
    }

    /// The frames to give the models now: none while it is quiet, the pre-roll and this frame when sound begins.
    pub fn feed(&mut self, frame: &[i16]) -> Vec<Vec<i16>> {
        self.seen += 1;
        let rms = self.level(frame);
        let floor = match self.floor {
            None => rms,
            Some(floor) if rms < floor => 0.8 * floor + 0.2 * rms,
            Some(floor) => floor * 1.003,
        };
        self.floor = Some(floor);
        if rms > (floor * self.margin).max(self.min_rms) {
            self.left = self.hold;
        } else if self.left > 0 {
            self.left -= 1;
        } else {
            if self.pending.len() == self.preroll {
                self.pending.pop_front();
            }
            self.pending.push_back(frame.to_vec());
            return Vec::new();
        }
        let mut out: Vec<Vec<i16>> = self.pending.drain(..).collect();
        out.push(frame.to_vec());
        self.fed += out.len() as u64;
        out
    }

    pub fn floor_dbfs(&self) -> f64 {
        20.0 * (self.floor.unwrap_or(1.0).max(1.0) / 32768.0).log10()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::golden::{self, Noise};

    #[test]
    fn measures_the_speech_band_only() {
        let mut gate = Gate::new(8.0);
        let tone = |hz: f64| -> Vec<i16> {
            (0..FRAME).map(|n| (8000.0 * (2.0 * std::f64::consts::PI * hz * n as f64 / RATE as f64).sin()) as i16).collect()
        };
        // a sine of amplitude 8000 has an RMS of 5657; the window and the band keep it within a percent
        let inside = gate.level(&tone(1000.0));
        assert!((inside - 5657.0).abs() < 60.0, "{inside}");
        assert!(gate.level(&tone(100.0)) < 1.0, "hum below the band");
        assert!(gate.level(&tone(6000.0)) < 1.0, "hiss above the band");
    }

    #[test]
    fn opens_on_sound_and_gives_the_preroll_first() {
        let mut gate = Gate::new(8.0);
        let mut noise = Noise::new(1);
        for _ in 0..30 {
            assert!(gate.feed(&noise.frame(40)).is_empty(), "steady quiet noise");
        }
        let fed = gate.feed(&noise.frame(4000));
        assert_eq!(fed.len(), 13, "a second of pre-roll and the loud frame");
        for _ in 0..18 {
            assert_eq!(gate.feed(&noise.frame(40)).len(), 1, "held open for 1.5 s");
        }
        assert!(gate.feed(&noise.frame(40)).is_empty(), "and closed again");
        assert_eq!((gate.seen, gate.fed), (50, 31));
    }

    /// The same frames through `QuietGate` of src/wakeword.py: tests/golden/gen.py wrote how many frames it let
    /// through at every step and where its noise floor ended up.
    #[test]
    fn decides_as_the_python_gate() {
        let golden = golden::section("gate");
        let (mut gate, mut noise) = (Gate::new(8.0), Noise::new(7));
        let got: Vec<usize> = golden::numbers::<i64>(&golden["levels"]).iter().map(|level| gate.feed(&noise.frame(*level)).len()).collect();
        assert_eq!(got, golden::numbers::<usize>(&golden["fed"]));
        let floor = golden::numbers::<f64>(&golden["floor_dbfs"])[0];
        assert!((gate.floor_dbfs() - floor).abs() < 0.01, "{} against {floor}", gate.floor_dbfs());
    }
}
