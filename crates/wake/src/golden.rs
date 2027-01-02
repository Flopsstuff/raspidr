//! For the tests: the reference numbers of tests/golden/expected.txt (written by tests/golden/gen.py from the
//! Python detector) and the test signals, made with integer arithmetic only so that gen.py makes the very same
//! samples.

use std::collections::HashMap;
use std::path::PathBuf;
use std::str::FromStr;

use crate::FRAME;

const EXPECTED: &str = include_str!("../tests/golden/expected.txt");

/// `key: value` lines of the `[name]` section.
pub fn section(name: &str) -> HashMap<String, String> {
    let mut lines = EXPECTED.lines().skip_while(|line| line.trim() != format!("[{name}]")).skip(1).peekable();
    assert!(lines.peek().is_some(), "no [{name}] in tests/golden/expected.txt");
    lines
        .take_while(|line| !line.starts_with('['))
        .filter_map(|line| line.split_once(':'))
        .map(|(key, value)| (key.trim().to_string(), value.trim().to_string()))
        .collect()
}

pub fn numbers<T: FromStr>(text: &str) -> Vec<T> {
    text.split_whitespace().map(|n| n.parse().unwrap_or_else(|_| panic!("not a number: {n}"))).collect()
}

/// A linear congruential generator: the same numbers in Python.
pub struct Noise(u32);

impl Noise {
    pub fn new(seed: u32) -> Self {
        Self(seed)
    }

    /// 0..65535
    pub fn next(&mut self) -> i64 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        ((self.0 >> 16) & 0xffff) as i64
    }

    /// One sample of white noise in -level..level.
    pub fn sample(&mut self, level: i64) -> i64 {
        self.next() * level / 32768 - level
    }

    /// A frame of white noise in -level..level.
    pub fn frame(&mut self, level: i64) -> Vec<i16> {
        (0..FRAME).map(|_| self.sample(level) as i16).collect()
    }
}

/// Sound with a changing loudness and pitch: every 80 ms frame is noise plus a triangle wave of another period.
pub fn speechlike(frames: usize, seed: u32) -> Vec<i16> {
    const LEVELS: [i64; 8] = [300, 3000, 9000, 1500, 6000, 200, 12000, 800];
    const PERIODS: [i64; 8] = [64, 40, 100, 32, 80, 50, 26, 120];
    let mut noise = Noise::new(seed);
    (0..frames * FRAME)
        .map(|n| {
            let (level, period) = (LEVELS[n / FRAME % 8], PERIODS[n / FRAME % 8]);
            let phase = n as i64 % period;
            let triangle = (2 * phase - period).abs() * 2 * level / period - level;
            ((noise.sample(level) + triangle + 2 * level) / 2 - level) as i16
        })
        .collect()
}

/// The project folder (two levels above the crate).
pub fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().expect("the project folder")
}
