//! The battery on record: every reading of the gauge — one a minute, plus one right after the charger is plugged
//! in or pulled out — is appended to a CSV, so the drain can be looked up afterwards instead of being measured
//! on purpose. The format is the one src/tools/powerlog.py writes, and its `report` reads this file as it is:
//!
//!     time,soc,volts,charging,cpu
//!     2027-01-02T00:36:10,,,start,
//!     2027-01-02T00:36:12,37.12,3.921,1,3.4
//!
//! A `start` row opens every run of the service: the rows after it don't continue the ones before (the speaker
//! may have been off and charged in between, and without a clock chip its time may even step back), so `report`
//! begins a new stretch there.
//! `cpu` is the busy share of all cores since the previous row (since boot for the first one); `soc` and `volts`
//! are empty when the gauge didn't answer. ~40 bytes a row is ~60 KB a day; past MAX_BYTES the file becomes
//! `<name>.1` (replacing the one before), which keeps one to two months.

use std::fs::OpenOptions;
use std::io::{self, Write};
use std::path::PathBuf;

use crate::log;

const HEADER: &str = "time,soc,volts,charging,cpu\n";
const MAX_BYTES: u64 = 2 * 1024 * 1024;

/// The first line of /proc/stat → (all jiffies, idle + iowait jiffies).
pub fn parse_cpu(stat: &str) -> Option<(u64, u64)> {
    let fields: Vec<u64> = stat.lines().next()?.split_whitespace().skip(1).map_while(|f| f.parse().ok()).collect();
    (fields.len() >= 5).then(|| (fields.iter().sum(), fields[3] + fields[4]))
}

/// Busy percent of all cores between two `parse_cpu` samples.
pub fn busy(prev: (u64, u64), now: (u64, u64)) -> f64 {
    let (total, idle) = (now.0.saturating_sub(prev.0), now.1.saturating_sub(prev.1));
    if total == 0 {
        return 0.0; // no time passed (or /proc/stat could not be read): nothing to say, and not "100% busy"
    }
    100.0 * (1.0 - idle as f64 / total as f64)
}

/// The row that opens a run of the service.
pub fn start_row(time: &str) -> String {
    format!("{time},,,start,\n")
}

pub fn row(time: &str, reading: Option<(f64, f64)>, charging: bool, cpu: f64) -> String {
    let (soc, volts) = reading.map(|(soc, volts)| (format!("{soc:.2}"), format!("{volts:.3}"))).unwrap_or_default();
    format!("{time},{soc},{volts},{},{cpu:.1}\n", charging as u8)
}

pub struct PowerLog {
    path: PathBuf,
    prev: (u64, u64),
    started: bool,
    failed: bool,
}

impl PowerLog {
    pub fn new(path: PathBuf) -> Self {
        Self { path, prev: (0, 0), started: false, failed: false }
    }

    pub fn record(&mut self, reading: Option<(f64, f64)>, charging: bool) {
        let now = std::fs::read_to_string("/proc/stat").ok().and_then(|stat| parse_cpu(&stat)).unwrap_or(self.prev);
        let time = log::timestamp();
        let mut lines = if self.started { String::new() } else { start_row(&time) };
        lines += &row(&time, reading, charging, busy(self.prev, now));
        self.prev = now;
        match self.append(&lines) {
            Ok(()) => (self.started, self.failed) = (true, false),
            Err(e) if !self.failed => {
                self.failed = true; // say it once, keep trying quietly
                log!("[BAT] can't write the power log {}: {e}", self.path.display());
            }
            Err(_) => {}
        }
    }

    fn append(&self, line: &str) -> io::Result<()> {
        if let Some(dir) = self.path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let mut size = std::fs::metadata(&self.path).map_or(0, |meta| meta.len());
        if size > MAX_BYTES {
            let mut old = self.path.clone().into_os_string();
            old.push(".1");
            std::fs::rename(&self.path, old)?;
            size = 0;
        }
        let mut file = OpenOptions::new().append(true).create(true).open(&self.path)?;
        if size == 0 {
            file.write_all(HEADER.as_bytes())?;
        }
        file.write_all(line.as_bytes())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_as_powerlog_py_writes_them() {
        assert_eq!(row("2027-01-02T00:36:12", Some((37.1234, 3.92149)), true, 3.44), "2027-01-02T00:36:12,37.12,3.921,1,3.4\n");
        assert_eq!(row("2027-01-02T00:37:12", None, false, 12.0), "2027-01-02T00:37:12,,,0,12.0\n");
        assert_eq!(start_row("2027-01-02T00:36:10"), "2027-01-02T00:36:10,,,start,\n");
        assert_eq!(start_row("t").matches(',').count(), HEADER.matches(',').count(), "as many columns as the header");
    }

    #[test]
    fn cpu_share_from_proc_stat() {
        let a = parse_cpu("cpu  100 0 50 800 50 0 0 0 0 0\ncpu0 1 2 3\n").unwrap();
        assert_eq!(a, (1000, 850));
        let b = parse_cpu("cpu  160 0 90 1650 100 0 0 0 0 0\n").unwrap();
        let close = |x: f64, want: f64| (x - want).abs() < 1e-9;
        assert!(close(busy(a, b), 10.0), "1000 more jiffies, 900 of them idle or waiting");
        assert!(close(busy((0, 0), a), 15.0), "the first row: since boot");
        assert!(close(busy(a, a), 0.0), "no time passed: zero, not a division by zero");
        assert_eq!(parse_cpu("garbage"), None);
    }

    #[test]
    fn appends_with_one_header_and_rotates() {
        let dir = std::env::temp_dir().join(format!("raspidr-knob-power-{}", std::process::id()));
        let path = dir.join("power.csv");
        let log = PowerLog::new(path.clone());
        log.append("a\n").unwrap();
        log.append("b\n").unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), format!("{HEADER}a\nb\n"));
        std::fs::write(&path, vec![b'x'; MAX_BYTES as usize + 1]).unwrap();
        log.append("c\n").unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), format!("{HEADER}c\n"), "a fresh file after the old one filled up");
        assert_eq!(std::fs::metadata(dir.join("power.csv.1")).unwrap().len(), MAX_BYTES + 1);
        let _ = std::fs::remove_dir_all(dir);
    }
}
