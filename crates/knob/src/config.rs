//! Settings of the knob service. Like the rest of RaspiDR they live in `.env` in the project directory
//! (template: .env.example); a variable of the same name in the environment wins. A missing or unusable value
//! falls back to the default, with a line in the log.

use std::path::{Path, PathBuf};

use crate::log;

/// Cell volts on battery below which the speaker powers itself off (after a few reads in a row). The gauge's
/// percent is not trusted near empty: it has shown 0% an hour before the cell hit 2.8 V and the Pi just died.
const SHUTDOWN_VOLTS: (&str, f64) = ("RASPIDR_SHUTDOWN_VOLTS", 3.6);
/// Percent on battery below which the low battery LED and sound come on.
const LOW_BATTERY: (&str, f64) = ("RASPIDR_LOW_BATTERY", 15.0);
/// The indicator goes off again this many percent higher, so it doesn't flicker at the threshold.
const LOW_BATTERY_HYSTERESIS: f64 = 3.0;
/// Where every battery reading is appended (see powerlog.rs); `off` — nowhere.
const POWER_LOG: (&str, &str) = ("RASPIDR_POWER_LOG", "~/.local/state/raspidr/power.csv");

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Config {
    pub shutdown_volts: f64,
    pub low_battery: f64,
}

impl Config {
    pub fn low_battery_off(&self) -> f64 {
        self.low_battery + LOW_BATTERY_HYSTERESIS
    }

    /// From the environment and `<root>/.env`.
    pub fn load(root: &Path) -> Self {
        Self::from(settings(root))
    }

    fn from(get: impl Fn(&str) -> Option<String>) -> Self {
        let number = |(name, default): (&str, f64), range: std::ops::RangeInclusive<f64>| {
            let Some(text) = get(name).filter(|text| !text.is_empty()) else { return default };
            match text.parse::<f64>() {
                Ok(value) if range.contains(&value) => value,
                _ => {
                    log!("[KNOB] {name}={text} is not a number in {range:?} — using {default}");
                    default
                }
            }
        };
        Self {
            // a LiPo cell: under 3.0 V is already deep discharge, 4.2 V is full
            shutdown_volts: number(SHUTDOWN_VOLTS, 3.0..=4.2),
            low_battery: number(LOW_BATTERY, 0.0..=100.0),
        }
    }
}

/// A setting by name: the environment first, then `<root>/.env`.
fn settings(root: &Path) -> impl Fn(&str) -> Option<String> {
    let file = std::fs::read_to_string(root.join(".env")).unwrap_or_default();
    move |name| std::env::var(name).ok().or_else(|| lookup(&file, name))
}

/// The file of the power log, None when it is switched off.
pub fn power_log(root: &Path) -> Option<PathBuf> {
    power_log_from(settings(root)(POWER_LOG.0), std::env::var_os("HOME").map(PathBuf::from))
}

fn power_log_from(setting: Option<String>, home: Option<PathBuf>) -> Option<PathBuf> {
    let value = setting.filter(|v| !v.is_empty()).unwrap_or_else(|| POWER_LOG.1.to_string());
    if ["off", "0", "no", "false"].contains(&value.to_lowercase().as_str()) {
        return None;
    }
    Some(match (value.strip_prefix("~/"), home) {
        (Some(rest), Some(home)) => home.join(rest),
        _ => PathBuf::from(value),
    })
}

/// The value of `name` in the text of a `.env` file: `NAME=value`, optional quotes, `#` lines are comments.
/// The last assignment wins, as it does when a shell sources the file.
fn lookup(env: &str, name: &str) -> Option<String> {
    env.lines()
        .filter_map(|line| line.trim().split_once('='))
        .filter(|(key, _)| key.trim() == name)
        .map(|(_, value)| value.trim().trim_matches(['"', '\'']).to_string())
        .last()
}

#[cfg(test)]
mod tests {
    use super::*;

    const ENV: &str = "# comment\nPI_HOST=speaker\nRASPIDR_SHUTDOWN_VOLTS=3.5\n#RASPIDR_LOW_BATTERY=50\n\
                       RASPIDR_LOW_BATTERY='20'\nOTHER = spaced \n";

    #[test]
    fn reads_dotenv() {
        assert_eq!(lookup(ENV, "PI_HOST").as_deref(), Some("speaker"));
        assert_eq!(lookup(ENV, "RASPIDR_LOW_BATTERY").as_deref(), Some("20"), "the commented line doesn't count");
        assert_eq!(lookup(ENV, "OTHER").as_deref(), Some("spaced"));
        assert_eq!(lookup(ENV, "MISSING"), None);
        assert_eq!(lookup("A=1\nA=2\n", "A").as_deref(), Some("2"));
    }

    #[test]
    fn defaults_and_overrides() {
        let defaults = Config::from(|_| None);
        assert_eq!(defaults, Config { shutdown_volts: 3.6, low_battery: 15.0 });
        assert_eq!(defaults.low_battery_off(), 18.0);
        let file = Config::from(|name| lookup(ENV, name));
        assert_eq!(file, Config { shutdown_volts: 3.5, low_battery: 20.0 });
    }

    #[test]
    fn power_log_path() {
        let home = || Some(PathBuf::from("/home/pi"));
        assert_eq!(power_log_from(None, home()), Some(PathBuf::from("/home/pi/.local/state/raspidr/power.csv")));
        assert_eq!(power_log_from(Some(String::new()), home()), Some(PathBuf::from("/home/pi/.local/state/raspidr/power.csv")));
        assert_eq!(power_log_from(Some("~/power.csv".into()), home()), Some(PathBuf::from("/home/pi/power.csv")));
        assert_eq!(power_log_from(Some("/var/tmp/p.csv".into()), home()), Some(PathBuf::from("/var/tmp/p.csv")));
        for off in ["off", "OFF", "0", "no", "false"] {
            assert_eq!(power_log_from(Some(off.into()), home()), None, "{off}");
        }
    }

    #[test]
    fn nonsense_falls_back_to_the_default() {
        for bad in ["", "abc", "36", "-1", "2.9", "nan"] {
            let config = Config::from(|name| (name == "RASPIDR_SHUTDOWN_VOLTS").then(|| bad.to_string()));
            assert_eq!(config.shutdown_volts, 3.6, "{bad:?}");
        }
    }
}
