//! Speaker volume: the WM8960 `Speaker` control in 24 steps (94..127, 1 dB units, 4 steps per ring LED).
//! Set through `amixer` — it runs only when somebody turns the knob, so a process per step costs nothing at idle.

use std::process::Stdio;

use tokio::process::Command;

use crate::log;

const CARD: &str = "wm8960soundcard";
pub const LEVELS: usize = 24;

/// The `Speaker` value of level 0..LEVELS-1.
pub fn value(level: usize) -> u32 {
    (94.0 + 33.0 * level as f64 / (LEVELS - 1) as f64).round() as u32
}

/// The level closest to a `Speaker` value (the lower one on a tie).
pub fn nearest(speaker: u32) -> usize {
    (0..LEVELS).min_by_key(|&i| value(i).abs_diff(speaker)).unwrap_or(LEVELS - 1)
}

/// `Front Left: Playback 127 [100%] [6.00dB] [on]` in the output of `amixer sget Speaker` → 127.
pub fn parse_playback(amixer: &str) -> Option<u32> {
    let rest = amixer.split("Front Left: Playback ").nth(1)?;
    rest.split(|c: char| !c.is_ascii_digit()).next()?.parse().ok()
}

/// What the assistant asked for (`volume 12`, `volume +2`, `volume -3`) → the wanted level, 0-based and unclamped.
/// None when the argument is not `[+-]?digits`.
pub fn wanted(arg: &str, current: usize) -> Option<i64> {
    let digits = arg.strip_prefix(['+', '-']).unwrap_or(arg);
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let n: i64 = arg.parse().ok()?;
    Some(if arg.starts_with(['+', '-']) { current as i64 + n } else { n - 1 })
}

pub struct Volume {
    pub level: usize,
    dry: bool,
}

impl Volume {
    pub async fn read(dry: bool) -> Self {
        let out = Command::new("amixer").args(["-c", CARD, "sget", "Speaker"]).stdin(Stdio::null()).output().await;
        let speaker = out.ok().and_then(|o| parse_playback(&String::from_utf8_lossy(&o.stdout)));
        Self { level: speaker.map_or(LEVELS - 1, nearest), dry }
    }

    /// ±1 level. False at the end of the range, or when the mixer refused.
    pub async fn step(&mut self, delta: i32) -> bool {
        let new = self.level as i64 + delta as i64;
        if !(0..LEVELS as i64).contains(&new) {
            return false;
        }
        self.apply(new as usize).await
    }

    /// To a level, clamped. False when that is where it already was, or when the mixer refused.
    pub async fn set(&mut self, level: i64) -> bool {
        let new = level.clamp(0, LEVELS as i64 - 1) as usize;
        if new == self.level {
            return false;
        }
        self.apply(new).await
    }

    /// Sets the mixer. The level is kept only when the mixer took it, so a failed change can be asked again.
    async fn apply(&mut self, level: usize) -> bool {
        if !self.dry {
            let status = Command::new("amixer")
                .args(["-q", "-c", CARD, "sset", "Speaker", &value(level).to_string()])
                .stdin(Stdio::null())
                .status()
                .await;
            if !status.is_ok_and(|s| s.success()) {
                log!("[KNOB] amixer did not set the volume to {}/{LEVELS}", level + 1);
                return false;
            }
        }
        self.level = level;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levels_match_knob_py() {
        // [round(94 + 33 * i / 23) for i in range(24)]
        let py = [94, 95, 97, 98, 100, 101, 103, 104, 105, 107, 108, 110, 111, 113, 114, 116, 117, 118, 120, 121, 123, 124, 126, 127];
        assert_eq!((0..LEVELS).map(value).collect::<Vec<_>>(), py);
        assert_eq!(nearest(127), 23);
        assert_eq!(nearest(0), 0);
        assert_eq!(nearest(96), 1); // between 95 and 97: the lower level, as min() picks in Python
    }

    #[test]
    fn reads_amixer_output() {
        let out = "Simple mixer control 'Speaker',0\n  Limits: Playback 0 - 127\n  Mono:\n  \
                   Front Left: Playback 118 [93%] [-3.00dB] [on]\n  Front Right: Playback 118 [93%] [-3.00dB] [on]\n";
        assert_eq!(parse_playback(out), Some(118));
        assert_eq!(parse_playback("no such control"), None);
    }

    #[test]
    fn volume_command_argument() {
        assert_eq!(wanted("12", 5), Some(11));
        assert_eq!(wanted("+2", 5), Some(7));
        assert_eq!(wanted("-3", 1), Some(-2));
        assert_eq!(wanted("", 5), None);
        assert_eq!(wanted("+", 5), None);
        assert_eq!(wanted("1.5", 5), None);
        assert_eq!(wanted("up", 5), None);
    }
}
