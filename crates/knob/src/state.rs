//! What survives restarts: whether the wake word (and the microphone) is on, and the volume. Same file as
//! src/knob.py — `~/.config/raspidr/knob.json`, `{"wake": true, "volume": 11}` — so the two services can be
//! swapped freely (knob.py reads `wake` and ignores the rest).
//!
//! The volume is kept here because the mixer doesn't keep it: the sound card's own boot script restores a state
//! file with the speaker at its maximum on every boot, so the knob puts the remembered level back when it starts.

use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct State {
    pub awake: bool,
    /// The level as the user sees it, 1..; None — never saved.
    pub volume: Option<usize>,
}

pub fn path() -> PathBuf {
    let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("/"));
    home.join(".config").join("raspidr").join("knob.json")
}

/// The text after `"key"` and its colon.
fn value<'a>(json: &'a str, key: &str) -> Option<&'a str> {
    let rest = json.split(&format!("\"{key}\"")).nth(1)?;
    Some(rest.trim_start().strip_prefix(':').unwrap_or(rest).trim_start())
}

/// On unless the file says `"wake": false` (or another falsy JSON value); no volume unless it holds a number.
pub fn parse(json: &str) -> State {
    let awake = value(json, "wake").map_or(true, |v| !["false", "null", "0"].iter().any(|falsy| v.starts_with(falsy)));
    let volume = value(json, "volume").and_then(|v| v.split(|c: char| !c.is_ascii_digit()).next()?.parse().ok());
    State { awake, volume }
}

pub fn load(path: &Path) -> State {
    parse(&std::fs::read_to_string(path).unwrap_or_default())
}

pub fn save(path: &Path, state: &State) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let volume = state.volume.map(|level| format!(", \"volume\": {level}")).unwrap_or_default();
    std::fs::write(path, format!("{{\"wake\": {}{volume}}}", state.awake))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_what_python_writes() {
        assert_eq!(parse("{\"wake\": true}"), State { awake: true, volume: None });
        assert!(!parse("{\"wake\": false}").awake);
        assert!(!parse("{ \"wake\" :false }").awake);
        assert_eq!(parse("{}"), State { awake: true, volume: None });
        assert_eq!(parse("not json"), State { awake: true, volume: None });
    }

    #[test]
    fn volume_round_trips() {
        let dir = std::env::temp_dir().join(format!("raspidr-knob-state-{}", std::process::id()));
        let file = dir.join("knob.json");
        for state in [State { awake: false, volume: Some(11) }, State { awake: true, volume: None }] {
            save(&file, &state).unwrap();
            assert_eq!(load(&file), state);
        }
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "{\"wake\": true}", "the format knob.py writes");
        let _ = std::fs::remove_dir_all(dir);
        assert_eq!(parse("{\"volume\": 7, \"wake\": false}"), State { awake: false, volume: Some(7) });
        assert_eq!(parse("{\"wake\": true, \"volume\": null}").volume, None);
        assert_eq!(parse("{\"wake\": true, \"volume\": \"loud\"}").volume, None);
    }
}
