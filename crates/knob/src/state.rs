//! What survives restarts: whether the wake word (and the microphone) is on. Same file and format as src/knob.py
//! — `~/.config/raspidr/knob.json`, `{"wake": true}` — so the two services can be swapped freely.

use std::path::{Path, PathBuf};

pub fn path() -> PathBuf {
    let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("/"));
    home.join(".config").join("raspidr").join("knob.json")
}

/// On unless the file says `"wake": false` (or another falsy JSON value).
pub fn parse_awake(json: &str) -> bool {
    let Some(rest) = json.split("\"wake\"").nth(1) else { return true };
    let value = rest.trim_start().strip_prefix(':').unwrap_or(rest).trim_start();
    !["false", "null", "0"].iter().any(|falsy| value.starts_with(falsy))
}

pub fn load_awake(path: &Path) -> bool {
    std::fs::read_to_string(path).map_or(true, |json| parse_awake(&json))
}

pub fn save_awake(path: &Path, awake: bool) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(path, format!("{{\"wake\": {awake}}}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_what_python_writes() {
        assert!(parse_awake("{\"wake\": true}"));
        assert!(!parse_awake("{\"wake\": false}"));
        assert!(!parse_awake("{ \"wake\" :false }"));
        assert!(parse_awake("{}"));
        assert!(parse_awake("not json"));
    }
}
