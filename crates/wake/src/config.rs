//! Settings of the wake word service.  Like the rest of RaspiDR they live in `.env` in the project folder
//! (template: .env.example); a variable of the same name in the environment wins.  A missing or unusable value
//! falls back to the default, with a line in the log.

use std::path::{Path, PathBuf};

use crate::features::{EMBEDDING_MODEL, MELSPECTROGRAM};
use crate::log;

pub const DEFAULT_SOCKET: &str = "/tmp/raspidr-wake.sock";
/// The same default as the assistant's --model.
const MODEL: (&str, &str) = ("RASPIDR_WAKE_MODEL", "hey_peedor");
const THRESHOLD: (&str, f64) = ("RASPIDR_WAKE_THRESHOLD", 0.5);
const PATIENCE: (&str, f64) = ("RASPIDR_WAKE_PATIENCE", 2.0);
/// dB over the noise floor that open the gate on quiet; 0 — no gate.
const GATE_DB: (&str, f64) = ("RASPIDR_WAKE_GATE_DB", 8.0);
const MIC: (&str, &str) = ("RASPIDR_WAKE_MIC", "default");
const FEATURES: &str = "RASPIDR_WAKE_FEATURES";

#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    /// The classifier: models/<name>.npz of the project, or a path to an .npz.
    pub model: PathBuf,
    pub threshold: f32,
    pub patience: usize,
    pub gate_db: f64,
    /// The ALSA capture device.
    pub mic: String,
    /// The folder with openWakeWord's melspectrogram.onnx and embedding_model.onnx; None — not found.
    pub features: Option<PathBuf>,
}

impl Config {
    /// From the environment and `<root>/.env`.
    pub fn load(root: &Path) -> Self {
        Self::from(root, settings(root))
    }

    fn from(root: &Path, get: impl Fn(&str) -> Option<String>) -> Self {
        let text = |(name, default): (&str, &str)| get(name).filter(|value| !value.is_empty()).unwrap_or_else(|| default.to_string());
        let number = |(name, default): (&str, f64), range: std::ops::RangeInclusive<f64>| {
            let Some(text) = get(name).filter(|text| !text.is_empty()) else { return default };
            match text.parse::<f64>() {
                Ok(value) if range.contains(&value) => value,
                _ => {
                    log!("[RUN] {name}={text} is not a number in {range:?} — using {default}");
                    default
                }
            }
        };
        let model = text(MODEL);
        Self {
            model: if model.contains('/') || model.ends_with(".npz") { PathBuf::from(model) } else { root.join("models").join(model + ".npz") },
            threshold: number(THRESHOLD, 0.0..=1.0) as f32,
            patience: number(PATIENCE, 1.0..=50.0) as usize,
            gate_db: number(GATE_DB, 0.0..=60.0),
            mic: text(MIC),
            features: features_folder(root, get(FEATURES).as_deref()),
        }
    }
}

/// Where openWakeWord's two feature models are: the folder the setting names, or the models of the openwakeword
/// package in the project's `.venv` — that of `root`, or of a folder above it (a git worktree under the project).
pub fn features_folder(root: &Path, setting: Option<&str>) -> Option<PathBuf> {
    let complete = |folder: &PathBuf| folder.join(MELSPECTROGRAM).is_file() && folder.join(EMBEDDING_MODEL).is_file();
    if let Some(folder) = setting.filter(|folder| !folder.is_empty()) {
        return Some(PathBuf::from(folder)).filter(complete);
    }
    root.ancestors().take(3).find_map(|folder| {
        let mut pythons: Vec<PathBuf> = std::fs::read_dir(folder.join(".venv/lib")).ok()?.flatten().map(|entry| entry.path()).collect();
        pythons.sort();
        pythons.into_iter().map(|python| python.join("site-packages/openwakeword/resources/models")).find(complete)
    })
}

/// A setting by name: the environment first, then `<root>/.env`.
fn settings(root: &Path) -> impl Fn(&str) -> Option<String> {
    let file = std::fs::read_to_string(root.join(".env")).unwrap_or_default();
    move |name| std::env::var(name).ok().or_else(|| lookup(&file, name))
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

    const ENV: &str = "# comment\nRASPIDR_WAKE_MODEL=alo_iris\nRASPIDR_WAKE_THRESHOLD='0.6'\n#RASPIDR_WAKE_PATIENCE=9\n\
                       RASPIDR_WAKE_GATE_DB=0\nRASPIDR_WAKE_FEATURES=/nowhere\n";

    #[test]
    fn defaults() {
        let config = Config::from(Path::new("/srv/raspidr"), |_| None);
        assert_eq!(config.model, PathBuf::from("/srv/raspidr/models/hey_peedor.npz"));
        assert_eq!((config.threshold, config.patience, config.gate_db), (0.5, 2, 8.0));
        assert_eq!(config.mic, "default");
    }

    #[test]
    fn reads_dotenv() {
        let config = Config::from(Path::new("/srv/raspidr"), |name| lookup(ENV, name));
        assert_eq!(config.model, PathBuf::from("/srv/raspidr/models/alo_iris.npz"));
        assert_eq!((config.threshold, config.patience, config.gate_db), (0.6, 2, 0.0));
        assert_eq!(config.features, None, "a folder without the models is no folder");
    }

    #[test]
    fn a_path_to_the_model_is_taken_as_it_is() {
        for path in ["/tmp/new.npz", "models/new.npz", "new.npz"] {
            let config = Config::from(Path::new("/srv/raspidr"), |name| (name == "RASPIDR_WAKE_MODEL").then(|| path.to_string()));
            assert_eq!(config.model, PathBuf::from(path));
        }
    }

    #[test]
    fn nonsense_falls_back_to_the_default() {
        for bad in ["abc", "1.5", "-0.1", "nan"] {
            let config = Config::from(Path::new("/"), |name| (name == "RASPIDR_WAKE_THRESHOLD").then(|| bad.to_string()));
            assert_eq!(config.threshold, 0.5, "{bad:?}");
        }
    }
}
