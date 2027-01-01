//! Knob feedback sounds: `sounds/knob/<name>.wav` through `aplay` on the shared `default` device (dmix), so they
//! mix with the assistant's voice. Started only on a gesture — nothing runs while the knob is idle.

use std::path::PathBuf;
use std::process::Stdio;

use tokio::process::{Child, Command};

pub struct Sounds {
    dir: PathBuf,
    dry: bool,
}

impl Sounds {
    /// `root` is the project directory on the Pi (the one with `sounds/`).
    pub fn new(root: &std::path::Path, dry: bool) -> Self {
        Self { dir: root.join("sounds").join("knob"), dry }
    }

    /// Starts a sound and returns at once. None in a dry run or when `aplay` didn't start.
    pub fn play(&self, name: &str) -> Option<Child> {
        if self.dry {
            return None;
        }
        Command::new("aplay")
            .args(["-q", "-D", "default"])
            .arg(self.dir.join(format!("{name}.wav")))
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .ok()
    }

    /// Plays a sound to its end.
    pub async fn play_wait(&self, name: &str) {
        if let Some(mut child) = self.play(name) {
            let _ = child.wait().await;
        }
    }
}
