//! RaspiDR wake word service — what the idle branch of src/assistant.py does with the microphone, as a process
//! of its own: the gate on quiet, openWakeWord's features (as a stream, see features.rs) and our classifier.
//!
//!     raspidr-wake               the service: listens on the microphone, tells its clients on the socket
//!                                (WAKE_SOCKET, default /tmp/raspidr-wake.sock) when the phrase is said, and
//!                                lets go of the microphone and the models while a client asks for a pause
//!     raspidr-wake FILE.wav      the detector over a 16 kHz 16-bit WAV: the scores over 0.1 and the firings
//!     raspidr-wake bench         time per 80 ms frame of each stage, on this machine
//!
//! Settings come from the environment and `.env` of the project folder (RASPIDR_DIR, default: the current one):
//! RASPIDR_WAKE_MODEL, _THRESHOLD, _PATIENCE, _GATE_DB, _MIC, _FEATURES — see .env.example.
//! The gate, the classifier and the firing rule are pure and tested with `cargo test`, against numbers from the
//! Python detector (tests/golden/gen.py).

mod config;
mod detector;
mod features;
mod gate;
#[cfg(test)]
mod golden;
mod log;
mod mlp;
mod npz;
mod server;
mod service;

use std::path::{Path, PathBuf};
use std::time::Instant;

use config::Config;

/// Sound is 16 kHz mono in frames of 80 ms — openWakeWord's step.
pub const RATE: usize = 16000;
pub const FRAME: usize = 1280;

/// The samples of a 16 kHz 16-bit PCM WAV, its first channel.
fn read_wav(path: &Path) -> Result<Vec<i16>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if bytes.len() < 12 || &bytes[..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(format!("{}: not a WAV", path.display()));
    }
    let (mut at, mut format) = (12, None);
    while at + 8 <= bytes.len() {
        let size = u32::from_le_bytes([bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]]) as usize;
        let body = &bytes[at + 8..(at + 8 + size).min(bytes.len())];
        match &bytes[at..at + 4] {
            b"fmt " if body.len() >= 16 => {
                let field = |i: usize| u16::from_le_bytes([body[i], body[i + 1]]) as usize;
                format = Some((field(0), field(2), u32::from_le_bytes([body[4], body[5], body[6], body[7]]) as usize, field(14)));
            }
            b"data" => {
                let Some((1, channels @ 1.., RATE, 16)) = format else {
                    return Err(format!("{}: need 16 kHz 16-bit PCM, got {format:?} (format, channels, rate, bits)", path.display()));
                };
                return Ok(body.chunks_exact(2 * channels).map(|s| i16::from_le_bytes([s[0], s[1]])).collect());
            }
            _ => {}
        }
        at += 8 + size + size % 2;
    }
    Err(format!("{}: no sound in the file", path.display()))
}

fn wav(config: &Config, path: &Path) -> Result<(), String> {
    let (sound, mut detector) = (read_wav(path)?, service::detector(config)?);
    let mut fired = 0;
    for (i, frame) in sound.chunks_exact(FRAME).enumerate() {
        let heard = detector.frame(frame).map_err(|e| format!("{e:#}"))?;
        let at = (i + 1) as f64 * FRAME as f64 / RATE as f64;
        if heard.fired {
            fired += 1;
            println!("[WAKE] {at:.2}s score={:.3}", heard.score.unwrap_or_default());
        } else if let Some(score) = heard.score.filter(|score| *score > 0.1) {
            println!("[DBG] {at:7.2}s {score:.3}");
        }
    }
    println!("{:.1} s of sound, fired {fired} time(s)", sound.len() as f64 / RATE as f64);
    Ok(())
}

fn bench(config: &Config) -> Result<(), String> {
    let folder = config.features.as_ref().ok_or("openWakeWord's models not found (RASPIDR_WAKE_FEATURES)")?;
    let started = Instant::now();
    let mut features = features::Features::load(folder).map_err(|e| format!("{e:#}"))?;
    let model = mlp::Mlp::load(&config.model)?;
    let mut gate = gate::Gate::new(8.0);
    println!("models loaded in {} ms", started.elapsed().as_millis());
    // a steady tone with a wobble: the time does not depend on what the sound is
    let frame: Vec<i16> = (0..FRAME).map(|n| (((n * 37) % 400) as i16 - 200) * 20).collect();
    let input = vec![0.5f32; model.inputs()];
    let time = |name: &str, run: &mut dyn FnMut()| {
        for _ in 0..20 {
            run();
        }
        let started = Instant::now();
        for _ in 0..300 {
            run();
        }
        println!("{name:<28}{:6.2} ms per frame", started.elapsed().as_secs_f64() * 1000.0 / 300.0);
    };
    time("gate (level of the frame)", &mut || {
        gate.level(&frame);
    });
    time("features (mel + embedding)", &mut || {
        features.push(&frame).expect("the models run");
    });
    time("classifier", &mut || {
        model.score(&input);
    });
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let root: PathBuf = std::env::var_os("RASPIDR_DIR").map(Into::into).or_else(|| std::env::current_dir().ok()).unwrap_or_default();
    let result: Result<(), Box<dyn std::error::Error>> = match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        [] => {
            let socket: PathBuf = std::env::var_os("WAKE_SOCKET").unwrap_or_else(|| config::DEFAULT_SOCKET.into()).into();
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(Into::into)
                .and_then(|rt| rt.block_on(service::run(root, &socket)))
        }
        ["bench"] => bench(&Config::load(&root)).map_err(Into::into),
        [path] if path.ends_with(".wav") => wav(&Config::load(&root), Path::new(path)).map_err(Into::into),
        _ => {
            eprintln!("usage: raspidr-wake | raspidr-wake FILE.wav | raspidr-wake bench");
            std::process::exit(2);
        }
    };
    if let Err(e) = result {
        eprintln!("[RUN] failed: {e}");
        std::process::exit(1);
    }
}
