//! The service: the microphone (arecord, as the assistant opens it) into the detector, and the socket.
//!
//! While a client holds a pause — the assistant does for the length of a conversation — there is no arecord and
//! the models are not in memory: the process is about a megabyte asleep on the socket.  Loading them again takes
//! well under a second, and the detector needs two seconds of sound before its first score anyway.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};

use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::{Child, ChildStdout, Command};
use tokio::signal::unix::{signal, SignalKind};

use crate::config::Config;
use crate::detector::{Detector, Heard};
use crate::features::Features;
use crate::log;
use crate::mlp::Mlp;
use crate::server::{Event, Server};
use crate::{FRAME, RATE};

/// How often the log says how much of the time the models actually ran.
const STATS_EVERY: Duration = Duration::from_secs(300);
/// Between attempts to start listening when the microphone or the models are not there.
const RETRY: Duration = Duration::from_secs(5);

/// Frames of sound out of a stream of bytes.  The loop below waits for a frame and for other things at once, and
/// gives up the wait whenever one of the others happens — so the bytes of a frame read so far are kept here, not in
/// the wait.  (`read_exact` would lose them, and every sample after that would be cut at the wrong byte.)
struct Frames<R> {
    source: R,
    bytes: Vec<u8>,
    filled: usize,
    samples: Vec<i16>,
}

impl<R: AsyncRead + Unpin> Frames<R> {
    fn new(source: R) -> Self {
        Self { source, bytes: vec![0; FRAME * 2], filled: 0, samples: vec![0; FRAME] }
    }

    /// Waits for the rest of the next frame; safe to give up and call again.
    async fn next(&mut self) -> std::io::Result<&[i16]> {
        while self.filled < self.bytes.len() {
            match self.source.read(&mut self.bytes[self.filled..]).await? {
                0 => return Err(std::io::ErrorKind::UnexpectedEof.into()),
                n => self.filled += n,
            }
        }
        self.filled = 0;
        for (sample, pair) in self.samples.iter_mut().zip(self.bytes.chunks_exact(2)) {
            *sample = i16::from_le_bytes([pair[0], pair[1]]);
        }
        Ok(&self.samples)
    }
}

/// What exists only while listening.
struct Ears {
    detector: Detector,
    _arecord: Child, // killed when dropped
    sound: Frames<ChildStdout>,
}

pub fn detector(config: &Config) -> Result<Detector, String> {
    let folder = config.features.as_ref().ok_or(
        "openWakeWord's melspectrogram.onnx and embedding_model.onnx not found: `./raspidr.sh install` downloads them \
         into .venv, or name their folder in RASPIDR_WAKE_FEATURES",
    )?;
    let features = Features::load(folder).map_err(|e| format!("{}: {e:#}", folder.display()))?;
    Detector::new(features, Mlp::load(&config.model)?, config.threshold, config.patience, config.gate_db)
}

fn listen(config: &Config) -> Result<Ears, String> {
    let started = Instant::now();
    let detector = detector(config)?;
    let mut arecord = Command::new("arecord")
        .args(["-q", "-D", &config.mic, "-f", "S16_LE", "-r", &RATE.to_string(), "-c", "1", "-t", "raw"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .map_err(|e| format!("arecord: {e}"))?;
    let sound = arecord.stdout.take().ok_or("arecord: no output")?;
    log!("[RUN] listening (models loaded in {} ms)", started.elapsed().as_millis());
    Ok(Ears { detector, _arecord: arecord, sound: Frames::new(sound) })
}

/// Starts listening, or notes when to try again.
fn start(config: &Config, ears: &mut Option<Ears>, retry_at: &mut Option<tokio::time::Instant>) {
    match listen(config) {
        Ok(new) => (*ears, *retry_at) = (Some(new), None),
        Err(why) => {
            log!("[RUN] cannot listen: {why} — trying again in {} s", RETRY.as_secs());
            *retry_at = Some(tokio::time::Instant::now() + RETRY);
        }
    }
}

/// What the detector makes of the next frame of sound; never returns while there are no ears.
async fn hear(ears: &mut Option<Ears>) -> Result<Heard, String> {
    let Some(ears) = ears else { return std::future::pending().await };
    let frame = ears.sound.next().await.map_err(|e| format!("arecord ended ({e})"))?;
    ears.detector.frame(frame).map_err(|e| format!("the models failed: {e:#}"))
}

fn state(ears: &Option<Ears>, paused: bool) -> &'static str {
    match (paused, ears) {
        (true, _) => "state paused",
        (false, Some(_)) => "state listening",
        (false, None) => "state waiting",
    }
}

pub async fn run(root: PathBuf, socket: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let config = Config::load(&root);
    log!(
        "[RUN] model {}, threshold {}, patience {}, gate {}; socket {}",
        config.model.file_stem().unwrap_or_default().to_string_lossy(),
        config.threshold,
        config.patience,
        if config.gate_db > 0.0 { format!("{} dB", config.gate_db) } else { "off".into() },
        socket.display()
    );
    let (mut server, mut events) = Server::listen(socket)?;
    let (mut terminate, mut interrupt) = (signal(SignalKind::terminate())?, signal(SignalKind::interrupt())?);
    let mut holds: Vec<u64> = Vec::new(); // the clients that asked for a pause
    let (mut ears, mut retry_at) = (None, None);
    start(&config, &mut ears, &mut retry_at);
    let mut stats = tokio::time::interval(STATS_EVERY);
    stats.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);

    loop {
        let before = state(&ears, !holds.is_empty());
        tokio::select! {
            heard = hear(&mut ears) => {
                match heard {
                    Ok(heard) if heard.fired => {
                        let score = heard.score.unwrap_or_default();
                        log!("[WAKE] score={score:.3}");
                        server.send(&format!("wake {score:.3}"));
                    }
                    Ok(_) => {}
                    Err(why) => {
                        log!("[RUN] {why} — trying again in {} s", RETRY.as_secs());
                        ears = None;
                        retry_at = Some(tokio::time::Instant::now() + RETRY);
                    }
                }
            }
            Some(event) = events.recv() => match event {
                Event::Connected(id, tx) => {
                    server.add(id, tx);
                    server.send_to(id, before);
                }
                Event::Line(id, line) => match line.as_str() {
                    "pause" if !holds.contains(&id) => holds.push(id),
                    "resume" => holds.retain(|held| *held != id),
                    _ => {}
                },
                Event::Disconnected(id) => {
                    // a client that died in the middle of a conversation must not leave the speaker deaf
                    holds.retain(|held| *held != id);
                    server.remove(id);
                }
            },
            _ = tokio::time::sleep_until(retry_at.unwrap_or_else(tokio::time::Instant::now)), if retry_at.is_some() => {
                start(&config, &mut ears, &mut retry_at);
            }
            _ = stats.tick() => {
                if let Some((share, floor)) = ears.as_mut().and_then(|ears| ears.detector.gate_stats()) {
                    log!("[GATE] in {} min of listening the model scored {:.0}% of the frames, background {floor:.0} dBFS",
                         STATS_EVERY.as_secs() / 60, share * 100.0);
                }
            }
            _ = terminate.recv() => break,
            _ = interrupt.recv() => break,
        }
        if !holds.is_empty() {
            if ears.take().is_some() {
                log!("[PAUSE] the microphone is closed and the models unloaded");
            }
            retry_at = None;
        } else if ears.is_none() && retry_at.is_none() {
            start(&config, &mut ears, &mut retry_at); // a pause just ended
        }
        let after = state(&ears, !holds.is_empty());
        if after != before {
            server.send(after);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::AsyncWriteExt;

    /// The sound arrives in pieces of any size, and the wait for a frame is given up again and again: every
    /// frame must still come out whole and in order.
    #[tokio::test]
    async fn frames_survive_an_interrupted_wait() {
        let (mut writer, reader) = tokio::io::duplex(64);
        let sound: Vec<i16> = (0..FRAME as i32 * 3).map(|n| (n * 7 % 30011 - 15000) as i16).collect();
        let bytes: Vec<u8> = sound.iter().flat_map(|sample| sample.to_le_bytes()).collect();
        tokio::spawn(async move {
            for piece in bytes.chunks(37) {
                writer.write_all(piece).await.unwrap();
                tokio::time::sleep(Duration::from_micros(300)).await;
            }
        });
        let mut frames = Frames::new(reader);
        let (mut got, mut given_up) = (Vec::new(), 0);
        while got.len() < sound.len() {
            tokio::select! {
                frame = frames.next() => got.extend_from_slice(frame.unwrap()),
                _ = tokio::time::sleep(Duration::from_millis(2)) => given_up += 1,
            }
        }
        assert!(given_up > 10, "the wait was given up only {given_up} times: the test proves nothing");
        assert!(got == sound, "the frames are not the sound that was written");
        assert!(frames.next().await.is_err(), "the end of the stream is an error");
    }
}
