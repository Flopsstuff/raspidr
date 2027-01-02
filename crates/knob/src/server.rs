//! The unix socket the assistant talks to — the protocol of src/knob.py, newline-separated text:
//!
//!     assistant → knob:  mode <ring mode>
//!                        volume <level> | +<steps> | -<steps>
//!                        wake on | wake off               (the switch of the long press)
//!     knob → assistant:  wake on | wake off, press, double, summon,
//!                        battery <percent>|unknown charger|battery,
//!                        volume <level> <levels>          (on connect and on every turn of the knob)
//!                        volume <level> <levels> asked    (the answer to `volume`, once it has been applied)
//!
//! Each client gets a reader and a writer task; everything they see comes to the main loop as an `Event`.

use std::io;
use std::path::{Path, PathBuf};

use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixListener;
use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver, UnboundedSender};

pub const DEFAULT_SOCKET: &str = "/tmp/raspidr-knob.sock";

pub enum Event {
    Connected(u64, UnboundedSender<String>),
    Line(String),
    Disconnected(u64),
}

pub struct Server {
    path: PathBuf,
    clients: Vec<(u64, UnboundedSender<String>)>,
}

impl Server {
    /// Binds the socket (replacing a stale one) and starts accepting. Events arrive on the returned channel.
    pub fn listen(path: &Path) -> io::Result<(Self, UnboundedReceiver<Event>)> {
        let _ = std::fs::remove_file(path);
        let listener = UnixListener::bind(path)?;
        let (events, rx) = unbounded_channel();
        tokio::spawn(async move {
            let mut id = 0u64;
            while let Ok((stream, _)) = listener.accept().await {
                id += 1;
                let (read, mut write) = stream.into_split();
                let (tx, mut out) = unbounded_channel::<String>();
                if events.send(Event::Connected(id, tx)).is_err() {
                    return;
                }
                tokio::spawn(async move {
                    while let Some(line) = out.recv().await {
                        if write.write_all(line.as_bytes()).await.is_err() || write.write_all(b"\n").await.is_err() {
                            break;
                        }
                    }
                });
                let events = events.clone();
                tokio::spawn(async move {
                    let mut lines = BufReader::new(read).lines();
                    while let Ok(Some(line)) = lines.next_line().await {
                        if events.send(Event::Line(line.trim().to_string())).is_err() {
                            return;
                        }
                    }
                    let _ = events.send(Event::Disconnected(id));
                });
            }
        });
        Ok((Self { path: path.to_path_buf(), clients: Vec::new() }, rx))
    }

    pub fn add(&mut self, id: u64, tx: UnboundedSender<String>) {
        self.clients.push((id, tx));
    }

    pub fn remove(&mut self, id: u64) {
        self.clients.retain(|(c, _)| *c != id); // dropping the sender ends the client's writer task
    }

    /// To every client.
    pub fn send(&self, line: &str) {
        for (_, tx) in &self.clients {
            let _ = tx.send(line.to_string());
        }
    }

    /// To one client (the state it gets on connect).
    pub fn send_to(&self, id: u64, line: &str) {
        if let Some((_, tx)) = self.clients.iter().find(|(c, _)| *c == id) {
            let _ = tx.send(line.to_string());
        }
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}
