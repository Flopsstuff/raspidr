//! The unix socket the assistant talks to (WAKE_SOCKET, default /tmp/raspidr-wake.sock), newline-separated text:
//!
//!     service → client:  state listening | paused | waiting      (on connect and on every change)
//!                        wake <score>                            (the phrase was said)
//!     client → service:  pause     close the microphone and unload the models until `resume`
//!                        resume    …or until this client goes away
//!
//! `waiting`: the service wants to listen and cannot — no microphone, or no models.  Several clients may be
//! connected; the service is paused while any of them holds a pause.  Each client gets a reader and a writer task;
//! everything they see comes to the main loop as an `Event`.

use std::io;
use std::path::{Path, PathBuf};

use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixListener;
use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver, UnboundedSender};

pub enum Event {
    Connected(u64, UnboundedSender<String>),
    Line(u64, String),
    Disconnected(u64),
}

pub struct Server {
    path: PathBuf,
    clients: Vec<(u64, UnboundedSender<String>)>,
}

impl Server {
    /// Binds the socket (replacing a stale one) and starts accepting.  Events arrive on the returned channel.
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
                        if events.send(Event::Line(id, line.trim().to_string())).is_err() {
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
