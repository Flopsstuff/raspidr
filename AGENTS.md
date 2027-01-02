# AGENTS.md

Guidance for AI coding agents working in this repository.
`CLAUDE.md` and `GEMINI.md` are symlinks to this file.

## What this is

RaspiDR — a voice assistant running on a Raspberry Pi Zero 2 W (416 MB RAM, arm64, Debian 12). Development
happens on a Mac; the code is pushed to the Pi with `./deploy.sh`. Read [docs/index.md](docs/index.md) first:
architecture, hardware quirks and wake word training are documented there.

## Layout

- `src/` — runs on the Pi. Entry point `src/assistant.py` (state machine: wake word → greeting → listen →
  Groq STT → Hermes stream → Groq TTS). `src/knob.py` is a separate process that owns the encoder, the LED ring,
  the volume and the Triki BLE token (`src/triki.py`, a wireless knob); the assistant talks to it over a unix socket. `src/wakeword.py` is also a standalone detector.
  With `RASPIDR_LIVE=on` the wake word opens a full duplex conversation with xAI's voice model instead of the
  STT → Hermes → TTS pipeline: `src/live.py` (audio loop, session, tools), `src/aec.py` (echo canceller),
  `src/xai_auth.py` (sign-in to the xAI subscription), `src/agent.py` (the voice model's partner: Grok Build run
  for the length of a call, its tools `call_agent`, `steer_agent`, `control_agent`), `src/camera.py` (frames of
  the camera; nothing uses it at the moment), `src/sessions.py` (calls
  within half an hour go on with one conversation; the archive of conversations in `~/raspidr-data/sessions/`).
- `crates/knob/` — `raspidr-knob`, the knob service in Rust (Cargo workspace in the repo root): the same encoder,
  ring, volume, battery and socket protocol as `src/knob.py`, without the Triki token, on kernel edge interrupts —
  no pigpiod, no polling. The Pi runs it in place of `knob.py` when `.env` says `RASPIDR_KNOB=rust`.
- `crates/wake/` — `raspidr-wake`, the wake word as a service in Rust: the gate on quiet, openWakeWord's features
  (run by tract, the embedding model as a stream) and the classifier of `models/*.npz` — what the idle branch of
  `src/assistant.py` does, at a third of the CPU time and a tenth of the memory. With `RASPIDR_WAKE=rust` it owns
  the microphone while the assistant waits; the assistant is its client (`WakeLink` in `src/controls.py`) and holds
  a pause for the time of a dialog.
- `src/tools/` — hardware checks (`hwtest.py`), microphone probes, sample recorder, procedural sounds.
- `training/` — wake word training (Python 3.11 venv `.venv-train` with torch 2.2.2 and `numpy<2` on the Mac, or a
  GPU machine); every script takes `--word`, the phrases of each word are in `training/words.py`.
- `models/`, `sounds/` — binary assets tracked with Git LFS.
- `docs/` — VitePress site (`npm run docs:dev` / `docs:build`), published to GitHub Pages by `.github/workflows/docs.yml`.

## Commands

```bash
.venv/bin/python src/assistant.py --text "Привет"   # Mac: Hermes + TTS without a microphone
./deploy.sh [--install] [--restart] [--logs]        # sync to the Pi / raspidr.sh install / restart / follow journal
./raspidr.sh install|uninstall|start|stop|restart|status|logs   # on the Pi: systemd units raspidr-knob, raspidr-assistant
./raspidr.sh knob                                    # on the Pi: switch only the knob unit to what RASPIDR_KNOB says
./raspidr.sh wake                                    # on the Pi: add or remove the wake word unit for what RASPIDR_WAKE says
cargo test                                           # Mac: the pure parts of crates/knob and crates/wake
cargo pi                                             # Mac: static arm64 binary of raspidr-knob (deploy.sh does it too)
crates/wake/cross/build.sh                           # Mac: the same for raspidr-wake; tract needs Xcode's clang (deploy.sh does it too)
curl -H "Authorization: Bearer $RASPIDR_API_TOKEN" --data-binary 'Текст' http://$PI_HOST:8765/say   # speak via the API
npm run docs:dev                                     # docs preview
```

The Python code has no test suite; `src/tools/hwtest.py` is a manual hardware check on the Pi. `crates/knob` has unit
tests, and its ring is checked frame by frame against `src/leds.py`: after changing an animation there, rerun
`python3 crates/knob/tests/golden/gen.py` and port the change to `crates/knob/src/frames.rs`. `crates/wake` is
checked the same way against `QuietGate`, `NpzModel` and openWakeWord's features: after changing the gate or the
model's arithmetic in `src/wakeword.py`, rerun `.venv/bin/python crates/wake/tests/golden/gen.py` and port the change.
Its test of the features needs openWakeWord's ONNX models from `.venv` and says SKIPPED without them.

## Conventions

- Configuration and all hosts/addresses live in `.env` (template: `.env.example`); never hardcode IPs, hostnames or keys.
- Comments, docstrings, docs and runtime log messages are in English (older log messages are still Russian — new ones
  aren't). Russian data (system prompt, phrase lists, the wake phrase «хэй пидор») stays Russian.
- Commit messages start with a gitmoji (`✨`, `🐛`, `♻️`, `📝`, …) followed by an English sentence.
- Pull requests are merged with a squash, and only when the owner says so for that pull request. After the merge the
  branch is deleted on GitHub and locally, and the working tree goes back to an up-to-date `main`
  (`gh pr merge <n> --squash --delete-branch` does all three when it is run with the pull request's branch checked
  out; run from `main` it leaves `main` behind — follow it with `git pull --ff-only`).
- Voice recordings (`hey-peedor/`, `recordings/`) and datasets (`training/data/`) are never committed.

## Pi gotchas

- Memory is tight: keep the assistant's RSS around 200 MB; no heavy processes.
- PulseAudio grabs the sound card → `assistant.py` stops it on start; ALSA dmix/dsnoop share the device.
- `numpy<2` on the Pi (tflite-runtime 2.14), `OPENBLAS_NUM_THREADS=1` (set in code) or CPU goes to ~300%.
- Restarting by hand: `pkill -f` patterns must not match the ssh command line itself — use `[a]ssistant`, `[k]nob`.
- The ring (SPI) and the encoder belong to the knob service (`knob.py` or `raspidr-knob`); anything else that drives
  them directly (`wakeword.py`, `hwtest.py`, `assistant.py --leds pi`) conflicts with it.
- With `RASPIDR_KNOB=rust` pigpiod is stopped and disabled: `hwtest.py` and the Python knob need
  `sudo systemctl start pigpiod` first.
- With `RASPIDR_WAKE=rust` nothing in `src/assistant.py` may import `openwakeword` on the way to IDLE: the package
  is 108 MB and 15 s on the Pi, and not loading it is most of what the wake word service saves.
