# Architecture: the RaspiDR voice assistant

A speaker built on a Raspberry Pi Zero 2 W listens for «хэй пидор» ("hey peedor"), greets you, records the question,
transcribes it with cloud STT, hands it to the Hermes LLM agent and speaks the answer chunk by chunk while it is still being generated.
Each stage is shown by its own animation on the NeoPixel ring. The encoder sets the volume and switches the wake word
off and on; a separate knob service owns it. Hardware: [hardware.md](hardware.md);
wake word training: [wakeword_training.md](wakeword_training.md).

## Components

![RaspiDR architecture: hardware, the two Pi services, Hermes on the LAN, Groq / xAI in the cloud](images/architecture.jpg)

```
 ┌──────────── Pi Zero 2 W  ($PI_HOST) ─────────────────────────┐        ┌─ LAN ────────────────────────────┐
 │ WM8960 mic ─ arecord 16 kHz ─┐                               │        │ Hermes Agent (Nous Research)     │
 │                              ▼                               │  HTTP  │ $HERMES_API_URL                  │
 │   openWakeWord features (tflite) → hey_peedor.npz (numpy)    │ ─────► │ OpenAI-compatible, SSE stream    │
 │   Silero VAD (onnxruntime) — end of utterance                │        └──────────────────────────────────┘
 │   src/assistant.py — state machine                           │        ┌─ cloud ──────────────────────────┐
 │   Player / LoopPlayer ─ aplay (dmix) ─ TPA3118 speakers      │ HTTPS  │ Groq: STT whisper-large-v3-turbo │
 │   ↕ unix socket (ring modes / press, wake on|off)            │ ─────► │       TTS orpheus-v1 (troy)      │
 │   knob service — encoder, LED ring (SPI), amixer, battery    │        │ xAI:  TTS (fallback, leo)        │
 │     └ src/triki.py — Triki BLE token (bleak → BlueZ)  ◄ BLE ─┼─ Żabka Triki cap (wireless knob)       │
 └──────────────────────────────────────────────────────────────┘        │                                  │
 Mac (development): code, wake word training, deploy.sh → rsync          └──────────────────────────────────┘
```

## Voice loop

![RaspiDR voice loop: states, transitions and ring animations](images/voice-loop.jpg)

*The "0.4 s, follow-up" arrow starts at SPEAK, not THINK: the follow-up listening begins 0.4 s after the answer.
The table and transitions below are authoritative.*

| State | What happens | Ring (center off — it's the knob's mute dot; brightness 0.06) | Sound |
|---|---|---|---|
| IDLE | waiting for the wake word (score ≥ 0.5 for two consecutive frames); the models only run on sound (see below) | off | — |
| GREET | greeting; the microphone is not listened to | fast white comet | `sounds/greetings/*.wav` (random, never the same one twice in a row) |
| LISTEN | recording the utterance in pieces: Silero VAD, a 0.7 s pause sends a piece to STT while listening goes on, the phrase ends after 2 s without speech, max 30 s, 0.3 s of pre-roll | rainbow comet | — |
| THINK | Groq STT → Hermes (streaming) | amber breathing | after 1 s, looping "drops" (`sounds/think/drops.wav`) |
| THINK (long) | Hermes > 5 s (accessing memory/tools) | spinning amber light | once «Секунду, смотрю…» ("One sec, looking…") (`sounds/wait/`), then drops again |
| SPEAK | queue of TTS chunks | two blue dots moving toward each other | the answer |
| ERROR | API failure | three red flashes | — |

Transitions: IDLE → GREET → LISTEN → THINK → SPEAK → (0.4 s) LISTEN "conversation follow-up" → no utterance for 5 s → IDLE.
After the greeting we also wait 5 s for an utterance. A short press of the encoder button (Enter on the Mac) while
anything is going on: stops sound, cancels the request, returns to IDLE. In IDLE a short press starts LISTEN right away,
like the wake word but without the greeting. After any answer the wake word is ignored for another 1.5 s (model window ~1.3 s;
the speaker hears itself).

MUTE: a long press switches the wake word off — the assistant interrupts whatever it was doing and closes the microphone
(`arecord` exits, nothing is recorded) until the next long press. See [Encoder](#encoder-knob-service).

## /say API: speech on request

Other agents can make the speaker say something: `src/api.py`, a stdlib HTTP server inside the assistant process.

```bash
curl -H "Authorization: Bearer $RASPIDR_API_TOKEN" --data-binary 'Привет от агента' http://$PI_HOST:8765/say
curl -H "Authorization: Bearer $RASPIDR_API_TOKEN" -H 'Content-Type: application/json' \
     -d '{"text": "Привет от агента"}' http://$PI_HOST:8765/say
# → 200 {"ok": true, "chunks": 1}
```

- Auth: `Authorization: Bearer <RASPIDR_API_TOKEN>` (from `.env`); without a token in `.env` the API is off.
  Port `RASPIDR_API_PORT` (8765), all interfaces, plain HTTP — keep it inside the LAN.
- The text (up to 2000 characters) is cleaned and split like an answer (`Chunker`) and synthesized the same way
  (Groq, on any error xAI). The response comes once all chunks are synthesized; playback starts with the first one.
- It plays when the speaker is free: a dialog in progress (including the follow-up listening) is not interrupted.
  State ANNOUNCE, "speak" animation on the ring; the wake word is ignored for `--mute-after` afterwards. A short press
  cuts it off. With the wake word switched off it still speaks — only the microphone is off.
- Afterwards, as after an answer, it listens for a reply for `--followup-timeout` (5 s) without the wake word, and the
  spoken text goes into the dialog history as an assistant message — so a reply like «перенеси на четыре» reaches Hermes
  with its context. `--no-followup` turns the listening off.
- Errors: 400 no text / too long / bad JSON, 401 wrong token, 404 / 405, 413 body over 16 KB, 502 TTS failed.

## Live mode: a full duplex conversation

With `--live` (`RASPIDR_LIVE=on` in `.env`) the wake word, the button or the Triki cap open a realtime session with
xAI's voice model (`grok-voice-latest`) in place of the STT → Hermes → TTS pipeline. The model hears the microphone
all the time, decides itself when a turn is over, answers in its own voice and can be interrupted. `src/live.py` also
runs on its own, without the assistant: `.venv/bin/python src/live.py`.

- **Sign-in** (`src/xai_auth.py`): `.venv/bin/python src/xai_auth.py login` on the Pi prints a link and a code (OAuth
  device flow) and keeps the subscription's tokens in `~/.local/state/raspidr/xai.json`; the OAuth client id it
  signs in as is a setting, `RASPIDR_XAI_CLIENT_ID`, not a part of the code. Without a sign-in the session
  is paid through `XAI_API_KEY`; `RASPIDR_XAI_AUTH=auto|subscription|api-key` picks. Either way each session is opened
  with a short-lived client secret.
- **Audio** (`Duplex` in `live.py`): one loop on the codec's clock — a 20 ms microphone frame in, a 20 ms speaker
  frame out. The microphone goes up as 16 kHz PCM; the answer comes down at 48 kHz, the card's own rate. `aplay`
  starts before `arecord` and gets a 4 kB pipe, and microphone frames that pile up are dropped: inside the assistant's
  process the loop used to fall behind at the start, and the hidden delay took the echo out of the canceller's reach.
- **Echo** (`src/aec.py`, libspeexdsp through ctypes): what is played is subtracted from the microphone, delayed by
  the speaker → microphone latency that `live.py --calibrate` measured (~120 ms, kept in
  `~/.local/state/raspidr/live.json`). Measured: the speaker's own voice drops by 18–40 dB in the microphone, the
  model doesn't hear itself and a person can talk over it.
- **Tools** of the model: `end_conversation` (it hangs up after saying goodbye), `set_volume` (through the knob
  service, in percent or a step up/down), `mute_microphone` (asked to stop listening for good: after its goodbye the
  knob switches the wake word and the microphone off, as the long press does — only the long press brings them back), the three tools of the agent (below), and xAI's own web search
  (on unless `.env` says `RASPIDR_LIVE_WEB_SEARCH=off`).
  Its instructions also carry the date and time, the battery charge and the volume.
- **The agent** (`src/agent.py`): the voice model talks, its partner does. The partner is Grok Build, xAI's agent
  for the terminal, installed on the speaker (`curl -fsSL https://x.ai/cli/install.sh | bash`, `grok login`) and
  run as `grok agent stdio` for the length of a call; `agent.py` speaks ACP (JSON-RPC, a message per line) to it.
  The voice model has three tools: `call_agent` hands it a task in words, `steer_agent` corrects the task under
  way (it is interrupted and Grok goes on in the same session with the correction), `control_agent` asks what
  it is doing or stops it. One task runs at a time, the next ones wait. An answer that comes within 8 s goes
  back as the tool call's own; a later one is put into the conversation as a message of the agent's, once
  nobody has spoken for 0.7 s, and the voice model says it aloud. To the user the two are one Iris: the voice model's
  instructions make it speak of the agent's work in the first person («сейчас посмотрю», «нашла») and never
  mention an agent. While the agent works the call is not ended
  for silence; a task is interrupted after 10 minutes, and at the hang-up. A Grok that does not end a task within
  10 s of being interrupted is stopped, so a hung task cannot hold the queue or the call. The agent's session goes with the
  conversation: its id is kept in the session's card, and a call that goes on with the conversation opens
  Grok into the same session (`session/resume`), so it remembers what it did. Grok is ready 1.5–4 s after the
  call starts and takes about 110 MB, most of it its own program's pages.
  Grok works in `~/raspidr-data` (`RASPIDR_AGENT_DIR`): the archive of the conversations, `sessions/`, is there
  for it to read, so are the speaker's logs (`logs/`: the battery's `power.csv`), and `agent/` is for what it
  makes itself. What it is and what it is for is written in
  `AGENTS.md` in that folder, the file Grok reads by itself at the start of every session: `agent.py` makes it
  from its `ABOUT` when it is missing, and it is the owner's to edit from then on. Grok reads it only in a
  folder it trusts, so `agent.py` has the folder trusted once (`grok --trust inspect`). A folder with many
  files costs time: with the whole home folder (25 000 files) Grok was ready after 14 s, not 2–5.
  Every tool of Grok's is approved (`RASPIDR_AGENT_APPROVE`): nobody is there to press "allow". So it is
  confined (`RASPIDR_AGENT_SANDBOX`): Grok's own sandbox needs Landlock, which the Raspberry Pi kernel does not
  have, so `agent.py` starts it under bubblewrap — the system is read-only, the home folder is writable, `/tmp`
  and `/run` are its own, it sees no other process, has no sudo, no sound card and no GPIO; `~/.ssh`, the
  project's `.env` and the speaker's sign-in to xAI are hidden from it. `folder` leaves only the agent's folder
  writable, `off` takes the confinement away — the agent is then
  the user, who has sudo without a password. In every mode Grok's environment is the assistant's without the
  speaker's settings and keys and without the owner's ssh agent. What the confinement is not: a defence against
  an agent that rewrites what runs outside it later. The home folder holds the speaker's own code and `~/.bashrc`,
  and `~/.grok` — Grok's program and the record of the folders it trusts — is writable in both confined modes; the
  owner has judged that out of scope for a speaker with one owner. With `--sessions off` the agent is not used at
  all: Grok keeps its sessions on disk, and that mode promises that nothing is kept. `.venv/bin/python src/agent.py "…"` gives it a task by hand.
  The camera is not part of the live mode for now: the `look` tool is gone, and `src/camera.py` waits for the
  agent to take it over.
- **In the assistant** (state `live`): the greeting plays while the session opens (~1.2–1.8 s), and what the
  microphone heard meanwhile is sent once it is ready; the button hangs up; a minute of silence ends the call.
- **Sessions** (`src/sessions.py`): a call within half an hour of the last thing said (`RASPIDR_SESSION_TIMEOUT_MIN`)
  is opened into the same xAI conversation — `&conversation_id=` in the address, `resumption` in the settings — so the
  model remembers the earlier calls: «пока» ends a call, not the conversation. The open session is kept in
  `current.json` and outlives a restart and a reboot. xAI does not say when it has forgotten a conversation, it
  starts an empty one under the same id: nothing replayed where something was kept means a new session. When the
  socket drops in the middle of a call it is opened again into the same conversation (three attempts) while the
  audio loop goes on. `RASPIDR_SESSION_GREET=off` skips the greeting when the conversation goes on.
- **Archive**: every session has a folder, `~/raspidr-data/sessions/2027-01/2027-01-02_00-41-07/` (the local time
  its first call started; `RASPIDR_SESSIONS_DIR`): `events.jsonl` — a line per event (the turns, the tool calls and
  their answers, the agent's late answers, the start and the end of every call, reconnections), `transcript.md` — the same for reading,
  `session.json` — its card (with the id of the agent's session). No audio is kept. It is written as the call goes,
  by a thread of its own, every line forced to the card. A call in which nothing was said leaves no trace, and a
  session gets its folder with its first turn: the wake word goes off by mistake now and then. xAI keeps nothing of
  an answer the user talked over and sends no final text for it, so `live.py` puts the text of every answer together
  from its pieces; `transcript.md` shows about as much of a cut answer as was played, `events.jsonl` has all of it
  with the seconds. Sessions older than `RASPIDR_SESSIONS_KEEP_DAYS` (a year) are deleted, and the oldest ones when
  the card has less than `RASPIDR_SESSIONS_MIN_FREE_GB` free — unless the archive is too small to be the cause.
  `.venv/bin/python src/sessions.py` lists the archive, `--clean` cleans it now. The archive holds what was said at
  home: it lives outside the project and is never deployed or committed.
- **Voice**: `RASPIDR_LIVE_VOICE` (default `luna`; any xAI voice). The greetings in `sounds/greetings/` are recorded
  in the same voice by `src/tools/make_greetings.py` from `phrases.tsv`.
- **Cost** (2027-01-01): 13–14 % of all cores during a call (2 % idle); the agent adds about a quarter of one core
  while it works on a task and nothing while it waits.

## Encoder: knob service

The knob service is a separate process that owns the encoder, the ring, the volume and the UPS battery. Volume and the
ring keep working while the assistant restarts or is down; the assistant reconnects on its own and resends its ring mode.

It exists twice, with the same behavior and the same socket protocol; `RASPIDR_KNOB` in `.env` picks the one the
`raspidr-knob` unit runs:

| | `python` (default) — `src/knob.py` | `rust` — `crates/knob`, binary `bin/raspidr-knob` |
|---|---|---|
| pins | `pigpiod` samples them every 10 µs, the button is polled at 50 Hz | kernel edge interrupts (GPIO character device); press / double click / long press from the kernel's timestamps, the only timer runs while the button is held |
| ring | a thread at 25 FPS, always | drawn only while something moves; static — no timer at all |
| at idle (2027-01-01) | `knob.py` 3.8% + `pigpiod` 5.2% of a core, ~20 MB | nothing wakes it between the battery reads (one a minute); 0.5–0.7 MB, one thread |
| Triki token | yes | no |
| thresholds | in the code | `RASPIDR_SHUTDOWN_VOLTS` (3.6), `RASPIDR_LOW_BATTERY` (15) in `.env` |
| volume after a boot | the speaker's maximum (the sound card's boot script resets it) | the level it had: kept in `knob.json`, put back at start |
| battery on record | `tools/powerlog.py log`, run by hand | every reading, one a minute, appended to `RASPIDR_POWER_LOG` (`~/raspidr-data/logs/power.csv`) |

The Rust knob is not a rewrite of the behavior: its ring is checked frame by frame against `leds.py`
(`crates/knob/tests/golden`), and the table below holds for both.

| Action | What happens | Ring | Sound (`sounds/knob/`) |
|---|---|---|---|
| turn | `Speaker` 94..127 in 24 steps (~1.4 dB, one per detent) | level bar green → yellow, 4 steps per LED, holds 1.5 s; the edge LED blinks at the limit | `tick_up` / `tick_down`, `bump` at the limit; none while the speaker is talking |
| long press (0.8 s, fires while held) | wake word + microphone off | warm red ring goes out LED by LED backwards, then a **dim red center dot** while off | `wake_off`: two notes down |
| long press again | back on | cool white LEDs light up one by one forward and fade | `wake_on`: two notes up |
| short press | assistant busy — interrupt; idle — start listening without the wake word | (the assistant's own animations) | — |
| double click (within 0.4 s) | shows the battery charge; the first click still goes out as a press right away, the second as `double`, which drops the listening the first one started | charge bar red (empty) → green (full), holds 2.5 s | `battery`: one soft note |
| battery below 15%, not charging | stays until above 18% or the charger is plugged in | **steady** amber LED 0 on top of everything | `battery_low`: two low notes, once |
| cell below 3.55 V (Rust knob: `RASPIDR_SHUTDOWN_VOLTS`, 3.6 V by default) on battery, `SHUTDOWN_READS` reads in a row, one per `BATTERY_POLL_S` | clean `sudo systemctl poweroff`; the gauge's % is not trusted near empty (on 2026-09-27 it showed 0% an hour before the cell hit 2.83 V and the Pi died without a shutdown; 3.55 V leaves ~1 h in the cell) | the ring drains amber over and over | `battery_low`, then `power_off` |
| charger plugged in / out (GPIO4) | — | green fills the ring from LED 0 both ways / a full amber ring drains back | `power_on` / `power_off`: three notes up / down |

The battery is read from the UPS-Lite CW2015 gauge (I2C `0x62`) every `BATTERY_POLL_S` seconds (`src/knob.py`); charger changes come from the power-good
GPIO4 right away. If the gauge doesn't answer (pogo pins), the log says so once and the double click just knocks (`bump`).
Feedback is drawn as a `Ring.overlay` on top of whatever mode the assistant set. The on/off state survives restarts
(`~/.config/raspidr/knob.json`). The volume stays in the ALSA mixer only until the next boot — the sound card's unit
restores its own state file with the speaker at the maximum (see [hardware](hardware.md#wm8960-audio-hat)) — so the Rust
knob also writes the level to `knob.json`, 2 s after the last step, and applies it when it starts. Sounds are generated
by `tools/make_sounds.py knob`.

Protocol — unix socket `KNOB_SOCKET` (default `/tmp/raspidr-knob.sock`), one text line per message:

```
assistant → knob:  mode off|greet|listen|think|think_long|speak|error
                   volume 12 | +2 | -3  (a level 1..24 or steps; the ring shows the bar, no tick)
                   wake on | wake off   (the switch of the long press, with its sound and ring)
knob → assistant:  wake on | wake off   (right after connecting and on every toggle)
                   press                (short press)
                   double               (second click of a double click)
                   summon               (Triki button: busy — interrupt, idle — greeting + listening)
                   battery 73|unknown charger|battery
                                        (right after connecting and whenever the rounded % or the power source changes)
                   volume 12 24         (level and number of levels: right after connecting and on every turn)
                   volume 12 24 asked   (the answer to `volume`, once it has been applied)
```

When the assistant disconnects, the ring goes to `off`. `assistant.py --leds pi` drives the ring and the button directly
(no knob service); `wakeword.py` and `tools/hwtest.py` also drive the ring directly, so stop the knob before running them.

### Triki token: a wireless knob

The knob service also runs `src/triki.py` in its own thread: a BLE client (bleak → BlueZ) for the Żabka Triki bottle
cap (nRF52810 + LSM6DSL). Protocol and radio details are in [hardware.md](hardware.md#triki-ble-token).

| Action | What happens |
|---|---|
| button, token asleep | it wakes and advertises; caught within ~1 s → `summon`: greeting + listening (or interrupt, if busy); connect, IMU stream 26 Hz |
| button, connected | `summon` again — the second press cancels the listening the first one started |
| cap up / PCB up (held still 0.4 s) | microphone off / on — the same as the encoder's long press, with its sound and ring |
| turn it lying flat | volume, one step per 15°, clockwise seen from above = louder (either face up) |
| 1 min without motion or presses | disconnect, `tick_down` |

The token has no sleep command: it sleeps on its own ~180 s after a disconnect or after its button was last pressed,
never while connected, and a press while it's still advertising only restarts that timer — nothing on air tells it
apart. So after the idle disconnect the service waits ("cooling"): gone from the air → asleep, the next sighting is a
press. Still on air 190 s after the disconnect → the button was pressed meanwhile → reconnect quietly (`tick_up` +
the volume bar, no greeting — it would come minutes late). The encoder turned or pressed while the token is still
awake → someone is at the speaker → take it back quietly right away; the encoder in use also keeps a connected token
from the idle disconnect. A lost link (out of range) reconnects quietly too.
Scanning runs 0.2 s every second. `TRIKI_NAME` in `.env` is the advertised name prefix (default `Triki`, empty — off).
`tools/triki_probe.py` explores the token by hand: `--watch` (air only), a streaming session, `--cmd <hex>`.

### Wake word CPU

openWakeWord costs ~27 ms of CPU per 80 ms frame on the Pi (embedding model 21 ms, melspectrogram 4 ms, our MLP 2 ms),
so the assistant saves it where it can:

- `wakeword.fast_features` — the stock `AudioFeatures` keeps 10 s of raw audio and copies all of it into a Python list
  on every frame (16 ms per frame); a buffer of one frame + 480 samples gives the same features.
- `wakeword.QuietGate` — in IDLE the models only run on sound at least `--gate-db 8` dB above the adaptive noise floor,
  plus 1 s of pre-roll before it and 1.5 s after. The level is measured in the 300–4000 Hz speech band, so low-frequency
  noise doesn't mask quiet phrases (see [power efficiency](power_efficiency.md)).
- Outside IDLE the models don't run at all; back in IDLE a score is computed only after 24 fresh frames, so the features
  that still hold the wake phrase can't fire it again.
- Every 5 minutes the log says how much of the waiting time the models ran and the noise floor (`[GATE] …`).

Measured with people in the room: assistant 53% → 34% of a core, whole system 17% → 12% of 4 cores; in silence the models
don't run. Also running: `arecord` ~8% (48 → 16 kHz resampling in ALSA), `pigpiod` ~4.5%, `knob.py` ~2%.

### The wake word as a service (`RASPIDR_WAKE=rust`)

With `RASPIDR_WAKE=rust` in `.env` the assistant does not compute the wake word. A separate process,
`bin/raspidr-wake` (`crates/wake`, unit `raspidr-wake`), owns the microphone while the assistant waits: the same gate
on quiet, the same openWakeWord features and the same `models/<name>.npz`, decision for decision. The assistant is
its client on a unix socket and never imports `openwakeword`.

```text
arecord 16 kHz ─► gate on quiet ─► melspectrogram ─► embedding (a stream) ─► our MLP ─► score ≥ 0.5 twice in a row
                                   └──── openWakeWord's own ONNX files, run by tract ────┘            │
                                                                       `wake 0.793` on the socket ◄───┘
```

- **The embedding model runs as a stream.** The Python detector calls it on the last 76 mel frames after every
  80 ms of sound, though only 8 of them are new. The model is convolutional along time with no padding there and a
  total stride of 8, so one run over a long sequence gives exactly the embeddings of the separate windows; only a
  Reshape at each end of the graph pins it to one window. `features.rs` takes the two Reshapes out and
  [tract](https://github.com/sonos/tract)'s pulse mode keeps the earlier activations and computes the new frames
  only. The windows end 40 ms before the newest mel frame; fed the sound 40 ms later, the Python detector gives the
  same scores within 0.0005.
- **On the Pi**: about 8.5 ms of CPU per frame that passes the gate (the features 7.9 — melspectrogram 1.2 and
  embedding 6.4 of it — the MLP 0.25, the gate 0.15) against 27 in the assistant. Run whole window by whole window
  the embedding model alone takes 20 ms in TFLite, 35 in ONNX Runtime and 47 in tract — the stream is what makes it
  cheaper, not the language.
- **Memory**: 18 MB resident while it listens, of which 4.6 MB is its own data and the rest pages of the binary;
  the assistant next to it is 42 MB instead of 180–195, and starts in 2 s instead of 13–17.
  `import openwakeword` alone was 108 MB and 15 s: it pulls in scipy, sklearn and onnxruntime.
- **A pause for the dialog.** While the assistant is not in IDLE (and while the wake word is switched off with the
  long press) it holds a pause: the service closes `arecord` and drops the models — 0.6 MB of its own data is left.
  Back in IDLE the models load in 0.6 s, and the stream needs 2 s of sound before the first score, which is also
  what keeps the tail of the speaker's own voice from waking it. A client that goes away takes its pause with it,
  so a crashed assistant does not leave the speaker deaf.
- **The assistant's loop** is the same loop without a microphone: a tick every 80 ms, or at once when the service
  says `wake`. It opens `arecord` itself only for a phrase of the STT pipeline (after the greeting without the live
  mode, and for a reply to a `/say`). The Silero VAD for that phrase is loaded from openwakeword's `vad.py` without
  importing the package, and in the live mode only when the first `/say` starts.

Protocol — unix socket `WAKE_SOCKET` (default `/tmp/raspidr-wake.sock`), one text line per message:

| Direction | Line | Meaning |
|---|---|---|
| service → client | `state listening` \| `paused` \| `waiting` | on connect and on every change; `waiting` — it wants to listen and cannot (no microphone, no models), and tries again every 5 s |
| service → client | `wake <score>` | the phrase was said; then 2 s without another firing |
| client → service | `pause` / `resume` | close the microphone and unload the models / listen again; paused while any client holds a pause |

openWakeWord's two feature models are not in the repository: the service takes `melspectrogram.onnx` and
`embedding_model.onnx` from the openwakeword package in `.venv`, where `raspidr.sh install` downloads them
(`RASPIDR_WAKE_FEATURES` names another folder). Its own settings are `RASPIDR_WAKE_THRESHOLD`, `_PATIENCE`,
`_GATE_DB` and `_MIC` — the assistant's `--threshold`, `--patience`, `--gate-db` and `--mic-device` do nothing for
the wake word in this mode.

By hand: `bin/raspidr-wake recording.wav` prints the scores over 0.1 and the firings for a 16 kHz WAV,
`bin/raspidr-wake bench` the time of each stage per frame.

### Response pipeline

```
utterance (PCM) → voice.stt(language auto-detected, prompt «хэй пидор») → clean_stt (strips «…», «—», Whisper subtitle credits)
  → hermes.stream_chat(system prompt + date/time + battery, history, question)
  → Chunker: first sentence immediately, then merged up to ~100–180 chars, long ones split at a comma
  → TTS worker: Groq Orpheus, single attempt; 429/error → straight to xAI (leo, language guessed from the chunk)
  → Player (WAV queue, aplay one at a time)
```

- **System prompt** (`assistant.system_prompt()`, built for every request): answer in the language of the question
  (usually Russian, English or Polish), 1–3 sentences, no markdown/lists/emoji; plus the current date, weekday and
  time of the Pi's timezone, and the battery charge and power source from the knob service (the gauge is polled every
  `BATTERY_POLL_S` s; "unknown" when it doesn't answer, while the charger pin is always known; mentioned only when asked).
- **Languages**: Whisper detects the language itself (no `language` parameter). For xAI TTS the language of each
  chunk is guessed from its letters: Cyrillic — `ru`, Polish diacritics — `pl`, other Latin — `en`.
- **History**: last 3 question–answer pairs; 5 minutes of silence resets it.
- The first sentence is sent to TTS separately so that audio starts as early as possible.

## Modules (`src/`)

| File | What it does |
|---|---|
| `assistant.py` | main process: state machine, STT → Hermes → TTS pipeline, stage log with timings |
| `wakeword.py` | `NpzModel` (custom numpy model), `resolve_model`, `Greeter`; run on its own, a detector without the assistant (`--test`, `--wav`) |
| `knob.py` | knob service: encoder → volume / wake word on-off / interrupt / battery bar, owns the ring, UPS battery (CW2015 + GPIO4), unix socket for the assistant |
| `triki.py` | Triki BLE token client (runs inside the knob): scan / connect / IMU stream → gestures (summon, flip, turn) |
| `leds.py` | `Ring`: modes `off/greet/listen/think/think_long/speak/error`, 25 FPS animation thread, overlays for the knob feedback; backends `pi` / `console` (Mac) / `off` |
| `audio_io.py` | `Mic` (arecord / ffmpeg avfoundation on the Mac), `Player` (queue), `LoopPlayer` (looping background) |
| `api.py` | `/say` HTTP API for other agents (bearer token), runs inside the assistant |
| `controls.py` | `KnobLink` — the assistant's side of the knob socket (acts as its ring and button); `InterruptButton` — GPIO23 directly / Enter on the Mac |
| `hermes.py` | streaming Hermes client (stdlib, SSE) |
| `live.py` | live mode: the duplex audio loop (`Duplex`), the realtime session with xAI's voice model and its tools (`Conversation`), a call in a thread for the assistant (`Call`); on its own — a conversation without the assistant, `--calibrate` |
| `sessions.py` | `Sessions`: which xAI conversation a call goes on with, and the archive of sessions (events, transcript, frames) with its cleaning; no audio, no network; on its own — lists or cleans the archive |
| `aec.py` | `EchoCanceller`: libspeexdsp's echo canceller and preprocessor through ctypes |
| `xai_auth.py` | sign-in to the xAI subscription (device code), token store, client secrets for a session; `env()` — a setting from the environment or `.env` |
| `agent.py` | `Agent`: Grok Build run under bubblewrap for a call and spoken to in ACP — tasks, corrections, stop, status; on its own — a task from the command line |
| `camera.py` | `Camera`: `rpicam-vid` kept running, `shot()` returns the newest frame at once; not used by the live mode at the moment |
| `voice.py` | Groq/xAI STT and TTS, `api_key()` (environment or `.env` in the root); written by a separate session |
| `tools/hwtest.py` | checks all hardware (I2C, UPS, ring, encoder, speakers, microphones) |
| `tools/micmeter.py`, `tools/micprobe.py` | microphone levels on the ring; "which mic goes to which channel" |
| `tools/record_samples.py` | records phrase samples, prompted by the ring → `recordings/` |
| `tools/make_sounds.py` | procedural sounds (waiting drops, knob feedback) |
| `tools/make_greetings.py` | records the greetings of `sounds/greetings/phrases.tsv` with an xAI voice (Mac, needs ffmpeg) |
| `tools/triki_probe.py` | Triki token by hand: air watch (`--watch`, scan duty `--on/--off`), a streaming session with gestures, raw RX commands (`--cmd`) |
| `tools/powerlog.py` | power draw from the battery: logs charge / volts / charger / CPU to a CSV, `report` turns stretches on battery into watts (≈, the gauge has no current sensor) |

Threads in `assistant.py`: main (reads the microphone in 80 ms frames, never blocks), response (STT + Hermes),
TTS worker, player, background player, knob socket. In `knob.py`: main (button polling 50 Hz, volume), ring animation,
encoder callbacks (pigpio), socket accept + one reader per client, Triki (asyncio loop; hands events to main via a queue).

### The Rust knob (`crates/knob/src/`)

One process, one thread (a tokio current-thread runtime): the main loop, the ring, the battery reader and the socket
clients are tasks that sleep in the same `epoll` until a pin, the socket or a timer wakes them.

| File | What it does |
|---|---|
| `main.rs` | `raspidr-knob` (the service), `--dry-run` (watch and answer the assistant, change nothing — safe next to a running `knob.py` on another `KNOB_SOCKET`; not next to the Rust service, which holds the same four GPIO lines in the kernel: stop it first), `probe` (print steps, presses and the charger: a hardware check) |
| `knob.rs` | the service loop: volume, wake word toggle, battery, low battery and the poweroff — the port of `Knob` in `knob.py` |
| `gpio.rs` | the four lines (27, 22, 23, 4) as kernel edge events: pull-ups, a 10 ms debounce on the button and 50 ms on the charger pin, none on A/B |
| `inputs.rs` | pure decoders: quadrature table, button gestures from edge timestamps |
| `ring.rs`, `frames.rs` | the ring's state and renderer; the frame functions of `leds.py` |
| `spi.rs`, `ws2812.rs` | the ring over `/dev/spidev0.0` (the waveform rpi_ws281x makes: 2.4 MHz, 3 SPI bits per LED bit); puts GPIO10 back to SPI MOSI before a frame |
| `gauge.rs` | CW2015 over `/dev/i2c-1`, with retries |
| `powerlog.rs` | the battery on record: a CSV row per reading, in the format of `tools/powerlog.py`, rotated at 2 MB |
| `server.rs` | the unix socket, one reader and one writer task per client |
| `volume.rs`, `sound.rs` | `amixer` and `aplay`, started only on a gesture |

### The wake word service (`crates/wake/src/`)

One process, one thread, as the knob: a frame of sound takes a few milliseconds and the socket waits that long.

| File | What it does |
|---|---|
| `main.rs` | `raspidr-wake` (the service), `raspidr-wake FILE.wav` (the detector over a recording), `raspidr-wake bench` |
| `service.rs` | the loop: `arecord` → the detector, the socket's clients and their pauses, a `[GATE]` line every 5 minutes |
| `detector.rs` | a frame in, "the phrase was said" out: gate → features → MLP over the last 16 embeddings → the firing rule |
| `gate.rs` | the gate on quiet — `QuietGate` of `wakeword.py` |
| `features.rs` | openWakeWord's melspectrogram and embedding models in tract, the embedding one as a stream |
| `mlp.rs`, `npz.rs` | our classifier and the reader of its `.npz` — `NpzModel` of `wakeword.py` |
| `server.rs` | the unix socket, one reader and one writer task per client |
| `config.rs` | settings from the environment and `.env` |
| `cross/build.sh` | the build for the Pi: tract needs a C compiler for its ARM kernels, Xcode's clang is enough (see the script) |
| `tests/golden/gen.py` | reference numbers from the Python detector and openWakeWord's own models for `cargo test` |
| `config.rs`, `state.rs`, `log.rs` | `.env` settings, `~/.config/raspidr/knob.json`, log lines in the format of `knob.py` |

## Audio on the Pi

- ALSA `default` = asym: capture via `dsnoop`, playback via `dmix` (`/etc/wm8960-soundcard/asound.conf`), so
  the microphone and several players work simultaneously. The card runs at 48 kHz; `pcm.capture` converts to 16 kHz
  with `rate_converter "linear"` (~1% CPU instead of ~13% with the global `samplerate`, see
  [power efficiency](power_efficiency.md)).
- PulseAudio (socket-activated user service) grabs the card → `Device or resource busy`, a volume reset, and a
  microphone that records pure zeros. It starts on every ssh login, so `raspidr.sh install` masks it for the user
  (note in `~/PULSEAUDIO_DISABLED.txt`, `raspidr.sh uninstall` unmasks). `assistant.py` also stops it on startup
  (`--keep-pulseaudio` leaves it alone).
- The mixer is saved in `/etc/wm8960-soundcard/wm8960_asound.state`: `Speaker` 127, `Speaker AC/DC` 5, `DATSEL=1`
  (the only working microphone is recorded to both channels). The knob changes `Speaker` at runtime.
- `dmix` and `dsnoop` run with `period_size 960` / `buffer_size 7680` (20 ms periods; before 2027-01-01 the default
  of 6000 frames made the speaker → microphone latency 0.63 s, now ~0.12 s), and the microphone preamp
  (`Left Input Boost Mixer LINPUT1`) is at +20 dB instead of +29 dB: at +29 the speaker's own voice clipped in the
  microphone, which no echo canceller can undo. The wake word still scores 0.99 at +20. Backups next to the files:
  `asound.conf.bak-period`, `wm8960_asound.state.bak-boost29`.
- WAVs from Groq/xAI and the greetings are written as a "stream", with a garbage length in the header; duration is computed from the file size.

## Configuration

`.env` in the project root — copy [`.env.example`](https://github.com/Flopsstuff/raspidr/blob/main/.env.example), every
variable is explained there. It is gitignored and shipped to the Pi by `deploy.sh` (mode 600):
`PI_HOST`, `PI_DIR` (deploy target), `HERMES_API_URL`, `HERMES_API_KEY`, `HERMES_MODEL`, `GROQ_API_KEY`,
`XAI_API_KEY` (also used by the training scripts), `RASPIDR_API_TOKEN`, `RASPIDR_API_PORT` (the `/say` API),
`TRIKI_NAME` (the Triki token), `RASPIDR_WAKE_MODEL` (the wake word model), `RASPIDR_WAKE` (who computes the wake
word: the assistant or the Rust service) and the service's `RASPIDR_WAKE_THRESHOLD`, `RASPIDR_WAKE_PATIENCE`,
`RASPIDR_WAKE_GATE_DB`, `RASPIDR_WAKE_MIC`, `RASPIDR_WAKE_FEATURES`, `RASPIDR_LIVE` and its `RASPIDR_LIVE_VOICE`,
`RASPIDR_XAI_CLIENT_ID`, `RASPIDR_XAI_AUTH`, `RASPIDR_LIVE_MODEL` (live mode), `RASPIDR_AGENT` and its
`RASPIDR_AGENT_BIN`, `RASPIDR_AGENT_DIR`, `RASPIDR_AGENT_MODEL`, `RASPIDR_AGENT_EFFORT`, `RASPIDR_AGENT_SANDBOX`,
`RASPIDR_AGENT_APPROVE` (the text agent),
`RASPIDR_SESSION_TIMEOUT_MIN`, `RASPIDR_SESSIONS_DIR`, `RASPIDR_SESSIONS_KEEP_DAYS`, `RASPIDR_SESSIONS_MIN_FREE_GB`,
`RASPIDR_SESSION_GREET` (its sessions and their archive). No hosts or addresses are hardcoded anywhere else.

Main `src/assistant.py` flags: `--text "вопрос"` (question text, no microphone), `--no-wake`,
`--leds knob|pi|console|off` (Pi default `knob`), `--gate-db 8` (0 — wake word models on every frame),
`--threshold`, `--listen-timeout 5`, `--followup-timeout 5`, `--no-followup`, `--end-silence 0.9`,
`--long-think 5`, `--think-sound-delay 1`, `--think-sound ""` (no drops), `--xai-voice leo`, `--mic-device`.

## Development and deployment

```bash
# Mac: test without a microphone (sound via afplay, ring in the terminal)
.venv/bin/python src/assistant.py --text "Привет, кто ты?"
.venv/bin/python src/assistant.py --no-wake          # Mac microphone via ffmpeg

./deploy.sh              # rsync to $PI_HOST:~/$PI_DIR (without .git, .venv*, training, hey-peedor, recordings);
                         # with RASPIDR_KNOB=rust also builds the Rust knob and ships it as bin/raspidr-knob,
                         # with RASPIDR_WAKE=rust the wake word service as bin/raspidr-wake

cargo test               # the unit tests of the Rust knob and of the wake word service (Mac)
cargo pi                 # the knob's static arm64 binary: rustup target add aarch64-unknown-linux-musl, once
crates/wake/cross/build.sh   # the wake word service's: also needs Xcode's clang, for tract's ARM kernels
./deploy.sh --install    # + raspidr.sh install on the Pi
./deploy.sh --restart    # + raspidr.sh restart
./deploy.sh --logs       # follow the journal of both services
```

On the Pi both processes run as systemd units, `raspidr-knob` and `raspidr-assistant` (`User=` the deploying user,
`Restart=always`, started at boot after `wm8960-soundcard` and, for the Python knob, `pigpiod`; with
`RASPIDR_KNOB=rust` the knob unit runs `bin/raspidr-knob` and `install` stops and disables `pigpiod`). With
`RASPIDR_WAKE=rust` there is also `raspidr-wake`, started before the assistant. Another unit, `raspidr-wifi-guard` (root,
runs once per boot), reloads the Wi-Fi driver or reboots when the chip's firmware failed to load and `wlan0` never
appeared (see [hardware](hardware.md#gotchas-and-observations)). `raspidr.sh` in the project root manages them
and is shipped with the code:

```bash
./raspidr.sh install     # .venv + requirements, write /etc/systemd/system/raspidr-*.service, enable and start
./raspidr.sh uninstall   # stop, disable, remove the units (.venv and ~/.config/raspidr stay)
./raspidr.sh start | stop | restart | status
./raspidr.sh logs [-f]   # journalctl -u raspidr-knob -u raspidr-wake -u raspidr-assistant
./raspidr.sh journal     # only the journal settings (also part of install)
./raspidr.sh knob        # only the knob: rewrite its unit for RASPIDR_KNOB and restart it, the assistant keeps running
./raspidr.sh wake        # only the wake word: add or remove its unit for RASPIDR_WAKE and restart the assistant
```

Memory limits: `MemoryMax=320M` for the assistant and `96M` for the knob (`32M` for the Rust one), so a runaway process is reclaimed or killed
inside its unit instead of dragging the whole Pi into swap (once this hung the Pi: Wi-Fi dropped, only a power cycle
helped). The Raspberry Pi firmware disables the memory cgroup (`cgroup_disable=memory`), so `install` appends
`cgroup_enable=memory` to `/boot/firmware/cmdline.txt` (backup `cmdline.txt.bak`); it takes effect after a reboot.

The journal is kept on disk (`/etc/systemd/journald.conf.d/raspidr.conf` overrides Raspberry Pi OS's `Storage=volatile`):
at most 1 month (`MaxRetentionSec`, weekly files) and 64 MB, so the logs survive a hang and a power cycle.

Caution when killing by hand: `pkill -f "…assistant.py"` in the same ssh command as other mentions of
`assistant.py` kills the ssh session itself, because the pattern matches its command line. `raspidr.sh` uses
`[a]ssistant` / `[k]nob` when it stops copies started outside systemd.

## Measurements (2026-09-26)

| What | Value |
|---|---|
| Waiting for the wake word: assistant CPU / arecord / whole system | 59% of a core / 8% of a core / 18% of 4 cores |
| Assistant memory (RSS) | 204 MB of 416 (~144 free); 163 MB after a restart. Knob service: ~8 MB |
| Groq STT for a 2–3 s utterance | 0.7–0.8 s |
| Hermes: first token | 1.7–1.8 s (simple question), up to 61 s (accessing memory) |
| Groq TTS per chunk | 0.7–1.5 s (long chunk up to 3 s) |
| From end of utterance to the first sound of the answer | ~3–4 s for a simple question |

## Known issues and next steps

- Live mode: the assistant takes more than 10 s to exit on SIGTERM while a call is open, so systemd kills it.
- Sessions (2027-01-02): checked with `live.py` against xAI and a stand-in for the sound card and the camera, on
  the Mac and on the speaker: the next call remembers the earlier one, an answer talked over, a torn socket, a
  conversation xAI does not know. A spoken conversation through the speaker's own microphone has not been checked
  yet, nor `RASPIDR_SESSION_GREET=off`. Measured: xAI still has a conversation 29.5 min after its last turn and
  no longer has it after 31; a connection in which nothing is said does not prolong it. There is no way yet to
  start a new conversation before the timeout, and the web search leaves no line of its own in the archive.

- Groq TTS free tier: 10 requests/min; when the limit is hit we fall back to xAI (a different voice).
- Only one of the two microphones works (hardware issue), recording is mono; see hardware.md.
- UPS-Lite: the signal pogo pins can lose contact (it happened after disassembly: the gauge disappeared from I2C);
  on 2026-09-26 evening it answers again. If it disappears, reseat the board (hardware.md).
- The wake word model sometimes triggers on «хэй пират», «хэй привет», «хэй, дорогой» ("hey pirate", "hey hi", "hey, dear"); see wakeword_training.md.
- Memory: 164–204 MB with the wake word in the assistant (`RASPIDR_WAKE=python`), 42 MB + 18 MB of the service with
  `RASPIDR_WAKE=rust`. There the Silero VAD (onnxruntime, ~50 MB more) is loaded only when a phrase for STT is first
  needed and stays; an energy-based detector would remove it.
- The wake word service's windows are placed 40 ms off the Python detector's, so on the same sound the two do not
  fire on exactly the same phrases: on 40 recordings of the phrase one was different (28 against 29).
- The Rust knob has no Triki token: Bluetooth is meant to come back as a separate thing that is switched on by
  voice for a couple of minutes, not as a scan that runs all the time.
- The Rust knob's charger animation, low battery indicator and poweroff are written but were not yet seen on the
  hardware (2027-01-01); the battery drain without `pigpiod` is not measured yet either.
