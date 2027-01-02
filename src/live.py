"""
Live conversation: xAI's realtime voice model, full duplex, on the speaker's own microphone and loudspeaker.

One WebSocket to xAI's Voice Agent API (wss://api.x.ai/v1/realtime) carries the microphone up and the model's speech
down for the whole conversation: the model hears the room while it talks, decides itself when the user has finished
or interrupts, and answers in its own voice. The session is opened with a short-lived client secret (src/xai_auth.py):
on the xAI subscription the speaker is signed in to, else on XAI_API_KEY.

Audio is one loop on the codec's clock: for every 20 ms frame read from the microphone (arecord, 16 kHz mono) a 20 ms
frame goes to the loudspeaker (aplay; the answer, or silence), so the delay between what is played and what is heard
stays constant. Two things keep it so when the loop is held up (a busy moment of the process it lives in): the pipe
to aplay is made as small as a pipe gets, so that it cannot hide half a second of sound waiting to be played, and
microphone frames that have piled up are dropped rather than answered with frames for the loudspeaker: the
loudspeaker then starts afresh at its usual delay. Without that every hold-up added its length to the delay, and
beyond a quarter of a second the echo canceller no longer found the echo. The answer is asked of xAI at the card's own 48 kHz (--out-rate): nothing is resampled on the way
out (libsamplerate took 14 % of a core for 16 → 48 kHz), and the echo canceller gets it averaged down to 16 kHz. That is what the echo canceller (src/aec.py, libspeexdsp) needs: it takes the answer out of the
microphone, otherwise the model would hear itself and interrupt its own answer. `--calibrate` measures that delay once
and keeps it in ~/.local/state/raspidr/live.json.

When the user talks over the answer, xAI stops the response itself; here what is still queued is dropped and the model
is told how much of its answer was heard (conversation.item.truncate).

    python src/live.py                 a conversation; ends on Ctrl-C or after --idle s of silence
    python src/live.py --calibrate     measure the loudspeaker → microphone delay (plays 3 s of noise)
    python src/live.py --aec off       no echo cancellation (headphones, or to hear what it does)

The model's tools: `end_conversation`, `set_volume` and `mute_microphone` (the knob service owns the volume and
the wake word switch) and `look`. The voice model
does not see images (xAI drops an image item), so `look` takes a frame from the camera (src/camera.py) and asks a
Grok model that does, over the API key (XAI_API_KEY; RASPIDR_VISION_MODEL), what the voice model wants to know; the
answer comes back to it as text.

The ring and the button belong to the knob service (src/knob.py); this only asks it for the ring's mode.

The assistant (src/assistant.py --live) holds a conversation as a `Call`, in a thread of its own: it is started at
the wake word, while the recorded greeting plays, and its microphone is opened when the greeting is over. What the
microphone hears before xAI's session is ready is kept and sent as soon as it is, so nothing said is lost.
"""
import argparse
import array
import asyncio
import base64
import collections
import fcntl
import json
import os
import pathlib
import signal
import subprocess
import sys
import termios
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime

import numpy as np

import xai_auth
from xai_auth import XaiError, env

RATE = 16000
FRAME = 320  # 20 ms: the echo canceller's frame
UP_FRAMES = 5  # frames per message to xAI: 100 ms, as xAI asks
PLAY_BUFFER_MS = 100  # aplay's buffer: it starts when this is full and stays about that full
STALE_FRAMES = 4  # microphone frames waiting to be read beyond which the loop has fallen behind: they are dropped
F_SETPIPE_SZ = 1031  # fcntl: the size of a pipe (Linux)
CONNECT_WAIT = 10.0  # s xAI has to open the session's socket
SETUP_WAIT = 5.0  # s xAI has to take the session's settings
METER = 5.0  # s between two lines about the levels
STATE = pathlib.Path(os.environ.get("XDG_STATE_HOME") or os.path.expanduser("~/.local/state")) / "raspidr" / "live.json"
WEEKDAYS = ("понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье")

PROMPT = (
    "Ты — Ирис, голосовой ассистент умной колонки, разговор идёт вживую. О себе говори в женском роде. "
    "Отвечай на том языке, на котором к тебе обращаются (обычно это русский, английский или польский), коротко и "
    "по-разговорному: одна-три фразы, без списков и без зачитывания ссылок. Если тебя перебили — замолчи и слушай. Если не расслышала — переспроси. "
    "Когда собеседник прощается или просит закончить разговор, скажи одну короткую прощальную фразу и в том же "
    "ответе вызови end_conversation: после неё микрофон выключится. Громкость колонки ты меняешь сама через "
    "set_volume, когда просят громче, тише или называют уровень; после этого подтверди парой слов. "
    "Если просят совсем замолчать, выключить микрофон или больше не слушать — скажи одну короткую фразу о том, что "
    "включить тебя обратно можно долгим нажатием на ручку колонки, и в том же ответе вызови mute_microphone: после "
    "этого ты не услышишь даже своего имени."
)
PROMPT_CAMERA = (
    " У тебя есть камера, она смотрит на то, что перед колонкой. Когда просят посмотреть, что-то показывают, "
    "спрашивают, что ты видишь, или просят прочитать надпись — скажи пару слов вроде «сейчас посмотрю» и вызови "
    "look с вопросом, на который нужен ответ. Отвечай только по тому, что вернул look, и не выдумывай того, чего "
    "там нет. Без look ты ничего не видишь."
)
OVER = object()  # what unless_over() gives when the conversation ended first
VISION_MODEL = "grok-4.20-non-reasoning"
VISION_WAIT = 40.0  # s the vision model has for its answer
VISION_PROMPT = (
    "Ты — зрение голосового ассистента умной колонки. Тебе дают кадр с её камеры и вопрос. Ответь на вопрос по "
    "тому, что действительно видно на кадре: коротко, одной-тремя фразами, обычным разговорным текстом без "
    "списков и разметки, на языке вопроса. Если того, о чём спрашивают, на кадре нет или не разобрать — так и скажи."
)

END_TOOL = {
    "type": "function", "name": "end_conversation",
    "description": "Ends the conversation: the speaker stops listening once your goodbye has been played. Call it "
                   "when the user says goodbye or asks to stop, in the same turn as a short goodbye.",
    "parameters": {"type": "object", "properties": {}, "required": []},
}
VOLUME_TOOL = {
    "type": "function", "name": "set_volume",
    "description": "Changes the loudness of this speaker and returns what it is afterwards, in percent. Give "
                   "`percent` for an absolute volume, or `change` for a step from where it is (negative — quieter; "
                   "20 is a clearly audible step). With neither it only tells the current volume.",
    "parameters": {"type": "object", "properties": {
        "percent": {"type": "integer", "minimum": 0, "maximum": 100, "description": "the volume to set, 0..100"},
        "change": {"type": "integer", "minimum": -100, "maximum": 100,
                   "description": "percent points to add to the current volume; negative to lower it"}},
        "required": []},
}
MUTE_TOOL = {
    "type": "function", "name": "mute_microphone",
    "description": "Switches the speaker's microphone and wake word off — what a long press of its knob does. The "
                   "speaker then hears nothing at all, not even its name, until someone holds the knob for a "
                   "second; you cannot undo it yourself. Call it when the user asks you to stop listening, to "
                   "switch the microphone off or to be quiet for good — not for an ordinary goodbye — in the same "
                   "turn as one short phrase that says how to switch it back on. It also ends the conversation.",
    "parameters": {"type": "object", "properties": {}, "required": []},
}
LOOK_TOOL = {
    "type": "function", "name": "look",
    "description": "Looks through the speaker's camera: takes a frame of what is in front of the speaker right now "
                   "and returns what a vision model answers about it. It takes a few seconds, so say a few words "
                   "before calling it. Every call is a new frame.",
    "parameters": {"type": "object", "properties": {
        "question": {"type": "string", "description": "what to find out from the frame, in the user's language, "
                                                      "e.g. «Что у человека в руке?» or «Опиши, что видно»"}},
        "required": ["question"]},
}
WARMUP = 1.5  # s of the first answer during which xAI gets silence: the echo canceller has not learned the room yet


def log(msg):
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def dbfs(pcm):
    """Level of an int16 array, dB below full scale."""
    if len(pcm) == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(pcm.astype(np.float64) ** 2)))
    return 20 * np.log10(rms / 32768) if rms > 0 else -120.0


def load_state():
    try:
        state = json.loads(STATE.read_text())
    except (OSError, ValueError):
        return {}
    return state if isinstance(state, dict) else {}


def save_state(**values):
    state = {**load_state(), **values}
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(state, indent=1))


class Duplex:
    """The microphone and the loudspeaker as one loop in a thread. feed() queues speech, clear() drops what is not
    played yet; `on_frame(pcm_bytes)` gets every 20 ms of the microphone with the echo taken out."""

    def __init__(self, on_frame, device="default", aec=True, delay_ms=0, tail_ms=256, mic_gain_db=0.0, duck_db=0.0,
                 record=None, out_rate=RATE, mic_device=None):
        if out_rate % RATE:
            raise ValueError(f"the loudspeaker's rate must be a multiple of {RATE} Hz, not {out_rate}")
        self.on_frame = on_frame
        self.device = device  # the loudspeaker
        self.mic_device = mic_device or device
        self.out_rate = out_rate  # of what feed() takes and aplay plays
        self.up = out_rate // RATE  # loudspeaker samples per microphone sample
        self.chunk = FRAME * self.up * 2  # bytes of the loudspeaker per 20 ms
        self.gain = 10 ** (mic_gain_db / 20)
        self.duck = 10 ** (duck_db / 20)
        self.lock = threading.Lock()
        self.pending = bytearray()  # speech not yet written to aplay
        self.played_at = 0.0  # monotonic time of the last frame of speech written
        self.stop = threading.Event()
        self.failed = None
        self.delay = collections.deque([np.zeros(FRAME, np.int16)] * max(0, round(delay_ms / 20)))
        self.dc = None  # the microphone's offset, tracked slowly: the codec's input sits well off zero
        self.learned = 0.0  # s of speech the echo canceller has heard so far
        self.canceller = None
        if aec:
            from aec import EchoCanceller
            self.canceller = EchoCanceller(frame=FRAME, tail=int(tail_ms * RATE / 1000), rate=RATE)
        self.dropped = 0  # microphone frames dropped because the loop had fallen behind
        self.levels = {"mic": [], "out": [], "mic_play": [], "out_play": []}
        self.record = record  # (raw mic, played, clean) int16 frames, for --calibrate and --dump
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()

    def feed(self, pcm):
        with self.lock:
            self.pending += pcm

    def queued(self):
        """s of speech not yet handed to the loudspeaker."""
        with self.lock:
            return len(self.pending) / 2 / self.out_rate

    def clear(self):
        """Drops what is queued; how many s that was."""
        with self.lock:
            dropped = len(self.pending) / 2 / self.out_rate
            self.pending.clear()
        return dropped

    def playing(self):
        """Speech is going out, or went out so recently that the room still hears it."""
        return self.queued() > 0 or time.monotonic() - self.played_at < PLAY_BUFFER_MS / 1000 + 0.25

    def take_levels(self):
        """dBFS of the microphone before and after the echo canceller, apart while quiet and while talking."""
        levels, self.levels = self.levels, {key: [] for key in self.levels}
        return {key: (dbfs(np.concatenate(frames)) if frames else None) for key, frames in levels.items()}

    def _run(self):
        play = rec = None
        silence = bytes(self.chunk)
        waiting = array.array("i", [0])
        try:
            # the loudspeaker first: starting a process takes a while here, and the microphone would pile up meanwhile
            play = subprocess.Popen(
                ["aplay", "-q", "-D", self.device, "-f", "S16_LE", "-r", str(self.out_rate), "-c", "1",
                 "-t", "raw", "--period-time=20000", f"--buffer-time={PLAY_BUFFER_MS * 1000}"],
                stdin=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
            try:
                fcntl.fcntl(play.stdin, F_SETPIPE_SZ, 4096)  # one page: about two frames, not most of a second
            except OSError:
                pass
            rec = subprocess.Popen(
                ["arecord", "-q", "-D", self.mic_device, "-f", "S16_LE", "-r", str(RATE), "-c", "1",
                 "-t", "raw", "--period-time=20000", "--buffer-time=200000"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, bufsize=0)
            while not self.stop.is_set():
                # fallen behind: what the microphone heard long ago is dropped, with nothing played for it
                fcntl.ioctl(rec.stdout, termios.FIONREAD, waiting)
                stale = waiting[0] // (FRAME * 2) - 1
                if stale >= STALE_FRAMES:
                    rec.stdout.read(stale * FRAME * 2)
                    self.dropped += stale
                data = rec.stdout.read(FRAME * 2)
                while 0 < len(data) < FRAME * 2:
                    more = rec.stdout.read(FRAME * 2 - len(data))
                    if not more:
                        break
                    data += more
                if len(data) < FRAME * 2:
                    raise RuntimeError("microphone: " + rec.stderr.read().decode(errors="replace").strip())
                with self.lock:
                    out = bytes(self.pending[:self.chunk])
                    del self.pending[:self.chunk]
                talking = bool(out)
                if talking:
                    self.played_at = time.monotonic()
                    out += silence[len(out):]
                play.stdin.write(out or silence)
                mic = np.frombuffer(data, dtype=np.int16)
                mean = float(mic.mean())
                self.dc = mean if self.dc is None else self.dc + 0.05 * (mean - self.dc)
                mic = np.clip(mic - self.dc, -32768, 32767).astype(np.int16)
                if not talking:
                    played = np.zeros(FRAME, np.int16)
                elif self.up == 1:
                    played = np.frombuffer(out, dtype=np.int16)
                else:  # down to the microphone's rate the way ALSA's linear converter brings the microphone down
                    played = np.frombuffer(out, dtype=np.int16).reshape(FRAME, self.up).mean(axis=1).astype(np.int16)
                self.delay.append(played)
                ref = self.delay.popleft()
                canceller = self.canceller
                clean = canceller.process(mic, ref) if canceller else mic
                if canceller and self.learned < WARMUP:
                    if ref.any():
                        self.learned += FRAME / RATE
                        clean = np.zeros(FRAME, np.int16)  # not cancelled yet: xAI would hear the answer itself
                if self.record is not None:
                    self.record.append((mic.copy(), played.copy(), clean.copy()))
                heard = time.monotonic() - self.played_at < PLAY_BUFFER_MS / 1000 + 0.25
                self.levels["mic_play" if heard else "mic"].append(mic)
                self.levels["out_play" if heard else "out"].append(clean)
                factor = self.gain * (self.duck if heard else 1.0)
                if factor != 1.0:
                    clean = np.clip(clean.astype(np.float32) * factor, -32768, 32767).astype(np.int16)
                self.on_frame(clean.tobytes())
        except Exception as e:  # noqa: BLE001 - the conversation ends with the reason
            self.failed = e
            self.on_frame(None)
        finally:
            procs = [proc for proc in (rec, play) if proc is not None]  # one of them may not have started
            for proc in procs:
                proc.terminate()
            for proc in procs:
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()
            self._release()

    def _release(self):
        """Frees the echo canceller. Only where the loop can no longer use it: at its end, or when it never ran."""
        canceller, self.canceller = self.canceller, None
        if canceller:
            canceller.close()

    def close(self):
        self.stop.set()
        if self.thread.is_alive():
            self.thread.join(timeout=3)
        if not self.thread.is_alive():  # else a read is stuck: the loop frees the canceller itself when it returns
            self._release()


# ------------------------------------------------------------ calibration

def calibrate(args):
    """Plays noise bursts and finds the delay between what goes to aplay and what comes from arecord."""
    rng = np.random.default_rng(1)
    record = []
    duplex = Duplex(lambda pcm: None, device=args.device, aec=False, record=record, out_rate=args.out_rate,
                    mic_device=args.mic_device)
    duplex.start()
    try:
        time.sleep(1.0)  # the loop has settled, the room is heard as it is
        burst = (rng.standard_normal(int(RATE * 0.25)) * 6000).astype(np.int16)
        gap = np.zeros(int(RATE * 0.35), np.int16)
        log("[LIVE] calibration: 5 bursts of noise, 3 s")
        duplex.feed(np.repeat(np.concatenate([np.concatenate([burst, gap]) for _ in range(5)]), duplex.up).tobytes())
        # a loop that has failed (no microphone, no loudspeaker) plays nothing more: don't wait for it
        while duplex.queued() > 0 and not duplex.failed and duplex.thread.is_alive():
            time.sleep(0.05)
        if not duplex.failed:
            time.sleep(1.0)
    finally:
        duplex.close()
    if duplex.failed:
        log(f"[LIVE] calibration failed: {duplex.failed}")
        return 1
    mic = np.concatenate([m for m, _, _ in record]).astype(np.float64)
    played = np.concatenate([p for _, p, _ in record]).astype(np.float64)
    span = int(RATE * 0.8)  # the delay is looked for within 0.8 s
    n = 1 << int(np.ceil(np.log2(len(mic) + span)))
    corr = np.fft.irfft(np.fft.rfft(mic, n) * np.conj(np.fft.rfft(played, n)), n)[:span]
    peak = int(np.argmax(np.abs(corr)))
    quality = float(np.abs(corr[peak]) / (np.sqrt(np.mean(corr ** 2)) + 1e-9))
    delay_ms = peak * 1000 / RATE
    quiet = dbfs(np.concatenate([m for m, _, _ in record[:40]]))
    loud = dbfs(np.concatenate([m for m, p, _ in record if p.any()] or [np.zeros(1, np.int16)]))
    log(f"[LIVE] the microphone hears the loudspeaker {delay_ms:.0f} ms after it is written (peak {quality:.0f}x over "
        f"the rest); room {quiet:.0f} dBFS, the bursts {loud:.0f} dBFS")
    if quality < 8:
        log("[LIVE] the peak is weak: is the volume up? Nothing is saved")
        return 1
    save_state(delay_ms=round(delay_ms), out_rate=args.out_rate, calibrated_at=time.time())
    log(f"[LIVE] saved to {STATE}")
    return 0


# ------------------------------------------------------------ the conversation

def percent(volume):
    """(level 1.., levels) of the knob as 0..100."""
    level, levels = volume
    return round((level - 1) * 100 / max(1, levels - 1))


def instructions(args, volume=None, battery=None, camera=False):
    """The prompt + what the speaker knows right now: the date and time, its volume and its battery (percent or
    None when the gauge does not answer, charging) from the knob service."""
    now = datetime.now().astimezone()
    text = pathlib.Path(args.prompt).read_text().strip() if args.prompt else PROMPT
    if camera:
        text += PROMPT_CAMERA
    text += f" Сейчас {WEEKDAYS[now.weekday()]}, {now:%d.%m.%Y}, {now:%H:%M} ({now:%Z})."
    if volume:
        text += f" Громкость колонки сейчас {percent(volume)} процентов."
    if battery:
        soc, charging = battery
        text += (" Заряд батареи колонки неизвестен" if soc is None else f" Заряд батареи колонки: {soc} процентов") \
            + (", стоит на зарядке." if charging else ", работает от батареи.") \
            + " О заряде говори, только если спросят."
    return text


def session_update(args, ring=None, camera=False):
    detection = {"type": "server_vad", "silence_duration_ms": args.silence}
    if args.threshold is not None:
        detection["threshold"] = args.threshold
    return {"type": "session.update", "session": {
        "voice": args.voice,
        "instructions": instructions(args, ring.volume if ring else None, ring.battery if ring else None, camera),
        "turn_detection": detection,
        "audio": {"input": {"format": {"type": "audio/pcm", "rate": RATE},
                            "transcription": {"model": "grok-transcribe"}},
                  "output": {"format": {"type": "audio/pcm", "rate": args.out_rate}}},
        "tools": [END_TOOL] + ([VOLUME_TOOL, MUTE_TOOL] if ring else []) + ([LOOK_TOOL] if camera else [])
        + ([{"type": "web_search"}] if args.web_search else []),
    }}


class Conversation:
    def __init__(self, args, ring=None, wait_mic=False):
        self.args = args
        self.ring = ring
        self.wait_mic = wait_mic  # the microphone is opened by open_mic(), not at once
        self.mic_lock = threading.Lock()
        self.mic_opened = False
        self.loop = asyncio.get_running_loop()
        self.frames = asyncio.Queue()
        self.over = asyncio.Event()
        self.why = "ended"
        self.items = {}  # item id → [s received, content index]: the answer being spoken
        self.user_talking = False
        self.speech_count = 0  # how many times the user has started to speak: a goodbye holds for one count only
        self.stopped_at = None
        self.active_at = time.monotonic()  # the last time anyone said anything
        self.mode = None
        self.calls = {}  # call id → the function call of the response under way
        self.tasks = set()  # tool calls being carried out
        self.camera = None
        if args.camera == "on":
            from camera import Camera
            if Camera.available() and env("XAI_API_KEY").strip():
                self.camera = Camera()
            else:
                log("[LIVE] no camera for this conversation: rpicam-vid or XAI_API_KEY is missing")
        self.end_after_answer = False  # the model said goodbye: the conversation ends when that has been played
        self.mute_after_answer = False  # …and then the knob switches the microphone and the wake word off
        delay = args.aec_delay if args.aec_delay is not None else max(0, load_state().get("delay_ms", 0) - 20)
        self.duplex = Duplex(self.on_frame, device=args.device, aec=args.aec == "on", delay_ms=delay,
                             tail_ms=args.aec_tail, mic_gain_db=args.mic_gain, duck_db=args.duck,
                             record=[] if args.dump else None, out_rate=args.out_rate, mic_device=args.mic_device)
        self.aec_delay = delay

    def on_frame(self, pcm):  # the audio thread
        self.loop.call_soon_threadsafe(self.frames.put_nowait, pcm)

    def open_mic(self):
        """Starts the microphone and the loudspeaker (any thread). Before xAI's session is ready what is heard is
        kept and sent as soon as it is."""
        with self.mic_lock:
            if not self.mic_opened:
                self.mic_opened = True
                self.active_at = time.monotonic()
                self.duplex.start()

    def set_mode(self, mode):
        if self.ring and mode != self.mode:
            self.mode = mode
            self.ring.set_mode(mode)

    def end(self, why):
        if not self.over.is_set():
            self.why = why
            self.over.set()

    def in_thread(self, fn, *args):
        """fn(*args) in a daemon thread of its own, as an awaitable. Unlike the loop's executor, a call still waiting
        for the network doesn't hold up the end of the conversation: its answer is simply dropped."""
        future = self.loop.create_future()

        def work():
            try:
                result, error = fn(*args), None
            except BaseException as e:  # noqa: BLE001 - handed to whoever awaits
                result, error = None, e

            def done():
                if not future.done():  # not cancelled meanwhile
                    future.set_exception(error) if error else future.set_result(result)
            try:
                self.loop.call_soon_threadsafe(done)
            except RuntimeError:  # the loop is closed: the conversation is over
                pass
        threading.Thread(target=work, daemon=True).start()
        return future

    async def unless_over(self, awaitable):
        """What `awaitable` gives, or OVER when the conversation was ended first; it is cancelled then."""
        task = asyncio.ensure_future(awaitable)
        over = asyncio.ensure_future(self.over.wait())
        try:
            await asyncio.wait({task, over}, return_when=asyncio.FIRST_COMPLETED)
        except BaseException:
            task.cancel()
            raise
        finally:
            over.cancel()
        if task.done():
            return task.result()
        task.cancel()
        return OVER

    async def run(self):
        import websockets
        args = self.args
        t0 = time.monotonic()
        if not self.wait_mic:
            self.open_mic()
        # every step of the startup gives way to a hang-up: on a slow network they take seconds
        secret = await self.unless_over(self.in_thread(xai_auth.client_secret, args.auth))
        if secret is OVER:
            return log(f"[LIVE] conversation over before the session was opened: {self.why}")
        log(f"[LIVE] client secret by {secret['how']} in {(time.monotonic() - t0) * 1000:.0f} ms")
        t0 = time.monotonic()
        ws = await self.unless_over(websockets.connect(
            secret["url"], subprotocols=[f"xai-client-secret.{secret['token']}"], max_size=1 << 23,
            ping_interval=None, open_timeout=CONNECT_WAIT, close_timeout=1))
        if ws is OVER:
            return log(f"[LIVE] conversation over before the session was opened: {self.why}")
        try:
            if self.ring and self.ring.volume is None:
                await asyncio.sleep(0.3)  # the knob says the volume as soon as it is connected
            if self.camera:
                self.camera.start()  # its first frame takes about three seconds: it is ready before anybody asks
            await ws.send(json.dumps(session_update(args, self.ring, bool(self.camera))))
            if await self.unless_over(self.configured(ws)) is OVER:
                return log(f"[LIVE] conversation over before the session was ready: {self.why}")
            log(f"[LIVE] xAI session ready in {(time.monotonic() - t0) * 1000:.0f} ms: voice {args.voice}, "
                f"{args.out_rate} Hz, {args.silence} ms of silence ends a turn, echo canceller {args.aec}"
                + (f" (delay {self.aec_delay} ms, tail {args.aec_tail} ms)" if args.aec == "on" else "")
                + (f", microphone {args.mic_gain:+g} dB" if args.mic_gain else "")
                + (f", {args.duck:g} dB while talking" if args.duck else ""))
            kept = self.frames.qsize() * FRAME / RATE
            if kept > 0.2:
                log(f"[LIVE] sending {kept:.1f} s the microphone heard meanwhile, then live")
            self.set_mode("listen")
            self.active_at = time.monotonic()
            if args.greet:
                await ws.send(json.dumps({"type": "conversation.item.create", "item": {
                    "type": "message", "role": "user", "content": [{"type": "input_text", "text": args.greet}]}}))
                await ws.send(json.dumps({"type": "response.create"}))
            tasks = [asyncio.create_task(self.send_audio(ws)), asyncio.create_task(self.listen(ws)),
                     asyncio.create_task(self.watch())]
            try:
                await self.over.wait()
            finally:
                tasks += self.tasks  # tool calls under way: their threads go on alone, nothing waits for them
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
        finally:
            await ws.close()
        log(f"[LIVE] conversation over: {self.why}")

    async def configured(self, ws):
        deadline = time.monotonic() + SETUP_WAIT
        while (left := deadline - time.monotonic()) > 0:
            event = json.loads(await asyncio.wait_for(ws.recv(), left))
            if event.get("type") == "error":
                raise RuntimeError("xAI refused the session: "
                                   + json.dumps(event.get("error") or event, ensure_ascii=False)[:300])
            if event.get("type") == "session.updated":
                session = event.get("session") or {}
                log(f"[LIVE] xAI → session.updated: model {session.get('model')}, voice {session.get('voice')}, "
                    f"turn detection {json.dumps(session.get('turn_detection'))}")
                return
        raise RuntimeError(f"xAI did not take the session's settings within {SETUP_WAIT:g} s")

    async def send_audio(self, ws):
        batch = []
        while True:
            pcm = await self.frames.get()
            if pcm is None:
                return self.end(f"audio failed: {self.duplex.failed}")
            batch.append(pcm)
            if len(batch) >= UP_FRAMES:
                await ws.send(json.dumps({"type": "input_audio_buffer.append",
                                          "audio": base64.b64encode(b"".join(batch)).decode("ascii")}))
                batch = []

    async def watch(self):
        """The ring, the levels in the log, and the end on silence."""
        last = time.monotonic()
        while True:
            await asyncio.sleep(0.1)
            playing = self.duplex.playing()
            now = time.monotonic()
            if playing or self.user_talking:
                self.active_at = now
            self.set_mode("speak" if playing else "listen")
            if now - last >= METER:
                last = now
                lv = self.duplex.take_levels()
                fmt = lambda v: "  —" if v is None else f"{v:4.0f}"  # noqa: E731
                dropped, self.duplex.dropped = self.duplex.dropped, 0
                log(f"[LIVE] levels dBFS, quiet: mic {fmt(lv['mic'])} → {fmt(lv['out'])}; while talking: "
                    f"mic {fmt(lv['mic_play'])} → {fmt(lv['out_play'])}"
                    + (f"; fell behind: {dropped * 20} ms of the microphone dropped" if dropped else ""))
            if self.end_after_answer and not playing and not self.user_talking:
                if self.mute_after_answer:
                    # the assistant stops listening at once; the knob is asked for the ring, the sound and the
                    # state that survives a restart, and again when it reconnects if it is away right now
                    confirmed = bool(self.ring) and await self.in_thread(self.ring.set_awake, False)
                    log("[LIVE] the knob switched the microphone off" if confirmed
                        else "[LIVE] the knob did not confirm the microphone switch: it is asked again when it is back")
                    return self.end("the model switched the microphone off (mute_microphone)")
                return self.end("the model ended it (end_conversation)")
            if self.args.idle and now - self.active_at > self.args.idle:
                return self.end(f"{self.args.idle:g} s of silence")

    async def listen(self, ws):
        try:
            async for raw in ws:
                event = json.loads(raw)
                handler = self.HANDLERS.get(event.get("type"))
                if handler:
                    handler(self, event, ws)
                elif self.args.verbose and event.get("type") != "ping":
                    log(f"[LIVE] xAI → {event.get('type')}")
        except Exception as e:  # noqa: BLE001 - websockets' closing errors: the conversation ends with the reason
            return self.end(f"the socket ended: {e!r}")
        self.end("xAI closed the session")

    # ------------------------------------------------------------ events

    def post(self, ws, event):
        asyncio.create_task(ws.send(json.dumps(event)))

    def on_speech_started(self, event, ws):
        self.user_talking = True
        self.speech_count += 1
        over = self.duplex.playing()
        log(f"[LIVE] xAI → speech started{' over the answer' if over else ''}")
        if self.end_after_answer:
            self.end_after_answer = self.mute_after_answer = False
            log("[LIVE] the user goes on: the conversation does not end")
        if over and not self.args.no_barge_in:
            dropped = self.duplex.clear()
            for item, (received, index) in self.items.items():
                heard = max(0.0, received - dropped)
                dropped = max(0.0, dropped - received)
                if heard < received - 0.05:
                    self.post(ws, {"type": "conversation.item.truncate", "item_id": item, "content_index": index,
                                   "audio_end_ms": int(heard * 1000)})
                    log(f"[LIVE] interrupted: {heard:.1f} of {received:.1f} s of the answer heard")
            self.items.clear()

    def on_speech_stopped(self, event, ws):
        self.user_talking = False
        self.stopped_at = time.monotonic()
        log("[LIVE] xAI → speech stopped")

    def on_transcript(self, event, ws):
        if event.get("status") == "in_progress":
            return
        text = str(event.get("transcript") or "").strip()
        if text:
            print(f"\n    you:  {text}\n", flush=True)

    def on_response_created(self, event, ws):
        self.items.clear()
        self.calls = {}

    def on_item_done(self, event, ws):
        item = event.get("item") or {}
        if item.get("type") == "function_call" and item.get("call_id"):
            self.calls[item["call_id"]] = item

    def on_audio(self, event, ws):
        pcm = base64.b64decode(event.get("delta") or event.get("audio") or "")
        item = event.get("item_id")
        if item not in self.items:
            self.items[item] = [0.0, int(event.get("content_index") or 0)]
            if self.stopped_at:
                log(f"[LIVE] xAI → first audio {(time.monotonic() - self.stopped_at) * 1000:.0f} ms after the user "
                    "stopped")
                self.stopped_at = None
        self.items[item][0] += len(pcm) / 2 / self.args.out_rate
        self.duplex.feed(pcm)

    def on_said(self, event, ws):
        text = str(event.get("transcript") or "").strip()
        if text:
            print(f"\n    live: {text}\n", flush=True)

    def on_response_done(self, event, ws):
        response = event.get("response") or {}
        usage = event.get("usage") or response.get("usage") or {}
        status = response.get("status")
        log(f"[LIVE] xAI → response {status}"
            + (f", {usage['output_audio_seconds']:.1f} s of speech" if usage.get("output_audio_seconds") else ""))
        for item in response.get("output") or []:
            if isinstance(item, dict) and item.get("type") == "function_call" and item.get("call_id"):
                self.calls.setdefault(item["call_id"], item)
        calls, self.calls = self.calls, {}
        for call in calls.values():
            if call.get("status", status) == "completed":  # not one of a response the user cut short
                self.tool(call, ws)

    def tool(self, call, ws):
        task = asyncio.create_task(self.run_tool(call, ws, self.speech_count))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    async def run_tool(self, call, ws, speech_count):
        """Carries out a tool call of a response that ended when the user had spoken `speech_count` times."""
        name = call.get("name")
        stale = False
        log(f"[LIVE] xAI → tool {name}({call.get('arguments') or ''})")
        try:
            arguments = json.loads(call.get("arguments") or "{}")
        except ValueError:
            arguments = {}
        if not isinstance(arguments, dict):
            arguments = {}
        if name in ("end_conversation", "mute_microphone"):
            stale = self.speech_count != speech_count  # the user went on before this task got its turn
            output = {"ok": not stale, **({"note": "the user went on speaking"} if stale else {})}
            if stale:
                log("[LIVE] the user goes on: the conversation does not end")
            elif name == "mute_microphone" and self.ring is None:
                output = {"error": "the microphone switch is not available right now"}
            else:
                self.end_after_answer = True  # watch() ends it when the goodbye has been played
                # |=: an end_conversation in the same answer must not take the mute back; only new speech does
                self.mute_after_answer |= name == "mute_microphone"
        elif name == "set_volume":
            output = await self.in_thread(self.set_volume, arguments)
            log(f"[LIVE] set_volume → {json.dumps(output)}")
        elif name == "look":
            output = await self.in_thread(self.look, arguments)
            log(f"[LIVE] look → {json.dumps(output, ensure_ascii=False)[:300]}")
        else:
            output = {"error": f"no such tool: {name}"}
        await ws.send(json.dumps({"type": "conversation.item.create",
                                  "item": {"type": "function_call_output", "call_id": call["call_id"],
                                           "output": json.dumps(output)}}))
        if not self.end_after_answer and not stale:  # after a goodbye nothing more is said; xAI answers new speech itself
            await ws.send(json.dumps({"type": "response.create"}))

    def look(self, arguments):
        """A frame of the camera and what the vision model answers about it."""
        if self.camera is None:
            return {"error": "the camera is not available right now"}
        question = str(arguments.get("question") or "").strip() or "Опиши, что видно на кадре."
        t0 = time.monotonic()
        try:
            photo = self.camera.shot()
        except RuntimeError as e:
            return {"error": f"no photo: {e}"}
        t1 = time.monotonic()
        if self.args.keep_photo:
            pathlib.Path(self.args.keep_photo).write_bytes(photo)
        body = {"model": env("RASPIDR_VISION_MODEL", VISION_MODEL), "temperature": 0.2, "max_tokens": 300,
                "messages": [{"role": "system", "content": VISION_PROMPT},
                             {"role": "user", "content": [
                                 {"type": "image_url", "image_url": {
                                     "url": "data:image/jpeg;base64," + base64.b64encode(photo).decode("ascii"),
                                     "detail": "high"}},
                                 {"type": "text", "text": question}]}]}
        req = urllib.request.Request(f"{xai_auth.API}/chat/completions", data=json.dumps(body).encode(), headers={
            "Authorization": f"Bearer {env('XAI_API_KEY').strip()}", "Content-Type": "application/json",
            "User-Agent": "raspidr"})
        try:
            with urllib.request.urlopen(req, timeout=VISION_WAIT) as resp:
                answer = json.loads(resp.read())["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as e:
            return {"error": f"the vision model refused: HTTP {e.code} {e.read().decode(errors='replace')[:200]}"}
        except (urllib.error.URLError, OSError, ValueError, KeyError, IndexError) as e:
            return {"error": f"the vision model did not answer: {e!r}"}
        log(f"[LIVE] look: a {len(photo) // 1024} KB frame in {t1 - t0:.1f} s, the answer in "
            f"{time.monotonic() - t1:.1f} s: {question!r}")
        return {"seen": str(answer).strip()}

    def set_volume(self, arguments):
        """The knob service owns the volume (src/knob.py); this asks it over its socket."""
        ring = self.ring
        if ring is None or ring.volume is None:
            return {"error": "the volume control is not available right now"}
        levels = ring.volume[1]
        before = percent(ring.volume)
        wanted, change = arguments.get("percent"), arguments.get("change")
        if isinstance(wanted, (int, float)):
            arg = str(round(max(0, min(100, wanted)) * (levels - 1) / 100) + 1)
        elif isinstance(change, (int, float)) and change:
            steps = round(change * (levels - 1) / 100) or (1 if change > 0 else -1)
            arg = f"{steps:+d}"
        else:
            return {"volume_percent": before}
        now = ring.set_volume(arg)
        if now is None:
            return {"error": "the volume control did not answer"}
        return {"volume_percent": percent(now), "was_percent": before,
                **({"note": "it is already at the limit"} if percent(now) == before else {})}

    def on_error(self, event, ws):
        log(f"[LIVE] xAI → error: {json.dumps(event.get('error') or event, ensure_ascii=False)[:400]}")

    HANDLERS = {
        "input_audio_buffer.speech_started": on_speech_started,
        "input_audio_buffer.speech_stopped": on_speech_stopped,
        "conversation.item.input_audio_transcription.completed": on_transcript,
        "response.created": on_response_created,
        "response.output_audio.delta": on_audio,
        "response.audio.delta": on_audio,
        "response.output_audio_transcript.done": on_said,
        "response.audio_transcript.done": on_said,
        "response.output_item.done": on_item_done,
        "response.done": on_response_done,
        "error": on_error,
    }

    def close(self):
        self.duplex.close()
        if self.camera:
            self.camera.close()
        if self.args.dump and self.duplex.record:
            import wave
            path = pathlib.Path(self.args.dump)
            for i, name in enumerate(("mic", "played", "clean")):
                with wave.open(str(path.with_name(f"{path.stem}-{name}.wav")), "wb") as w:
                    w.setnchannels(1)
                    w.setsampwidth(2)
                    w.setframerate(RATE)
                    w.writeframes(np.concatenate([frame[i] for frame in self.duplex.record]).tobytes())
            log(f"[LIVE] dumped to {path.with_name(path.stem)}-mic/-played/-clean.wav")
        self.set_mode("off")


class Call:
    """A conversation in a thread of its own, for the assistant. `ring` is the assistant's KnobLink."""

    def __init__(self, ring=None, wait_mic=False, **settings):
        self.args = parser().parse_args([])
        for key, value in settings.items():
            setattr(self.args, key, value)
        self.ring, self.wait_mic = ring, wait_mic
        self.conversation = self.loop = self.error = None
        self.ready = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def _run(self):
        try:
            asyncio.run(self._main())
        except XaiError as e:
            self.error = e
            log(f"[LIVE] xAI ({e.reason}): {e}")
        except Exception as e:  # noqa: BLE001 - the assistant goes on without the conversation
            self.error = e
            log(f"[LIVE] the conversation failed: {e!r}")
        finally:
            self.ready.set()

    async def _main(self):
        self.loop = asyncio.get_running_loop()
        self.conversation = Conversation(self.args, self.ring, wait_mic=self.wait_mic)
        self.ready.set()
        try:
            await self.conversation.run()
        finally:
            self.conversation.close()

    def open_mic(self):
        self.ready.wait(3)
        if self.conversation:
            self.conversation.open_mic()

    def stop(self, why="stopped"):
        self.ready.wait(3)
        if self.loop and self.conversation and self.thread.is_alive():
            try:
                self.loop.call_soon_threadsafe(self.conversation.end, why)
            except RuntimeError:  # the loop is already closed
                pass

    def alive(self):
        return self.thread.is_alive()


async def converse(args):
    ring = None
    if args.ring == "knob":
        from controls import KnobLink
        ring = KnobLink()
        ring.log = lambda msg: None
    conversation = Conversation(args, ring)
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, conversation.end, "stopped")
    try:
        await conversation.run()
    finally:
        conversation.close()


def parser():
    parser = argparse.ArgumentParser(description="A live, full duplex conversation with xAI's voice model.")
    parser.add_argument("--calibrate", action="store_true", help="measure the loudspeaker → microphone delay")
    parser.add_argument("--device", default="default", help="ALSA device for both directions")
    parser.add_argument("--mic-device", help="ALSA device of the microphone, when it isn't --device")
    parser.add_argument("--out-rate", type=int, choices=(16000, 32000, 48000), default=48000,
                        help="Hz of the answer, asked of xAI and played as it is: 48000 is the card's own rate")
    parser.add_argument("--voice", default=env("RASPIDR_LIVE_VOICE", "luna"),
                        help="an xAI voice: luna, eve, iris, aurora, ara, sal, leo, rex…")
    parser.add_argument("--auth", choices=list(xai_auth.AUTHS), help="in place of RASPIDR_XAI_AUTH")
    parser.add_argument("--prompt", help="a file with the voice model's instructions")
    parser.add_argument("--greet", default="[Разговор начался. Поздоровайся одной короткой фразой.]",
                        help="what the model is told at the start so that it speaks first (empty — it waits)")
    parser.add_argument("--silence", type=int, default=600, help="ms of silence that end the user's turn")
    parser.add_argument("--threshold", type=float, help="xAI's speech detection threshold, 0..1 (higher — deafer)")
    parser.add_argument("--idle", type=float, default=60, help="s of silence that end the conversation (0 — never)")
    parser.add_argument("--aec", choices=("on", "off"), default="on", help="echo cancellation")
    parser.add_argument("--aec-delay", type=int, help="ms the played signal is delayed for the echo canceller "
                        "(default: what --calibrate measured, less 20)")
    parser.add_argument("--aec-tail", type=int, default=256, help="ms of echo the canceller models")
    parser.add_argument("--mic-gain", type=float, default=0.0, help="dB added to the microphone for xAI")
    parser.add_argument("--duck", type=float, default=0.0, help="dB added to the microphone while the answer plays "
                        "(negative: echo the canceller left gets quieter, and so does the user)")
    parser.add_argument("--no-barge-in", action="store_true", help="talking over the answer does not cut it")
    parser.add_argument("--web-search", action=argparse.BooleanOptionalAction,
                        default=env("RASPIDR_LIVE_WEB_SEARCH", "on").strip().lower() not in ("0", "off", "no", "false"),
                        help="web search for the model (default: RASPIDR_LIVE_WEB_SEARCH, on)")
    parser.add_argument("--ring", choices=("knob", "off"), default="knob", help="show the state on the ring")
    parser.add_argument("--camera", choices=("on", "off"), default="on", help="the `look` tool: the camera runs "
                        "for the length of the conversation")
    parser.add_argument("--keep-photo", help="write every frame `look` takes to this file")
    parser.add_argument("--dump", help="write <name>-mic/-played/-clean.wav of the whole conversation")
    parser.add_argument("--verbose", action="store_true", help="log every event of xAI")
    return parser


def main():
    args = parser().parse_args()
    if args.calibrate:
        return calibrate(args)
    try:
        asyncio.run(converse(args))
    except XaiError as e:
        log(f"[LIVE] xAI ({e.reason}): {e}")
        return 1
    except (RuntimeError, OSError, asyncio.TimeoutError) as e:
        log(f"[LIVE] cannot start: {e!r}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
