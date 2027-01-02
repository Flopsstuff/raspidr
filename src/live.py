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
the wake word switch), and three for its partner, the text agent (src/agent.py: Grok Build, at work on the speaker
for the length of the call): `call_agent` hands it a task, `steer_agent` corrects the task under way, `control_agent`
asks what it is doing or stops it. The agent's session goes with the conversation: a call that goes on with an
earlier conversation opens the agent into the session it had then. An answer that comes within a few seconds goes
back as the tool call's own; a later one is told to the voice model as a message, once nobody is speaking, and it
says it aloud. While the agent works the call is not ended for silence.

The ring and the button belong to the knob service (src/knob.py); this only asks it for the ring's mode.

A conversation is one call of a session (src/sessions.py): within the session's timeout the next call is opened
into the same xAI conversation (`&conversation_id=` and `resumption` in the settings), so the model remembers what was
said before, and the turns, the tool calls and the agent's answers go to the session's folder of the archive. xAI
keeps nothing of an answer the user talked over and sends no final text for it, so the text of every answer is put
together here from its pieces. When the socket drops in the middle of a call it is opened again into the same
conversation: the audio loop goes on meanwhile.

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
import urllib.parse
from datetime import datetime

import numpy as np

import xai_auth
from agent import Agent, one_line
from xai_auth import XaiError, env

RATE = 16000
FRAME = 320  # 20 ms: the echo canceller's frame
UP_FRAMES = 5  # frames per message to xAI: 100 ms, as xAI asks
PLAY_BUFFER_MS = 100  # aplay's buffer: it starts when this is full and stays about that full
STALE_FRAMES = 4  # microphone frames waiting to be read beyond which the loop has fallen behind: they are dropped
F_SETPIPE_SZ = 1031  # fcntl: the size of a pipe (Linux)
CONNECT_WAIT = 10.0  # s xAI has to open the session's socket
SETUP_WAIT = 5.0  # s xAI has to take the session's settings
RECONNECT_TRIES = 3  # attempts to open the session again when the socket dropped in the middle of a call
STABLE_S = 10.0  # s a socket has to last for the next drop to get a new set of attempts
KEPT_FRAMES = 150  # microphone frames (3 s) kept for xAI while there is no connection: older ones are stale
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
PROMPT_AGENT = (
    " Ты умеешь не только говорить, но и делать. У тебя есть рабочая половина — та же Ирис, только без голоса: "
    "она работает на самой колонке и может очень многое. Она помнит и находит, о чём вы говорили раньше, ведёт "
    "файлы и заметки, видит, что происходит с колонкой, пользуется всем, что к ней подключено, и берётся за "
    "любое дело, большое или малое, которое не сделать одним ответом. Её возможности растут, поэтому не решай за неё, что она "
    "чего-то не умеет: всё, чего ты не можешь сама прямо в разговоре, отдавай ей — она сделает или скажет, что "
    "не получается. Искать и читать в интернете ты умеешь сама, для этого она не нужна. И не отдавай ей то, "
    "что уже знаешь сама — из этих инструкций или из разговора: время, громкость, заряд на начало разговора "
    "называй сразу. Для собеседника вы одно "
    "целое, поэтому говори о её работе от первого лица: «сейчас посмотрю», «минутку, ищу», «ещё считаю», «нашла». Не говори о ней в третьем лице "
    "и не говори, что ждёшь чьего-то ответа: не «он ищет», не «она копается», не «жду ответа», а «ищу», «ещё "
    "вспоминаю». Никогда не говори "
    "«передам агенту», «поручу», «агент ответил», «жду агента» и вообще не упоминай агента, напарника или "
    "помощника: собеседнику незачем знать, как ты устроена внутри. Когда просят о таком деле или о деле, на "
    "которое нужно время, — скажи пару слов вроде «сейчас посмотрю» и вызови call_agent с задачей. Рабочая "
    "половина не слышит разговора: опиши задачу полностью, со всем, что нужно знать. Быстрый результат придёт "
    "сразу как ответ вызова. Если работа ещё идёт — разговаривай дальше, а если спросят, скажи, что ещё "
    "занимаешься этим. Результат придёт позже отдельным сообщением в квадратных скобках: это не слова "
    "собеседника, а итог твоей же работы — расскажи его коротко, своими словами, как то, что выяснила сама. Если "
    "собеседник уточняет или меняет задачу, пока работа идёт, — вызови steer_agent с поправкой. Если спрашивают, "
    "как продвигается дело, или просят его бросить — вызови control_agent. Говори только то, что действительно "
    "получилось, и ничего не выдумывай. Если собеседник сам говорит «агент» или «сабагент», он про эту твою "
    "половину: делай, что просит, но отвечай всё так же от первого лица."
)
OVER = object()  # what unless_over() gives when the conversation ended first
AGENT_WAIT = 8.0  # s a tool call waits for the agent's answer before it says "working" and the answer comes later
ANSWER_WAIT = 5.0  # s xAI has to begin an answer it was asked for: it drops a request without a word when another
# answer is being made, so a request stands for this long at most
AGENT_QUIET = 0.7  # s nobody has spoken for before a late answer of the agent's is told to the voice model
AGENT_NEWS = ("[Это не слова собеседника, а результат твоей собственной работы. Ты занималась задачей: «{task}». "
              "Вот что получилось: «{answer}».{cut} Расскажи это собеседнику коротко, своими словами и от первого "
              "лица — как то, что выяснила сама.]")
AGENT_CUT = " Работа не доведена до конца ({why}): скажи, что это только то, что успела."
AGENT_FAILED = ("[Это не слова собеседника, а итог твоей собственной работы. Ты занималась задачей: «{task}». "
                "Сделать её не получилось: {error}. Скажи об этом собеседнику коротко и от первого лица.]")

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
CALL_AGENT_TOOL = {
    "type": "function", "name": "call_agent",
    "description": "Does whatever you cannot do by talking: remembering and looking up earlier conversations, "
                   "keeping files and notes, looking at the speaker's own state, using what is connected to it, "
                   "any task that takes time. Your working half carries it out on this speaker, and its "
                   "abilities grow: when you cannot do something yourself, give it the task instead of refusing. "
                   "Searching the web is your own tool, so don't pass that on. It does not hear the "
                   "conversation, so put everything it needs into the task. To the user it is you who does the "
                   "work: say a few words like «сейчас посмотрю» before the call and never mention an agent. A "
                   "quick result comes back as this call's result; when the result says `working`, go on "
                   "talking: the result will come later as a message in square brackets. A task given while "
                   "another is under way waits for it.",
    "parameters": {"type": "object", "properties": {
        "task": {"type": "string", "description": "the whole task, in full sentences, in the user's language"}},
        "required": ["task"]},
}
STEER_AGENT_TOOL = {
    "type": "function", "name": "steer_agent",
    "description": "Corrects the work under way: what is being done is interrupted and the same task goes on "
                   "with the correction taken into account. Call it when the user refines or changes what they "
                   "asked for while you are still at it. The result comes as with call_agent.",
    "parameters": {"type": "object", "properties": {
        "message": {"type": "string", "description": "the correction, in full sentences"}},
        "required": ["message"]},
}
CONTROL_AGENT_TOOL = {
    "type": "function", "name": "control_agent",
    "description": "Asks how the work is going or drops it. `status` tells what is being done right now (the "
                   "task, for how long, the latest step) and how the last task ended; `stop` interrupts the task "
                   "under way and drops the ones that wait.",
    "parameters": {"type": "object", "properties": {
        "action": {"type": "string", "enum": ["status", "stop"]}},
        "required": ["action"]},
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


def instructions(args, volume=None, battery=None, agent=False):
    """The prompt + what the speaker knows right now: the date and time, its volume and its battery (percent or
    None when the gauge does not answer, charging) from the knob service."""
    now = datetime.now().astimezone()
    text = pathlib.Path(args.prompt).read_text().strip() if args.prompt else PROMPT
    if agent:
        text += PROMPT_AGENT
    text += f" Сейчас {WEEKDAYS[now.weekday()]}, {now:%d.%m.%Y}, {now:%H:%M} ({now:%Z})."
    if volume:
        text += f" Громкость колонки сейчас {percent(volume)} процентов."
    if battery:
        soc, charging = battery
        text += (" Заряд батареи колонки неизвестен" if soc is None else f" Заряд батареи колонки: {soc} процентов") \
            + (", стоит на зарядке." if charging else ", работает от батареи.") \
            + " О заряде говори, только если спросят."
    return text


def session_update(args, ring=None, agent=False, resumption=False):
    detection = {"type": "server_vad", "silence_duration_ms": args.silence}
    if args.threshold is not None:
        detection["threshold"] = args.threshold
    return {"type": "session.update", "session": {
        "voice": args.voice,
        "instructions": instructions(args, ring.volume if ring else None, ring.battery if ring else None, agent),
        "turn_detection": detection,
        **({"resumption": {"enabled": True}} if resumption else {}),  # xAI keeps the conversation for the next call
        "audio": {"input": {"format": {"type": "audio/pcm", "rate": RATE},
                            "transcription": {"model": "grok-transcribe"}},
                  "output": {"format": {"type": "audio/pcm", "rate": args.out_rate}}},
        "tools": [END_TOOL] + ([VOLUME_TOOL, MUTE_TOOL] if ring else [])
        + ([CALL_AGENT_TOOL, STEER_AGENT_TOOL, CONTROL_AGENT_TOOL] if agent else [])
        + ([{"type": "web_search"}] if args.web_search else []),
    }}


class Conversation:
    def __init__(self, args, ring=None, wait_mic=False, sessions=None, how="cli"):
        """`sessions`: the process's Sessions (src/sessions.py), None for a conversation nothing is kept of;
        `how`: what started the call, a code of sessions.HOW."""
        self.args = args
        self.record = sessions.call(how) if sessions else None  # this call in its session
        self.conversation_id = None  # xAI's id of the conversation: what a dropped socket is opened into again
        self.replayed = 0  # items of history xAI replayed at the last connection
        self.ws = None
        self.lost = asyncio.Event()  # the socket ended and the conversation did not
        self.linked = asyncio.Event()  # a socket is open and xAI has taken the settings: what must reach it waits
        self.linked_at = 0.0  # when the socket in use was opened
        self.attempts = 0  # to open the session again, since a socket last held for STABLE_S
        self.lost_why = ""
        # An answer goes on record when it has been played or was talked over, not when its text has come: xAI
        # sends an answer many times faster than it sounds, so a cut answer has usually come in full already.
        self.texts = {}  # item id → the text of the answer so far: all there is of one xAI cancels half way
        self.final = {}  # item id → the whole text of an answer that is still being played
        self.on_record = set()  # item ids of the answers put on record as said in full
        self.cut = set()  # item ids of the answers put on record as talked over
        self.heard = set()  # (item id, text) of the user's turns already put on record
        self.was_playing = False
        self.ring = ring
        self.wait_mic = wait_mic  # the microphone is opened by open_mic(), not at once
        self.mic_lock = threading.Lock()
        self.mic_opened = False
        self.loop = asyncio.get_running_loop()
        self.frames = asyncio.Queue()
        self.over = asyncio.Event()
        self.why = "ended"
        self.why_code = "error"  # a code of sessions.WHY
        self.items = {}  # item id → [s received, content index]: the answer being spoken
        self.user_talking = False
        self.speech_count = 0  # how many times the user has started to speak: a goodbye holds for one count only
        self.stopped_at = None
        self.active_at = time.monotonic()  # the last time anyone said anything
        self.mode = None
        self.calls = {}  # call id → the function call of the response under way
        self.tasks = set()  # tool calls being carried out
        self.responding = False  # xAI is making an answer: another cannot be asked for meanwhile
        self.asked_at = None  # when an answer was asked of xAI that it has not begun yet
        self.agent = None  # the text agent (src/agent.py), for this call
        self.news = []  # the agent's tasks that ended after their tool call had answered "working": to be told
        self.telling = False  # tell_news() is at it
        self.unsaid = False  # xAI has taken such an answer and has not been asked to say it yet
        if args.agent == "on" and sessions is None:
            # Grok keeps every session of its own on disk, with the tasks and the answers
            log("[LIVE] no agent for this conversation: nothing is to be kept of it (--sessions off)")
        elif args.agent == "on":
            agent = Agent.from_env(on_done=self.agent_done)
            if agent.available():
                self.agent = agent
            else:
                log("[LIVE] no agent for this conversation: Grok is not installed")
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

    def end(self, why, code="error"):
        if not self.over.is_set():
            self.why, self.why_code = why, code
            self.over.set()

    def drop(self, why):
        """The socket ended. run() opens another into the same conversation when xAI keeps one."""
        if not self.over.is_set():
            self.lost_why = why
            self.linked.clear()
            self.lost.set()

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

    async def connect(self):
        """Opens xAI's session — into the session's earlier conversation, or into this one after a drop — and waits
        until it has taken the settings. The socket, or OVER when the conversation was ended meanwhile."""
        import websockets
        args = self.args
        first = self.ws is None
        t0 = time.monotonic()
        # every step of the startup gives way to a hang-up: on a slow network they take seconds
        secret = await self.unless_over(self.in_thread(xai_auth.client_secret, args.auth))
        if secret is OVER:
            return OVER
        log(f"[LIVE] client secret by {secret['how']} in {(time.monotonic() - t0) * 1000:.0f} ms")
        t0 = time.monotonic()
        resume = self.conversation_id or (self.record.resume_id if self.record else None)
        url = secret["url"] + (f"&conversation_id={urllib.parse.quote(str(resume), safe='')}" if resume else "")
        ws = await self.unless_over(websockets.connect(
            url, subprotocols=[f"xai-client-secret.{secret['token']}"], max_size=1 << 23,
            ping_interval=None, open_timeout=CONNECT_WAIT, close_timeout=1))
        if ws is OVER:
            return OVER
        try:
            if first and self.ring and self.ring.volume is None:
                await asyncio.sleep(0.3)  # the knob says the volume as soon as it is connected
            if first and self.agent:
                self.in_thread(self.warm_agent)  # Grok starts while xAI takes the settings
            await ws.send(json.dumps(session_update(args, self.ring, bool(self.agent), bool(self.record))))
            got = await self.unless_over(self.configured(ws))
        except BaseException:
            await ws.close()
            raise
        if got is OVER:
            await ws.close()
            return OVER
        conversation, self.replayed = got
        words = ""
        if self.record:
            self.conversation_id = conversation
            if first:
                resumed = self.record.connected(conversation, self.replayed, model=secret["model"], voice=args.voice)
                words = (f"; the session goes on, {self.replayed} items of its history replayed" if resumed else
                         "; a new session" + (": xAI has forgotten the earlier one" if self.record.forgotten else ""))
        if first and self.agent:  # now it is known whether the conversation goes on: so does the agent's session
            task = asyncio.create_task(self.open_agent(self.record.agent_id if self.record else None))
            self.tasks.add(task)
            task.add_done_callback(self.tasks.discard)
        self.ws = ws
        self.responding, self.asked_at = False, None
        self.linked_at = time.monotonic()
        self.linked.set()
        log(f"[LIVE] xAI session ready in {(time.monotonic() - t0) * 1000:.0f} ms: voice {args.voice}, "
            f"{args.out_rate} Hz, {args.silence} ms of silence ends a turn, echo canceller {args.aec}"
            + (f" (delay {self.aec_delay} ms, tail {args.aec_tail} ms)" if args.aec == "on" else "")
            + (f", microphone {args.mic_gain:+g} dB" if args.mic_gain else "")
            + (f", {args.duck:g} dB while talking" if args.duck else "") + words)
        return ws

    async def reconnect(self):
        """The socket dropped in the middle of the call: another one into the same conversation, which xAI keeps.
        None when there is none to be had: the conversation is ended then."""
        import websockets
        why = self.lost_why
        if not self.conversation_id:  # nothing is kept of this conversation: a new session would know none of it
            return self.end(why, "dropped")
        log(f"[LIVE] {why}: opening the session again")
        self.settle()  # the answer that was coming ends where the socket did; what came of it is still played
        self.user_talking, self.stopped_at, self.calls = False, None, {}
        if time.monotonic() - self.linked_at >= STABLE_S:
            self.attempts = 0
        # A socket that opens and drops at once counts against the same attempts: otherwise a connection that
        # keeps doing so would hold the call open for ever, each round putting the silence limit off again.
        while self.attempts < RECONNECT_TRIES:
            self.attempts += 1
            self.active_at = time.monotonic()  # the silence limit does not run while there is no connection
            if self.attempts > 1 and await self.unless_over(asyncio.sleep(self.attempts - 1)) is OVER:
                return None
            try:
                ws = await self.connect()
            except (XaiError, OSError, RuntimeError, asyncio.TimeoutError, websockets.WebSocketException) as e:
                log(f"[LIVE] no session yet: {e!r}")
                continue
            if ws is OVER:
                return None
            stale = []
            while self.frames.qsize() > KEPT_FRAMES:
                stale.append(self.frames.get_nowait())
            if None in stale:
                self.frames.put_nowait(None)  # the audio loop failed meanwhile: send_audio() ends the conversation
            log(f"[LIVE] the session is open again, {self.replayed} items of its history replayed"
                + (f"; {len(stale) * FRAME / RATE:.1f} s of stale microphone dropped" if stale else ""))
            if self.record and not self.record.reconnected(why, self.replayed):
                log("[LIVE] xAI came back without the conversation's history: a new session from here")
            self.active_at = time.monotonic()
            return ws
        return self.end(f"{why}; {RECONNECT_TRIES} attempts gave no session that lasts", "dropped")

    async def run(self):
        args = self.args
        if not self.wait_mic:
            self.open_mic()
        ws = await self.connect()
        if ws is OVER:
            return log(f"[LIVE] conversation over before the session was ready: {self.why}")
        try:
            kept = self.frames.qsize() * FRAME / RATE
            if kept > 0.2:
                log(f"[LIVE] sending {kept:.1f} s the microphone heard meanwhile, then live")
            self.set_mode("listen")
            self.active_at = time.monotonic()
            if args.greet:
                await ws.send(json.dumps({"type": "conversation.item.create", "item": {
                    "type": "message", "role": "user", "content": [{"type": "input_text", "text": args.greet}]}}))
                await ws.send(json.dumps({"type": "response.create"}))
            watch = asyncio.create_task(self.watch())
            try:
                while ws:
                    self.lost.clear()
                    link = [asyncio.create_task(self.send_audio(ws)), asyncio.create_task(self.listen(ws))]
                    ends = [asyncio.ensure_future(self.over.wait()), asyncio.ensure_future(self.lost.wait())]
                    try:
                        await asyncio.wait(ends, return_when=asyncio.FIRST_COMPLETED)
                    finally:
                        for task in ends + link:
                            task.cancel()
                        await asyncio.gather(*ends, *link, return_exceptions=True)
                    if self.over.is_set():
                        break
                    await ws.close()
                    ws = await self.reconnect()
            finally:
                tasks = [watch, *self.tasks]  # tool calls under way: their threads go on alone, nothing waits for them
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
        finally:
            if self.ws:
                await self.ws.close()
        log(f"[LIVE] conversation over: {self.why}")

    async def configured(self, ws):
        """Waits until xAI has taken the session's settings: (the conversation's id, how many items of its history
        xAI replayed). The history comes before the settings are confirmed, and only then."""
        conversation, replayed = None, 0
        deadline = time.monotonic() + SETUP_WAIT
        while (left := deadline - time.monotonic()) > 0:
            event = json.loads(await asyncio.wait_for(ws.recv(), left))
            kind = event.get("type")
            if kind == "error":
                raise RuntimeError("xAI refused the session: "
                                   + json.dumps(event.get("error") or event, ensure_ascii=False)[:300])
            if kind == "conversation.created":
                conversation = (event.get("conversation") or {}).get("id")
            elif kind in ("conversation.item.added", "conversation.item.created"):
                replayed += 1
            elif kind == "session.updated":
                session = event.get("session") or {}
                log(f"[LIVE] xAI → session.updated: model {session.get('model')}, voice {session.get('voice')}, "
                    f"turn detection {json.dumps(session.get('turn_detection'))}")
                return conversation, replayed
        raise RuntimeError(f"xAI did not take the session's settings within {SETUP_WAIT:g} s")

    async def send_audio(self, ws):
        batch = []
        while True:
            pcm = await self.frames.get()
            if pcm is None:
                return self.end(f"audio failed: {self.duplex.failed}")
            batch.append(pcm)
            if len(batch) >= UP_FRAMES:
                try:
                    await ws.send(json.dumps({"type": "input_audio_buffer.append",
                                              "audio": base64.b64encode(b"".join(batch)).decode("ascii")}))
                except Exception as e:  # noqa: BLE001 - websockets' closing errors
                    return self.drop(f"the socket ended: {e!r}")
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
            if not playing:
                self.said()
            if self.was_playing and not playing and self.record:
                self.record.touch()  # the pause that ends the session counts from the end of what was said
            self.was_playing = playing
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
                    return self.end("the model switched the microphone off (mute_microphone)", "muted")
                return self.end("the model ended it (end_conversation)", "goodbye")
            if ((self.news or self.unsaid) and not self.telling and not playing and not self.user_talking
                    and not self.responding and not self.answer_pending() and not self.end_after_answer
                    and self.linked.is_set()
                    and now - self.active_at >= AGENT_QUIET):
                self.telling = True
                self.active_at = now
                task = asyncio.create_task(self.tell_news())
                self.tasks.add(task)
                task.add_done_callback(self.tasks.discard)
            if self.agent and self.agent.busy():
                self.active_at = max(self.active_at, now - max(0.0, self.args.idle - 5))  # it is being waited for
            if self.args.idle and now - self.active_at > self.args.idle:
                return self.end(f"{self.args.idle:g} s of silence", "silence")

    async def listen(self, ws):
        try:
            async for raw in ws:
                event = json.loads(raw)
                handler = self.HANDLERS.get(event.get("type"))
                if handler:
                    handler(self, event, ws)
                elif self.args.verbose and event.get("type") != "ping":
                    log(f"[LIVE] xAI → {event.get('type')}")
        except Exception as e:  # noqa: BLE001 - websockets' closing errors
            return self.drop(f"the socket ended: {e!r}")
        self.drop("xAI closed the session")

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
                    self.cut_short(item, heard, received)
            self.items.clear()

    def said(self):
        """Puts on record the answers whose whole text has come: they were played to the end, or what goes on
        record next comes after them."""
        for item in list(self.final):
            self.on_record.add(item)
            if self.record:
                self.record.assistant(self.final.pop(item))
        self.final.clear()

    def cut_short(self, item, heard=None, received=None):
        """Puts on record that the answer `item` was talked over when `heard` of its `received` s had been played:
        with its text — all that has come of it; only a note when it is on record already."""
        text = self.final.pop(item, None) or " ".join(self.texts.get(item, "").split())
        self.texts.pop(item, None)
        if item in self.cut:
            return
        self.cut.add(item)
        if item in self.on_record:
            if self.record and heard is not None:
                self.record.cut(heard, received)
        elif text:
            log("[LIVE] the answer goes on record as cut short"
                + (f": {heard:.1f} of {received:.1f} s heard" if heard is not None and received else ""))
            if self.record:
                self.record.assistant(text, interrupted=True, heard_s=heard, of_s=received)

    def settle(self, left=0.0):
        """Puts on record the answers under way when the call or the socket ended with `left` s not played."""
        received = sum(got for got, _ in self.items.values())
        heard = max(0.0, received - left)
        if left > 0.3 and received:
            for item in list(self.items):
                self.cut_short(item, heard, received)
        for item in list(self.texts):  # xAI was still sending it
            self.cut_short(item, heard if received else None, received or None)
        self.said()  # the rest was played to the end
        self.items.clear()

    def on_speech_stopped(self, event, ws):
        self.user_talking = False
        self.stopped_at = time.monotonic()
        log("[LIVE] xAI → speech stopped")

    def on_transcript(self, event, ws):
        if event.get("status") == "in_progress":
            return
        text = str(event.get("transcript") or "").strip()
        turn = (event.get("item_id"), text)
        if text and turn not in self.heard:
            self.heard.add(turn)
            print(f"\n    you:  {text}\n", flush=True)
            self.said()
            if self.record:
                self.record.user(text)

    def on_response_created(self, event, ws):
        self.responding, self.asked_at = True, None
        self.items.clear()
        self.calls = {}
        self.cut.clear()

    def on_text(self, event, ws):
        item = event.get("item_id")
        if item not in self.cut:
            self.texts[item] = self.texts.get(item, "") + str(event.get("delta") or "")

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
        item = event.get("item_id")
        text = str(event.get("transcript") or "").strip() or self.texts.get(item, "").strip()
        self.texts.pop(item, None)
        if text:
            print(f"\n    live: {text}\n", flush=True)
            if item not in self.cut:
                self.final[item] = text  # on record when it has been played: said()

    def on_response_done(self, event, ws):
        self.responding, self.asked_at = False, None
        response = event.get("response") or {}
        usage = event.get("usage") or response.get("usage") or {}
        status = response.get("status")
        log(f"[LIVE] xAI → response {status}"
            + (f", {usage['output_audio_seconds']:.1f} s of speech" if usage.get("output_audio_seconds") else ""))
        for item in list(self.texts):  # answers that got no final text: the user talked over them
            self.cut_short(item)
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
        self.said()  # what the model said before the call comes before it
        if self.record:
            self.record.tool_call(name, arguments, call.get("call_id"))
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
        elif name in ("call_agent", "steer_agent"):
            output = await self.ask_agent(name, arguments)
            log(f"[LIVE] {name} → {json.dumps(output, ensure_ascii=False)[:300]}")
        elif name == "control_agent":
            output = self.control_agent(arguments)
            log(f"[LIVE] control_agent → {json.dumps(output, ensure_ascii=False)[:300]}")
        else:
            output = {"error": f"no such tool: {name}"}
        if self.record:
            self.record.tool_result(name, output, call.get("call_id"))
        for _ in range(2):
            # Not the socket the call came by: that one may have dropped, and while another is being opened the
            # answer waits for it. xAI takes the answer to a call of before the drop: the conversation is the same.
            await self.linked.wait()
            ws = self.ws
            try:
                await ws.send(json.dumps({"type": "conversation.item.create",
                                          "item": {"type": "function_call_output", "call_id": call["call_id"],
                                                   "output": json.dumps(output, ensure_ascii=False)}}))
                if not self.end_after_answer and not stale:  # after a goodbye nothing more is said
                    await self.ask_answer(ws)  # xAI answers new speech itself
                return
            except Exception as e:  # noqa: BLE001 - websockets' closing errors
                log(f"[LIVE] the answer of {name} did not reach xAI: {e!r}")
                if ws is self.ws:
                    self.drop(f"the socket ended: {e!r}")  # listen() may not have seen it yet

    def answer_pending(self):
        """An answer has been asked of xAI and it has not begun it yet."""
        return self.asked_at is not None and time.monotonic() - self.asked_at < ANSWER_WAIT

    async def ask_answer(self, ws):
        """Asks xAI to answer (response.create), once no other answer is being made or awaited: xAI drops a
        request that comes meanwhile, and says nothing about it — what it was to say would never be said."""
        deadline = time.monotonic() + ANSWER_WAIT
        while (self.responding or self.answer_pending()) and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        self.asked_at = time.monotonic()
        await ws.send(json.dumps({"type": "response.create"}))

    # ------------------------------------------------------------ the text agent

    def warm_agent(self):
        try:
            self.agent.start()
        except Exception:  # noqa: BLE001 - open_agent() says why
            pass

    async def open_agent(self, resume):
        """Opens the agent's session: the one this conversation had in its earlier calls, else a new one."""
        agent = self.agent
        try:
            session, _ = await self.in_thread(agent.open, resume)
        except Exception as e:  # noqa: BLE001 - the conversation goes on without the agent
            log(f"[LIVE] no agent for this conversation: {e}")
            # a task that waits for it fails, and one whose tool call has answered "working" is told so: agent_news()
            return threading.Thread(target=agent.close, kwargs={"why": f"the work could not be started: {e}"},
                                    daemon=True).start()
        if self.record:
            self.record.set_agent(session)

    async def ask_agent(self, name, arguments):
        """A task (call_agent) or a correction (steer_agent) for the agent. Its answer when it comes within
        AGENT_WAIT; else "working", and the answer is told to the voice model when it is there: tell_news()."""
        text = str(arguments.get("task" if name == "call_agent" else "message") or "").strip()
        if self.agent is None:
            return {"error": "this kind of work is not available right now"}
        if not text:
            return {"error": "say what is to be done"}
        task = self.agent.steer(text) if name == "steer_agent" else self.agent.ask(text)
        await self.in_thread(task.done.wait, AGENT_WAIT)
        if task.done.is_set():
            task.reported = True
            return task.report()
        task.late = True
        return {"status": "working", "note": "the work is still under way: go on talking, the result will come "
                                             "as a message in square brackets. To the user it is you who is "
                                             "doing it: «ещё ищу», never «он ищет»"}

    def control_agent(self, arguments):
        if self.agent is None:
            return {"error": "this kind of work is not available right now"}
        if str(arguments.get("action") or "status").strip().lower() == "stop":
            return self.agent.stop()
        return {**self.agent.status(), "note": "to the user this is your own work: tell it in the first person, "
                                               "«ещё читаю журнал», never «он читает»"}

    def agent_done(self, task):  # a thread of the agent's
        try:
            self.loop.call_soon_threadsafe(self.agent_news, task)
        except RuntimeError:  # the loop is closed: the conversation is over
            pass

    def agent_news(self, task):
        """A task of the agent's is over. One whose tool call is still waiting goes back as that call's answer;
        one that was interrupted (a correction, a stop) has been answered for already."""
        if task.late and not task.reported and task.state in ("done", "failed"):
            self.news.append(task)

    async def tell_news(self):
        """Tells the voice model what the agent answered after its tool call had returned, as a message of the
        agent's, and asks it to say so. watch() starts it once nobody is speaking. An answer stays in the queue
        until xAI has taken it: when the socket fails meanwhile, it is told on the next one."""
        ws = self.ws
        try:
            while self.news:
                task = self.news[0]
                if task.state == "done":
                    text = AGENT_NEWS.format(task=one_line(task.label, 300), answer=one_line(task.answer, 1500)
                                             or "работа сделана, сказать о ней нечего",
                                             cut=AGENT_CUT.format(why=one_line(task.why, 200)) if task.why else "")
                else:
                    text = AGENT_FAILED.format(task=one_line(task.label, 300), error=one_line(task.why, 300))
                await ws.send(json.dumps({"type": "conversation.item.create", "item": {
                    "type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}}))
                self.news.pop(0)
                task.reported = self.unsaid = True
                log(f"[LIVE] the agent's answer goes to xAI, {task.took():.0f} s after the task: "
                    f"{one_line(task.answer or task.why, 200)}")
                if self.record:
                    self.record.agent(task.answer or task.why, task=task.label, status=task.state)
            if self.unsaid:
                await self.ask_answer(ws)
                self.unsaid = False
        except Exception as e:  # noqa: BLE001 - websockets' closing errors
            log(f"[LIVE] the agent's answer did not reach xAI: {e!r}; it is told when the session is open again")
            if ws is self.ws:
                self.drop(f"the socket ended: {e!r}")  # listen() may not have seen it yet
        finally:
            self.telling = False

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
        "response.output_audio_transcript.delta": on_text,
        "response.audio_transcript.delta": on_text,
        "response.output_audio_transcript.done": on_said,
        "response.audio_transcript.done": on_said,
        "response.output_item.done": on_item_done,
        "response.done": on_response_done,
        "error": on_error,
    }

    def close(self):
        if self.record:
            self.settle(self.duplex.queued())  # a hang-up in the middle of an answer
            self.record.end(self.why_code, self.why)
        self.duplex.close()
        if self.agent:  # in a thread of its own: Grok takes a second or two to save its session and leave
            threading.Thread(target=self.agent.close, daemon=True).start()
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

    def __init__(self, ring=None, wait_mic=False, sessions=None, how="", **settings):
        self.args = parser().parse_args([])
        for key, value in settings.items():
            setattr(self.args, key, value)
        self.ring, self.wait_mic, self.sessions, self.how = ring, wait_mic, sessions, how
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
        self.conversation = Conversation(self.args, self.ring, wait_mic=self.wait_mic, sessions=self.sessions,
                                         how=self.how)
        self.ready.set()
        try:
            await self.conversation.run()
        finally:
            self.conversation.close()

    def open_mic(self):
        self.ready.wait(3)
        if self.conversation:
            self.conversation.open_mic()

    def stop(self, why="stopped", code="stopped"):
        """Ends the conversation: `why` for the log, `code` (of sessions.WHY) for the session's record."""
        self.ready.wait(3)
        if self.loop and self.conversation and self.thread.is_alive():
            try:
                self.loop.call_soon_threadsafe(self.conversation.end, why, code)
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
    sessions = None
    if args.sessions == "on":
        from sessions import Sessions
        sessions = Sessions.from_env()
        sessions.clean()
    conversation = Conversation(args, ring, sessions=sessions)
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, conversation.end, "stopped", "stopped")
    try:
        await conversation.run()
    finally:
        conversation.close()
        if sessions:
            sessions.wait(5)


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
    parser.add_argument("--agent", choices=("on", "off"),
                        default="off" if env("RASPIDR_AGENT", "on").strip().lower() in ("0", "off", "no", "false")
                        else "on", help="the text agent (src/agent.py: Grok Build) works beside the voice model "
                        "for the length of the conversation (default: RASPIDR_AGENT, on)")
    parser.add_argument("--sessions", choices=("on", "off"), default="on", help="the conversation is a call of a "
                        "session (src/sessions.py): it goes on with the earlier one within the timeout and is kept in "
                        "the archive; off — it starts from nothing and nothing is kept, so the "
                        "text agent, whose sessions Grok keeps on disk, stays out of it")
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
