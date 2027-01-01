#!/usr/bin/env python3
"""
The greetings the speaker answers the wake word with, spoken by an xAI voice (needs XAI_API_KEY and ffmpeg; run it
on the Mac).

    .venv/bin/python src/tools/make_greetings.py                 # all of sounds/greetings/phrases.tsv
    .venv/bin/python src/tools/make_greetings.py --voice luna --only greet_03.wav

phrases.tsv: `<file>.wav<TAB>text`, one greeting per line. Each is synthesized, trimmed of the silence around it,
brought to one peak level and written as a WAV 24 kHz mono with a proper header. The voice should be the one of the
live conversation (RASPIDR_LIVE_VOICE), so that the greeting and the conversation sound like one speaker. Speech
synthesis isn't repeatable: a rerun says the same text a little differently.
"""
import argparse
import json
import os
import subprocess
import sys
import urllib.request
import wave

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from xai_auth import env  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SR = 24000
API = "https://api.x.ai/v1/tts"


def tts(key, text, voice, speed):
    body = json.dumps({"text": text, "voice_id": voice, "language": "ru", "speed": speed}).encode()
    req = urllib.request.Request(API, data=body, method="POST", headers={
        "Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        audio = r.read()
    raw = subprocess.run(["ffmpeg", "-v", "quiet", "-i", "-", "-f", "s16le", "-ac", "1", "-ar", str(SR), "-"],
                         input=audio, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768


def trim(x, pad=0.08):
    """Cut the silence around the phrase (10 ms frames, 40 dB below the loudest), leave `pad` s on both sides."""
    hop = SR // 100
    n = len(x) // hop
    db = 20 * np.log10(np.sqrt((x[:n * hop].reshape(n, hop) ** 2).mean(1)) + 1e-9)
    on = np.where(db > db.max() - 40)[0]
    a = max(0, on[0] * hop - int(pad * SR))
    b = min(len(x), (on[-1] + 1) * hop + int(pad * SR))
    return x[a:b]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--folder", default=os.path.join(ROOT, "sounds", "greetings"))
    p.add_argument("--voice", default=env("RASPIDR_LIVE_VOICE", "luna"))
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--peak", type=float, default=-2.0, help="peak level of every greeting, dBFS")
    p.add_argument("--only", nargs="*", help="only these files of phrases.tsv")
    args = p.parse_args()
    key = env("XAI_API_KEY").strip()
    if not key:
        sys.exit("XAI_API_KEY isn't set (.env)")

    with open(os.path.join(args.folder, "phrases.tsv"), encoding="utf-8") as f:
        phrases = [ln.rstrip("\n").split("\t", 1) for ln in f if "\t" in ln]
    for name, text in phrases:
        if args.only and name not in args.only:
            continue
        x = trim(tts(key, text, args.voice, args.speed))
        x = x / (np.abs(x).max() + 1e-9) * 10 ** (args.peak / 20)
        with wave.open(os.path.join(args.folder, name), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes((x * 32767).astype(np.int16).tobytes())
        print(f"{name}  {len(x) / SR:4.1f} s  {args.voice}  «{text}»", flush=True)


if __name__ == "__main__":
    main()
