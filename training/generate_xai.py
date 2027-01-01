#!/usr/bin/env python3
"""
Synthetic data via xAI TTS (https://docs.x.ai/developers/model-capabilities/audio/text-to-speech).

    ../.venv-train/bin/python generate_xai.py --word alo_iris

Key comes from the XAI_API_KEY env var or the project .env (gitignored).
  <word data>/xai/pos/ — the wake phrase: 28 voices × speed × delivery
  <word data>/xai/neg/ — same voices: similar phrases and ordinary speech (so "xAI voice" doesn't become a phrase cue)
The phrases of each word are in words.py. A rerun downloads only what is missing.
"""
import argparse
import itertools
import json
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import words

HERE = os.path.dirname(os.path.abspath(__file__))
API = "https://api.x.ai/v1"

POS_SPEEDS = (0.8, 0.95, 1.1, 1.3)
NEG_SPEEDS = (0.9, 1.15)


def key():
    k = os.environ.get("XAI_API_KEY")
    if not k:
        with open(os.path.join(os.path.dirname(HERE), ".env")) as f:
            for line in f:
                if line.startswith("XAI_API_KEY="):
                    k = line.strip().split("=", 1)[1]
    return k


def tts(k, text, voice, speed, path):
    body = json.dumps({"text": text, "voice_id": voice, "language": "ru", "speed": speed}).encode()
    for attempt in range(5):
        req = urllib.request.Request(API + "/tts", data=body, method="POST", headers={
            "Authorization": f"Bearer {k}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            with open(path + ".part", "wb") as f:
                f.write(data)
            os.replace(path + ".part", path)
            return True
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503) and attempt < 4:
                time.sleep(2 ** attempt)
                continue
            print(f"  error {e.code} {voice} «{text}»: {e.read()[:200]!r}")
            return False
        except Exception as e:  # network
            if attempt < 4:
                time.sleep(2 ** attempt)
                continue
            print(f"  error {voice} «{text}»: {e}")
            return False


def main():
    p = argparse.ArgumentParser()
    words.add_argument(p)
    word = words.Word(p.parse_args().word)
    out = word.xai
    k = key()
    req = urllib.request.Request(API + "/tts/voices", headers={"Authorization": f"Bearer {k}"})
    voices = [v["voice_id"] for v in json.load(urllib.request.urlopen(req))["voices"]]
    jobs = []
    for d in ("pos", "neg"):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    for v, (tag, text), sp in itertools.product(voices, word.xai_pos, POS_SPEEDS):
        jobs.append((text, v, sp, os.path.join(out, "pos", f"xai_{v}_{tag}_s{sp}.mp3")))
    for v, (i, text), sp in itertools.product(voices, enumerate(word.xai_neg), NEG_SPEEDS):
        jobs.append((text, v, sp, os.path.join(out, "neg", f"xai_{v}_n{i:02d}_s{sp}.mp3")))
    todo = [j for j in jobs if not os.path.exists(j[3])]
    chars = sum(len(j[0]) for j in todo)
    print(f"{len(voices)} voices; {len(jobs)} jobs, {len(todo)} left (~{chars} chars, "
          f"~${chars * 15 / 1e6:.2f})", flush=True)

    done = fail = 0
    t0 = time.time()
    with ThreadPoolExecutor(6) as ex:
        for ok in ex.map(lambda j: tts(k, *j), todo):
            done += ok
            fail += not ok
            if (done + fail) % 50 == 0:
                print(f"  {done + fail}/{len(todo)} ({time.time() - t0:.0f} s)", flush=True)
    print(f"done: {done}, errors {fail}; pos={len(os.listdir(os.path.join(out, 'pos')))}, "
          f"neg={len(os.listdir(os.path.join(out, 'neg')))}")


if __name__ == "__main__":
    main()
