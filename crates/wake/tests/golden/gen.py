#!/usr/bin/env python3
"""Reference numbers for the tests of crates/wake, from the Python detector and openWakeWord's own models.

    .venv/bin/python crates/wake/tests/golden/gen.py            # on the Mac, from the project folder

Needs what the assistant needs there: numpy, onnxruntime and the openwakeword package with its models
(`openwakeword.utils.download_models()`).  Writes crates/wake/tests/golden/expected.txt:

[gate]       `QuietGate` of src/wakeword.py over noise of changing loudness: the loudness of every frame, how many
             frames the gate let through at every step, where its noise floor ended up.
[mlp NAME]   `NpzModel` of src/wakeword.py for models/NAME.npz: the value before the sigmoid for a few inputs.
[features]   Embeddings of a test signal, windows placed the way the Rust detector places them: the melspectrogram
             of each 80 ms frame with the 30 ms before it, then openWakeWord's embedding model over 76 mel frames.

The test signals are made with integer arithmetic only — src/golden.rs makes the same samples.  At the end the
script also checks, without storing anything, that those windows are what openWakeWord's own AudioFeatures computes
when the sound is fed 40 ms later: the stream of the Rust detector lags its Python twin by half a frame, no more.
"""
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
FRAME = 1280


class Noise:
    def __init__(self, seed):
        self.state = seed

    def next(self):
        self.state = (self.state * 1664525 + 1013904223) & 0xFFFFFFFF
        return (self.state >> 16) & 0xFFFF

    def sample(self, level):
        return self.next() * level // 32768 - level

    def frame(self, level):
        return np.array([self.sample(level) for _ in range(FRAME)], dtype=np.int16)


def speechlike(frames, seed):
    levels = [300, 3000, 9000, 1500, 6000, 200, 12000, 800]
    periods = [64, 40, 100, 32, 80, 50, 26, 120]
    noise, out = Noise(seed), []
    for n in range(frames * FRAME):
        level, period = levels[n // FRAME % 8], periods[n // FRAME % 8]
        triangle = abs(2 * (n % period) - period) * 2 * level // period - level
        out.append((noise.sample(level) + triangle + 2 * level) // 2 - level)
    return np.array(out, dtype=np.int16)


def numbers(values, fmt="{}"):
    return " ".join(fmt.format(v) for v in values)


def gate():
    from wakeword import QuietGate
    # quiet, a burst, the hold, quiet again, a louder background that the floor has to climb to, a burst over it
    levels = [40] * 30 + [4000] * 3 + [40] * 40 + [300] * 25 + [2500] * 2 + [300] * 400 + [2500] + [300] * 30
    g, noise = QuietGate(), Noise(7)
    fed = [len(g(noise.frame(level))) for level in levels]
    return ["[gate]", "levels: " + numbers(levels), "fed: " + numbers(fed), f"floor_dbfs: {g.floor_dbfs():.4f}"]


def mlp(name):
    path = os.path.join(ROOT, "models", name + ".npz")
    w = np.load(path)
    cases, logits = [(11, 4096), (12, 4096), (13, 16384), (14, 65536)], []
    for seed, scale in cases:
        noise = Noise(seed)
        x = np.array([(noise.next() - 32768) / scale for _ in range(w["w1"].shape[1])], dtype=np.float32).reshape(1, -1)
        for i in ("1", "2"):  # NpzModel.__call__ without its sigmoid
            x = x @ w["w" + i].T + w["b" + i]
            x = (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-5) * w["g" + i] + w["be" + i]
            x = np.maximum(x, 0)
        logits.append(float((x @ w["w3"].T + w["b3"])[0, 0]))
    return [f"[mlp {name}]", "seeds: " + numbers(s for s, _ in cases), "scales: " + numbers(s for _, s in cases),
            "logits: " + numbers(logits, "{:.5f}")]


def features():
    import onnxruntime as ort
    import openwakeword
    models = os.path.join(os.path.dirname(openwakeword.__file__), "resources", "models")
    melspec = ort.InferenceSession(os.path.join(models, "melspectrogram.onnx"), providers=["CPUExecutionProvider"])
    embedding = ort.InferenceSession(os.path.join(models, "embedding_model.onnx"), providers=["CPUExecutionProvider"])
    mel_in, emb_in = melspec.get_inputs()[0].name, embedding.get_inputs()[0].name
    frames, seed, picks = 40, 21, [9, 10, 17, 24, 31, 39]
    audio = speechlike(frames, seed)

    def ours(samples):
        """Mel frames the way the detector makes them (8 per frame of sound, from it and the 480 samples before),
        and the embedding of the window that ends with each frame's pulse; None before the first whole window."""
        tail, mel, out = np.zeros(480, dtype=np.float32), [], []
        for i in range(len(samples) // FRAME):
            x = np.concatenate([tail, samples[i * FRAME:(i + 1) * FRAME].astype(np.float32)])
            tail = x[-480:]
            mel.extend(melspec.run(None, {mel_in: x[None, :]})[0].reshape(8, 32) / 10 + 2)
            start = 8 * (i - 9)
            window = np.array(mel[start:start + 76], dtype=np.float32).reshape(1, 76, 32, 1) if start >= 0 else None
            out.append(None if window is None else embedding.run(None, {emb_in: window})[0].ravel())
        return out

    mine = ours(audio)
    lines = ["[features]", f"frames: {frames}", f"seed: {seed}", "pulses: " + numbers(picks)]
    lines += [f"pulse {p}: " + numbers(mine[p], "{:.4f}") for p in picks]

    # not stored: openWakeWord's own streaming features give the same windows for the sound fed 640 samples later
    from openwakeword.utils import AudioFeatures
    theirs_feats = AudioFeatures(inference_framework="onnx")
    theirs = []
    for i in range(frames):
        theirs_feats(audio[i * FRAME:(i + 1) * FRAME])
        theirs.append(theirs_feats.get_features(1).ravel().copy())
    shifted = ours(audio[640:])
    worst = max(float(np.abs(shifted[p] - theirs[p]).max()) for p in range(10, frames - 1))
    peak = max(float(np.abs(theirs[p]).max()) for p in range(10, frames - 1))
    print(f"openWakeWord's AudioFeatures against the detector's windows 40 ms later: max diff {worst:.5f} of peak {peak:.1f}")
    return lines


def main():
    lines = ["# Written by gen.py — do not edit by hand."] + gate()
    for path in sorted(glob.glob(os.path.join(ROOT, "models", "*.npz"))):
        lines += mlp(os.path.splitext(os.path.basename(path))[0])
    lines += features()
    with open(os.path.join(HERE, "expected.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"written: {os.path.join(HERE, 'expected.txt')}")


if __name__ == "__main__":
    main()
