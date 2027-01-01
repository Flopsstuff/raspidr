#!/usr/bin/env python3
"""
False activations per hour on continuous Russian speech: the utterances of a speech corpus are glued into one stream
(a short pause between them) → openWakeWord features → model, and the activations are counted the way the speaker
counts them (--patience frames in a row above the threshold = one activation).

    ../.venv-train/bin/python eval_speech.py --word alo_iris [--model ../models/alo_iris.npz] [data/golos/*.parquet]

The corpus: parquet files with the columns `audio` ({bytes: a WAV file}) and `transcription`, as Golos is published on
Hugging Face (bond005/sberdevices_golos_100h_farfield, bond005/sberdevices_golos_10h_crowd — commands to a voice
assistant, recorded up close and from afar). Needs pyarrow (<18 with numpy 1.x). Utterances whose transcription has
the wake phrase itself (the word's `wake` spellings in words.py, or --skip) are left out: they are no false
activation. Its parts and similar phrases («купи ирис») stay in — firing on them is what is counted.
"""
import argparse
import glob
import io
import os
import sys
import time
import wave

import numpy as np
import pyarrow.parquet as pq
from openwakeword.utils import AudioFeatures

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
from wakeword import NpzModel  # noqa: E402
import words  # noqa: E402

SR = 16000
HOP = 1280  # samples per feature frame (80 ms)
LEAD = 12400  # samples from the start of the first mel window to the end of a feature frame
CHUNK_S = 300  # features are computed on chunks of this length
GAP_S = 0.4  # pause between utterances
MIN_S = 4  # a chunk shorter than this is padded with silence: under 2 s there are fewer than the model's 16 frames


def plain(text):
    """A transcript and a phrase brought to one spelling: «ё» is often written «е»."""
    return " ".join(text.lower().replace("ё", "е").split())


def utterances(paths, skip):
    skip = [plain(s) for s in skip]
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=["audio", "transcription"]):
            for row in batch.to_pylist():
                text = row["transcription"] or ""
                if any(s in plain(text) for s in skip):
                    continue
                with wave.open(io.BytesIO(row["audio"]["bytes"])) as w:
                    if w.getframerate() != SR or w.getnchannels() != 1 or w.getsampwidth() != 2:
                        continue
                    yield np.frombuffer(w.readframes(w.getnframes()), np.int16), text


def chunks(paths, skip):
    """(int16 audio of about CHUNK_S, [(start sample, end sample, text)]) — whole utterances only."""
    gap = np.zeros(int(GAP_S * SR), np.int16)
    parts, spans, n = [], [], 0
    for pcm, text in utterances(paths, skip):
        spans.append((n, n + len(pcm), text))
        parts += [pcm, gap]
        n += len(pcm) + len(gap)
        if n >= CHUNK_S * SR:
            yield np.concatenate(parts), spans
            parts, spans, n = [], [], 0
    if parts:
        yield np.concatenate(parts), spans


def features(feats, pcm):
    """openWakeWord features of a chunk, (N, 96) with N >= 16. The last chunk of a file can be a single short
    utterance: it is padded with silence, which fires nothing."""
    if len(pcm) < MIN_S * SR:
        pcm = np.concatenate([pcm, np.zeros(MIN_S * SR - len(pcm), np.int16)])
    pcm = pcm[:len(pcm) // HOP * HOP]  # embed_clips miscounts the frames of a clip that isn't a whole number of them
    return feats.embed_clips(pcm[None], batch_size=128, ncpu=4)[0]


def scores(model, feats):
    """The model on every window of 16 feature frames: feats (N, 96) → (N - 15,)."""
    x = np.lib.stride_tricks.sliding_window_view(feats, (16, 96))[:, 0].reshape(-1, 16 * 96).astype(np.float32)
    for wt, b, g, be in model.layers:
        x = x @ wt.T + b
        x = (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-5) * g + be
        x = np.maximum(x, 0)
    return 1 / (1 + np.exp(-(x @ model.w3.T + model.b3)[:, 0]))


def activations(s, thr, patience):
    """Indices where the score has been above the threshold for `patience` frames in a row (once per run)."""
    above = (s >= thr).astype(np.int8)
    run = np.zeros(len(s), np.int32)
    for i in range(len(s)):
        run[i] = (run[i - 1] + 1 if i else 1) if above[i] else 0
    return np.where(run == patience)[0]


def main():
    p = argparse.ArgumentParser()
    words.add_argument(p)
    p.add_argument("--model", help="default: models/<word>.npz")
    p.add_argument("--patience", type=int, default=2, help="frames in a row above the threshold, as on the speaker")
    p.add_argument("--skip", help="leave out utterances with these phrases, comma-separated (default: the word's "
                                  "wake phrase as words.py spells it)")
    p.add_argument("--show", type=int, default=15, help="how many of the loudest false activations to print")
    p.add_argument("paths", nargs="*")
    args = p.parse_args()
    model = NpzModel(args.model or os.path.join(os.path.dirname(HERE), "models", f"{args.word}.npz"))
    skip = [s for s in args.skip.split(",") if s.strip()] if args.skip is not None else words.Word(args.word).wake
    paths = args.paths or sorted(glob.glob(os.path.join(HERE, "data", "golos", "*.parquet")))

    feats = AudioFeatures(inference_framework="onnx", ncpu=4)
    thresholds = (0.5, 0.7, 0.9)
    t0 = time.time()
    for path in paths:
        hits = {thr: [] for thr in thresholds}  # (score, text)
        seconds = count = 0
        for pcm, spans in chunks([path], skip):
            s = scores(model, features(feats, pcm))
            seconds += len(pcm) / SR  # the audio that was heard, without the padding
            count += len(spans)
            ends = np.array([b for _, b, _ in spans])
            for thr in thresholds:
                for i in activations(s, thr, args.patience):
                    at = (i + 15) * HOP + LEAD  # the sample the window ends at
                    k = min(int(np.searchsorted(ends, at - SR // 2)), len(spans) - 1)
                    hits[thr].append((float(s[i:i + 12].max()), spans[k][2]))
        hours = seconds / 3600
        print(f"\n== {os.path.basename(path)}: {count} utterances, {hours:.2f} h ({time.time() - t0:.0f} s)")
        for thr in thresholds:
            print(f"   threshold {thr}: {len(hits[thr])} false activations, {len(hits[thr]) / hours:.2f} per hour")
        for sc, text in sorted(hits[thresholds[0]], reverse=True)[:args.show]:
            print(f"   {sc:5.3f}  {text}")


if __name__ == "__main__":
    main()
