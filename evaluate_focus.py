"""Replay complete held-out clips with the same state machine as the webcam."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from focus_data import MANIFEST, records
from focus_model import FocusModel, LABELS, LENGTH, MODEL_FILE, STRICT_CONFIG
from gesture_data import read_clip
from gesture_stream import GestureStream


def probabilities(clips, model):
    # Batch inference offline. The decision pass below still processes every frame in order.
    windows = []
    for _, raw in clips:
        stream = GestureStream(LABELS, LENGTH)
        for row in raw:
            if stream.observe(row) is None:
                windows.append(np.stack(stream.sequence))
    if not windows:
        return np.empty((0, len(LABELS)))
    return np.concatenate([model.predict(np.stack(windows[i:i+256]))
                           for i in range(0, len(windows), 256)])


def replay(clips, probs, **settings):
    outcomes = defaultdict(Counter)
    failures = Counter()
    it = iter(probs)
    for label, raw in clips:
        stream = GestureStream(LABELS, LENGTH, **{**STRICT_CONFIG, **settings})
        votes = Counter()
        for row in raw:
            d = stream.observe(row)
            if d is None:
                d = stream.classify(next(it))
            if d.state == "Gesture":
                votes[d.label] += 1
        top = votes.most_common(2)
        chosen = top[0][0] if top and (len(top) == 1 or top[0][1] > top[1][1]) else None
        summary = outcomes[label]
        summary["n"] += 1
        if any(name != label for name in votes):
            summary["any_wrong"] += 1
        if chosen is None:
            summary["abstain"] += 1
        elif chosen == label:
            summary["correct"] += 1
        else:
            summary["wrong"] += 1
            failures[label, chosen] += 1
    if next(it, None) is not None:
        raise ValueError("Replay out of sync")
    return outcomes, failures


def load_clips(data, manifest, split, variant=None):
    clips = []
    for rel, label, group in records(data, manifest):
        if group != split:
            continue
        if variant is None:
            raw = read_clip(data / rel)[::2]
        elif (variant / rel).is_file():
            raw = read_clip(variant / rel)
        else:
            continue
        clips.append((label, raw))
    if not clips:
        raise ValueError("No matching clips for this split and variant")
    return clips


def report(clips, model, **settings):
    outcomes, failures = replay(clips, probabilities(clips, model), **settings)
    print("label | clips | correct | wrong | abstain | any wrong display")
    total = sum((outcomes[label] for label in LABELS[:-1]), Counter())
    for label in (*LABELS, "Supported"):
        counts = total if label == "Supported" else outcomes[label]
        print(label, *(counts[k] for k in ("n", "correct", "wrong", "abstain", "any_wrong")), sep=" | ")
    for (label, shown), n in failures.most_common():
        print(label, "->", shown, n)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--weights", type=Path, default=MODEL_FILE)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--variant", type=Path, nargs="*", help="Half-rate replays with matching names")
    args = parser.parse_args()
    model = FocusModel(args.weights)
    for folder in [None, *(args.variant or [])]:
        print(args.split, folder or "original")
        report(load_clips(args.data, args.manifest, args.split, folder), model)


if __name__ == "__main__":
    main()
