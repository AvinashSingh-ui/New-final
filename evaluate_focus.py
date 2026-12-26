"""Replay complete held-out clips with the same state machine as the webcam."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from focus_data import MANIFEST, records
from focus_model import FocusModel, LABELS, LENGTH, MODEL_FILE, STRICT_CONFIG
from full_model import FULL_FILE, FULL_CONFIG, FullModel, load_specialist
from gesture_data import read_clip
from rest_data import load_rest, rest_span, segments
from gesture_stream import GestureStream


def probabilities(clips, model):
    # Batch inference offline. The decision pass below still processes every frame in order.
    windows = []
    for _, raw in clips:
        stream = GestureStream(model.labels, model.length)
        for row in raw:
            if stream.observe(row) is None:
                windows.append(np.stack(stream.sequence))
    if not windows:
        return np.empty((0, len(model.labels)))
    return np.concatenate([model.predict(np.stack(windows[i:i+256]))
                           for i in range(0, len(windows), 256)])


def replay(clips, probs, labels=LABELS, length=LENGTH, **settings):
    outcomes = defaultdict(Counter)
    failures = Counter()
    it = iter(probs)
    for label, raw in clips:
        stream = GestureStream(labels, length, **{**STRICT_CONFIG, **settings})
        votes = Counter()
        for row in raw:
            d = stream.observe(row)
            if d is None:
                d = stream.classify(next(it))
            if d.state == "Gesture":
                votes[d.label] += 1
        # A rest trial must finish Idle without displaying any symptom.
        if label == "Idle" and not votes and d.state == "Idle":
            votes["Idle"] = 1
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


def load_clips(data, manifest, split, variant=None, labels=LABELS, rest_segments=None):
    clips = []
    rest = load_rest(rest_segments)
    for rel, label, group in records(data, manifest, labels):
        if group != split or label not in labels:
            continue
        if variant is None:
            raw = read_clip(data / rel)[::2]
        elif (variant / rel).is_file():
            raw = read_clip(variant / rel)
        else:
            continue
        clips.append((label, raw))
        if rest:
            span = rest_span(read_clip(data / rel), split, rest)
            _, neutral = segments(raw, span, True)
            if neutral is not None:
                clips.append(("Idle", neutral))
    if not clips:
        raise ValueError("No matching clips for this split and variant")
    return clips


def report(clips, model, **settings):
    outcomes, failures = replay(clips, probabilities(clips, model), model.labels, model.length, **settings)
    print("label | clips | correct | wrong | abstain | any wrong display")
    total = sum((outcomes[label] for label in model.labels if label not in ("Other", "Idle")), Counter())
    for label in (*model.labels, "Supported"):
        counts = total if label == "Supported" else outcomes[label]
        print(label, *(counts[k] for k in ("n", "correct", "wrong", "abstain", "any_wrong")), sep=" | ")
    for (label, shown), n in failures.most_common():
        print(label, "->", shown, n)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--rest-segments", type=Path, help="Also replay reviewed Idle segments")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--full", action="store_true", help="Evaluate the full webcam model")
    modes.add_argument("--specialist", action="store_true", help="Evaluate only the new portable network")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--variant", type=Path, nargs="*", help="Half-rate replays with matching names")
    args = parser.parse_args()
    settings = STRICT_CONFIG
    if args.full or args.specialist:
        path = args.weights or FULL_FILE
        model = load_specialist(path) if args.specialist else FullModel(path)
        settings = FULL_CONFIG
    else:
        model = FocusModel(args.weights or MODEL_FILE)
    for folder in [None, *(args.variant or [])]:
        print(args.split, folder or "original")
        clips = load_clips(args.data, args.manifest, args.split, folder, model.labels, args.rest_segments)
        report(clips, model, **settings)


if __name__ == "__main__":
    main()
