"""Replay labeled recordings through the original and updated webcam decisions."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report

from gesture_data import ROOT, audit_clips, inventory, read_classes, read_clip, windows
from gesture_stream import GestureStream


def replay(raw, probs, label, classes, length):
    """Use each overlapping window exactly once. Reset all state between clips."""
    stream = GestureStream(classes, length)
    old = None
    old_counts, new_counts, close = Counter(), Counter(), Counter()
    for i, frame in enumerate(raw):
        decision = stream.observe(frame)
        if i < length - 1:
            continue
        row = probs[i - length + 1]
        old = row if old is None else .6 * row + .4 * old
        winner = classes[old.argmax()]
        old_counts[winner if old.max() >= .55 and winner != "Idle" else "Listening"] += 1
        if decision is None:
            decision = stream.classify(row)
        new_counts[decision.label or decision.state.split()[0]] += 1
        first, second = np.argsort(row)[-2:][::-1]
        if row[first] - row[second] < stream.margin:
            close[" / ".join(sorted([classes[first], classes[second]]))] += 1
    return {"truth": label, "before": old_counts, "after": new_counts, "close": close}


def summarize(records, classes):
    summary = {}
    for mode in ("before", "after"):
        clips_hit = clips_wrong = 0
        wrong, emitted = Counter(), Counter()
        for result in records:
            label, counts = result["truth"], result[mode]
            emitted.update(counts)
            clips_hit += int(counts.get(label, 0) > 0)
            errors = {f"{label} -> {k}": v for k, v in counts.items()
                      if k in classes and k not in ("Idle", label)}
            wrong.update(errors)
            clips_wrong += bool(errors)
        summary[mode] = dict(clips_with_match=clips_hit, clips_with_other_gesture=clips_wrong,
                             other_gesture_windows=sum(wrong.values()), confusion=wrong,
                             displayed=emitted)
    return summary


def evaluate(files, folder):
    from gesture_model import load_bundle
    model, classes, scaler = load_bundle(folder)
    length = model.input_shape[1]
    records, truth, predictions = [], [], []
    for label, paths in files.items():
        for path in paths:
            raw = read_clip(path)
            x = windows(raw, length, stride=1)
            batches = []
            for start in range(0, len(x), 128):
                part = x[start:start + 128]
                scaled = scaler.transform(part.reshape(-1, part.shape[-1])).reshape(part.shape).astype(np.float32)
                batches.append(model(scaled, training=False).numpy())
            probs = np.concatenate(batches)
            # The network can be evaluated on a padded short clip. A live stream
            # cannot emit a prediction until it has a complete input window.
            truth.extend([label] * len(probs))
            predictions.extend(classes[k] for k in probs.argmax(axis=1))
            result = replay(raw, probs, label, classes, length)
            result["file"] = path.name
            records.append(result)
    print("\nRaw classifier, stride 1 (overlapping windows, padded if short)")
    print(classification_report(truth, predictions, labels=classes, zero_division=0, digits=3))
    close = Counter()
    for item in records:
        close.update(item["close"])
    summary = summarize(records, classes)
    print("Pairs with top-two gap below 0.30:", close.most_common(10))
    print("Webcam replay after initial buffer. A clip may contain a match and an error.")
    for mode, stats in summary.items():
        print(f"{mode}: {stats['clips_with_match']}/{len(records)} clips with a match, "
              f"{stats['clips_with_other_gesture']} with a different gesture, "
              f"{stats['other_gesture_windows']} other-gesture windows.")
        print("Different gesture counts:", dict(stats["confusion"]))
    return {"summary": summary, "close_pairs": close, "clips": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keypoints_dir", type=Path, default=Path("Dataset_Keypoints"))
    parser.add_argument("--model-dir", type=Path, default=ROOT)
    parser.add_argument("--all", action="store_true", help="Replay all available files, including training clips")
    parser.add_argument("--audit-only", action="store_true", help="Check recording labels without TensorFlow")
    parser.add_argument("--report", type=Path, help="Local JSON with counts and filenames for review")
    args = parser.parse_args()
    labels = read_classes(args.model_dir / "classes.txt")
    root = args.keypoints_dir
    try:
        files = inventory(root, labels)
    except ValueError as exc:
        parser.error(str(exc))
    missing = [name for name in labels if not files[name]]
    print("Missing classes (untested):", missing)
    issues = []
    for kind, left_label, left, right_label, right in audit_clips(files):
        entry = dict(kind=kind, left=left.relative_to(root).as_posix(),
                     right=right.relative_to(root).as_posix(), cross_label=left_label != right_label)
        issues.append(entry)
        print("REVIEW" if entry["cross_label"] else "Possible copy", kind, entry["left"], entry["right"])
    report = {"missing": missing, "review": issues}
    if not args.audit_only:
        manifest = args.model_dir / "validation.json"
        if manifest.exists() and not args.all:
            selected = json.loads(manifest.read_text(encoding="utf-8"))
            if set(selected) != set(labels):
                parser.error("Validation labels differ from the checkpoint.")
            for name in labels:
                paths = [root / item for item in selected[name]]
                if not paths or not set(paths).issubset(files[name]):
                    parser.error(f"Missing or invalid validation clips for {name}")
                files[name] = paths
            report["scope"] = "Saved validation videos"
        else:
            report["scope"] = "Diagnostic replay only. The model may have seen these recordings."
        print(report["scope"])
        report.update(evaluate(files, args.model_dir))
    if args.report:
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
