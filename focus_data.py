"""Keep all variants of a recording together, before generating windows."""
import hashlib
import json
from pathlib import Path

import numpy as np

from focus_model import LABELS
from gesture_data import ROOT, audit_clips, read_clip

MANIFEST = ROOT / "focus_split.json"


def ranked(paths):
    items = []
    for path in paths:
        digest = hashlib.sha256(read_clip(path).astype("<f4").tobytes()).hexdigest()
        items.append((digest, path))
    items.sort()
    signature = hashlib.sha256("".join(d for d, _ in items).encode()).hexdigest()
    return signature, [p for _, p in items]


def records(data, manifest=MANIFEST, labels=LABELS):
    if not Path(manifest).is_file():
        raise ValueError("Missing split manifest. Train with --new-split and --manifest first.")
    plan = json.loads(Path(manifest).read_text(encoding="utf-8"))
    for name, entry in sorted(plan.items()):
        signature, paths = ranked((data / name).rglob("*.npy"))
        if signature != entry["signature"] or len(paths) != len(entry["split"]):
            raise ValueError(f"Recordings changed for {name}. Make a new split before training.")
        for p, split in zip(paths, entry["split"]):
            if split in ("train", "val", "test"):
                yield p.relative_to(data), name if name in labels else "Other", split


def make_manifest(data, output, seed=42, labels=LABELS):
    """Create a separate recording split for a new dataset after duplicate review."""
    rng = np.random.default_rng(seed)
    files = {d.name: sorted(d.rglob("*.npy")) for d in sorted(data.iterdir())
             if d.is_dir() and any(d.rglob("*.npy"))}
    if "Other" not in labels:
        files = {k: v for k, v in files.items() if k in labels}
        missing = sorted(set(labels) - set(files))
        if missing:
            raise ValueError(f"Missing recordings for {missing}")
    elif not set(labels[:-1]).issubset(files) or not set(files).difference(labels[:-1]):
        raise ValueError("Include all ten gestures plus at least one negative class.")
    issues = audit_clips(files)
    if issues:
        raise ValueError(f"Review duplicate or conflicting clips before splitting: {issues[0]}")
    plan = {}
    for label, paths in files.items():
        if len(paths) < 5:
            raise ValueError(f"Need at least five distinct recordings of {label}")
        signature, paths = ranked(paths)
        n = len(paths)
        test = max(1, round(.2 * n))
        val = max(1, round(.15 * n))
        split = ["test"] * test + ["val"] * val + ["train"] * (n - val - test)
        rng.shuffle(split)
        plan[label] = dict(signature=signature, split=split)
    with Path(output).open("x", encoding="utf-8") as f:
        json.dump(plan, f, indent=2)
