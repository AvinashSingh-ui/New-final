"""Fit the gesture transformer from scratch. The test fold never enters model fitting."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from focus_data import MANIFEST, make_manifest, records
from focus_model import LABELS, LENGTH, build_network, encode
from gesture_data import augment_sequence, normalize_landmarks, read_clip
from rest_data import load_rest, rest_span, segments


def samples(raw, half_rate, train, rng, idle=False):
    centered = np.stack([normalize_landmarks(x) for x in raw])
    # Dark replays have already been sampled every other frame.
    base_step = 1 if half_rate else 2
    count = (4 if idle else 16) if train else (1 if idle else 5)
    for j in range(count):
        step = base_step * (rng.uniform(.48, 1.35) if train else 1)
        span = min(len(raw) - 1, (LENGTH - 1) * step)
        pos = (j + rng.random()) / count if train else j / max(1, count - 1)
        start = pos * (len(raw) - 1 - span)
        idx = np.rint(np.linspace(start, start + span, LENGTH)).astype(int)
        seq = centered[idx]
        if train:
            pose = seq[:, :132].reshape(-1, 33, 4)
            quality = np.min(pose[:, 11:13, 3], axis=1) >= .35
            if np.mean(quality) < .85:
                continue
            # Do not teach the model that neutral tails are symptoms.
            hips = pose[:, 23:25, 1].mean(axis=1)
            down = (hips > .05) & (pose[:, 15:17, 1].min(axis=1) > .88 * hips)
            if not idle and np.mean(down) > .6:
                continue
            seq = augment_sequence(seq, rng)
            if rng.random() < .22:
                seq[:, 132:] = 0
        yield seq


def datasets(data, dim, manifest, seed, labels=LABELS, rest=None, extra=None):
    rng = np.random.default_rng(seed)
    rows = {"train": [], "val": []}
    count = Counter()
    for relative, label, split in records(data, manifest, labels):
        if split not in rows or label not in labels:
            continue
        raw = read_clip(data / relative)
        span = rest_span(raw, split, rest)
        variants = [(raw, False)]
        for folder in [dim, extra if split == "train" else None]:
            if folder is not None and (folder / relative).is_file():
                variants.append((read_clip(folder / relative), True))
        for clip, half_rate in variants:
            count[split, "dim" if half_rate else "clean"] += 1
            active, neutral = segments(clip, span, half_rate)
            examples = [(part, label) for part in active]
            if neutral is not None:
                examples.append((neutral, "Idle"))
            for part, target in examples:
                for seq in samples(part, half_rate, split == "train", rng, target == "Idle"):
                    rows[split].append((seq, labels.index(target)))
    print("Recordings by source", count, flush=True)
    for split, pairs in rows.items():
        x, y = zip(*pairs)
        if set(y) != set(range(len(labels))):
            raise ValueError(f"Missing usable gesture or negative examples in {split}")
        # Limit memory for the extra contact features on smaller laptops.
        x = np.concatenate([encode(np.stack(x[i:i+256]), "Idle" in labels)
                            for i in range(0, len(x), 256)])
        yield x, np.array(y, dtype=np.int32)


def fit(args):
    import keras
    keras.utils.set_random_seed(args.seed)
    labels = args.labels
    (x, y), (vx, vy) = datasets(
        args.data, args.dim, args.manifest, args.seed, labels,
        load_rest(args.rest_segments), args.extra_dim,
    )
    mu, std = x.mean(axis=(0, 1)), x.std(axis=(0, 1)).clip(.08)
    x = ((x - mu) / std).clip(-5, 5)
    vx = ((vx - mu) / std).clip(-5, 5)
    # Partially balance classes after quality filtering and augmentation.
    weights = 1 / np.sqrt(np.bincount(y)[y])
    weights /= weights.mean()
    print("Windows", np.bincount(y), np.bincount(vy), flush=True)
    model = build_network(x.shape[-1], len(labels))
    model.compile(optimizer=keras.optimizers.Adam(.0015, clipnorm=1),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    history = model.fit(x, y, sample_weight=weights, validation_data=(vx, vy), batch_size=64,
                        epochs=45, verbose=2, callbacks=[
                            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=.5,
                                                              patience=3, min_lr=.00006),
                            keras.callbacks.EarlyStopping(monitor="val_loss", patience=9,
                                                          restore_best_weights=True)])
    print("Best validation epoch", np.argmin(history.history["val_loss"]) + 1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, labels=np.array(labels), mean=mu, std=std,
                        length=LENGTH, format=2 if "Idle" in labels else 1, **{f"w{i}": v for i, v in enumerate(model.get_weights())})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Raw .npy files by class")
    parser.add_argument("--dim", type=Path, help="Parallel folder of dim replays, same relative names")
    idle = parser.add_mutually_exclusive_group()
    idle.add_argument("--idle-clips", action="store_true", help="Train Idle from a dedicated Idle folder")
    idle.add_argument("--rest-segments", type=Path, help="Reviewed neutral frame spans by source hash")
    parser.add_argument("--extra-dim", type=Path, help="Another dim replay folder for training only")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--new-split", action="store_true", help="Create a fresh --manifest for new data")
    parser.add_argument("--output", type=Path, default=Path("retrained.npz"))
    parser.add_argument("--seed", type=int, default=42)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--full", action="store_true", help="Require all 20 gesture folders")
    modes.add_argument("--partial", action="store_true",
                       help="Fit 19 gestures when dizzy recordings are unavailable. Requires the original model for live use.")
    args = parser.parse_args()
    args.labels = LABELS
    if (args.rest_segments or args.idle_clips) and not (args.full or args.partial):
        parser.error("Training Idle requires --full or --partial")
    if args.full or args.partial:
        from full_model import ALL_SIGNS, PARTIAL_SIGNS, DIZZY
        if args.partial and any((args.data / DIZZY).rglob("*.npy")):
            parser.error("Dizziness data found. Use --full with a matching split.")
        args.labels = PARTIAL_SIGNS if args.partial else ALL_SIGNS
        if args.rest_segments or args.idle_clips:
            args.labels = ("Idle", *args.labels)
        print("Training", len(args.labels), "classes", args.labels)
    if args.new_split:
        folders = args.labels[1:] if args.rest_segments else args.labels
        make_manifest(args.data, args.manifest, args.seed, folders)
    fit(args)


if __name__ == "__main__":
    main()
