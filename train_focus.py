"""Fit the gesture transformer from scratch. The test fold never enters model fitting."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from focus_data import MANIFEST, make_manifest, records
from focus_model import LABELS, LENGTH, build_network, encode
from gesture_data import augment_sequence, normalize_landmarks, read_clip


def samples(raw, half_rate, train, rng):
    centered = np.stack([normalize_landmarks(x) for x in raw])
    # Dark replays have already been sampled every other frame.
    base_step = 1 if half_rate else 2
    for j in range(16 if train else 5):
        step = base_step * (rng.uniform(.48, 1.35) if train else 1)
        span = min(len(raw) - 1, (LENGTH - 1) * step)
        pos = (j + rng.random()) / 16 if train else j / 4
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
            if np.mean(down) > .6:
                continue
            seq = augment_sequence(seq, rng)
            if rng.random() < .22:
                seq[:, 132:] = 0
        yield seq


def datasets(data, dim, manifest, seed, labels=LABELS):
    rng = np.random.default_rng(seed)
    rows = {"train": [], "val": []}
    count = Counter()
    for relative, label, split in records(data, manifest, labels):
        if split not in rows or label not in labels:
            continue
        for path, half_rate in [(data / relative, False), (dim / relative if dim else None, True)]:
            if path is None or not path.exists():
                continue
            count[split, "dim" if half_rate else "clean"] += 1
            for seq in samples(read_clip(path), half_rate, split == "train", rng):
                rows[split].append((seq, labels.index(label)))
    print("Recordings by source", count, flush=True)
    for split, pairs in rows.items():
        x, y = zip(*pairs)
        if set(y) != set(range(len(labels))):
            raise ValueError(f"Missing usable gesture or negative examples in {split}")
        yield encode(np.stack(x)), np.array(y, dtype=np.int32)


def fit(args):
    import keras
    keras.utils.set_random_seed(args.seed)
    labels = args.labels
    (x, y), (vx, vy) = datasets(args.data, args.dim, args.manifest, args.seed, labels)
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
                        length=LENGTH, format=1, **{f"w{i}": v for i, v in enumerate(model.get_weights())})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Raw .npy files by class")
    parser.add_argument("--dim", type=Path, help="Parallel folder of dim replays, same relative names")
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
    if args.full or args.partial:
        from full_model import ALL_SIGNS, PARTIAL_SIGNS, DIZZY
        if args.partial and any((args.data / DIZZY).rglob("*.npy")):
            parser.error("Dizziness data found. Use --full with a matching split.")
        args.labels = PARTIAL_SIGNS if args.partial else ALL_SIGNS
        print("Training", len(args.labels), "gestures", args.labels)
    if args.new_split:
        make_manifest(args.data, args.manifest, args.seed, args.labels)
    fit(args)


if __name__ == "__main__":
    main()
