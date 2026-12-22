"""Shared preprocessing. Files are raw (frames, 258) MediaPipe sequences."""
from collections import defaultdict
from pathlib import Path
import hashlib
import re

import numpy as np

FEATURES = 258
ROOT = Path(__file__).resolve().parent


def read_classes(path=ROOT / "classes.txt"):
    labels = Path(path).read_text(encoding="utf-8-sig").splitlines()
    if (len(labels) < 2 or labels[0] != "Idle" or len(set(labels)) != len(labels)
            or any(not s.strip() or s != s.strip() for s in labels)):
        raise ValueError("Expected unique labels with Idle at index 0 followed by gestures.")
    return labels


def extract_landmarks(results):
    def block(landmarks, count, fields):
        if landmarks is None:
            return np.zeros(count * len(fields), dtype=np.float32)
        return np.asarray([[getattr(p, name) for name in fields]
                           for p in landmarks.landmark], dtype=np.float32).ravel()
    xyz = ("x", "y", "z")
    return np.concatenate((block(results.pose_landmarks, 33, xyz + ("visibility",)),
                           block(results.left_hand_landmarks, 21, xyz),
                           block(results.right_hand_landmarks, 21, xyz)))


def normalize_landmarks(landmarks):
    """Center live and offline landmarks identically, retaining missing points as zeros."""
    frame = np.array(landmarks, dtype=np.float32, copy=True)
    pose = frame[:132].reshape(33, 4)
    if np.any(pose[11, :3]) and np.any(pose[12, :3]):
        center = (pose[11, :3] + pose[12, :3]) / 2
    else:
        center = pose[0, :3].copy()
    for points in (pose, frame[132:].reshape(42, 3)):
        active = np.any(points[:, :2] != 0, axis=1)
        points[active, :3] -= center
    return frame


def read_clip(path):
    raw = np.load(path, allow_pickle=False).astype(np.float32)
    if raw.ndim != 2 or not len(raw) or raw.shape[1] != FEATURES or not np.isfinite(raw).all():
        raise ValueError(f"Invalid keypoints in {path}. Expected finite nonempty (frames, 258).")
    return raw


def windows(raw, length, stride=2):
    data = np.stack([normalize_landmarks(row) for row in raw])
    if len(data) < length:
        data = np.pad(data, ((0, length - len(data)), (0, 0)), mode="edge")
    return np.lib.stride_tricks.sliding_window_view(data, length, axis=0)[::stride].swapaxes(1, 2)


def mirror_sequence(seq):
    """Coordinates have already been centered. Copy both hands before swapping."""
    result = seq.astype(np.float32, copy=True)
    pose = result[:, :132].reshape(-1, 33, 4)
    pose[:, :, 0] *= -1
    pose[:] = pose[:, [0, 4, 5, 6, 1, 2, 3, 8, 7, 10, 9, 12, 11, 14, 13, 16,
                       15, 18, 17, 20, 19, 22, 21, 24, 23, 26, 25, 28, 27, 30, 29, 32, 31]]
    hands = result[:, 132:].reshape(-1, 2, 21, 3)
    hands[:] = hands[:, ::-1].copy()
    hands[:, :, :, 0] *= -1
    return result


def augment_sequence(seq, rng):
    out = mirror_sequence(seq) if rng.random() < .5 else seq.copy()
    shift = rng.integers(0, min(5, len(out)))
    if shift:
        out = np.pad(out[shift:], ((0, shift), (0, 0)), mode="edge")
    scale = rng.uniform(.92, 1.08)
    for xyz in (out[:, :132].reshape(len(out), 33, 4)[:, :, :3],
                out[:, 132:].reshape(len(out), 42, 3)):
        active = np.any(xyz != 0, axis=2)
        if active.any():
            xyz[active] = xyz[active] * scale + rng.normal(0, .005, (int(active.sum()), 3))
    # Simulate brief dim-light hand tracking dropouts on future retrains.
    if len(out) >= 6 and rng.random() < .2:
        hand_slice = slice(132, 195) if rng.random() < .5 else slice(195, 258)
        drop_len = int(rng.integers(1, min(6, len(out) // 3 + 1)))
        start = int(rng.integers(0, len(out) - drop_len + 1))
        out[start:start + drop_len, hand_slice] = 0.0
    return out


def inventory(root, classes):
    """Keep the model's label indices even with partial replay data."""
    root = Path(root)
    files = {name: sorted((root / name).rglob("*.npy")) for name in classes}
    if not any(files.values()):
        raise ValueError(f"No matching class folders containing .npy files found in {root}.")
    return files


def audit_clips(files):
    """Find identical clips and near-matching wrist/arm trajectories of equal length."""
    seen, issues = defaultdict(list), []
    for label, paths in files.items():
        for path in paths:
            x = read_clip(path)
            pose = x[:, :132].reshape(-1, 33, 4)[:, [0, 11, 12, 13, 14, 15, 16, 23, 24], :2]
            digest = hashlib.sha256(x.tobytes()).digest()
            for other_label, other, other_pose, other_digest in seen[len(x)]:
                if digest == other_digest:
                    kind = "identical"
                elif (np.any(pose) and np.mean(np.abs(pose - other_pose)) < .012
                      and np.median(np.abs(pose - other_pose)) < .006):
                    kind = "similar pose"
                else:
                    continue
                issues.append((kind, other_label, other, label, path))
            seen[len(x)].append((label, path, pose, digest))
    return issues


def split_clips(files, seed=42):
    """Split by original recording before making windows, scaling or augmenting."""
    rng = np.random.default_rng(seed)
    train, val = {}, {}
    # Keep the original when a Windows " - Copy" file sorts ahead of it.
    unique = {}
    for name, paths in files.items():
        unique[name] = []
        for path in paths:
            original = re.sub(r" - Copy(?: \(\d+\))?$", "", path.stem)
            if original == path.stem or path.with_name(original + path.suffix) not in paths:
                unique[name].append(path)
    copies = set()
    for kind, first_label, first, second_label, second in audit_clips(unique):
        if first_label != second_label:
            raise ValueError(f"Review {kind} recordings with conflicting labels: {first} and {second}")
        if kind == "identical" or first_label != "Idle":
            copies.add(second)
    for name, paths in unique.items():
        clips = [p for p in paths if p not in copies]
        if len(clips) < 2:
            raise ValueError(f"{name} needs at least 2 distinct recordings for training and validation.")
        rng.shuffle(clips)
        count = max(1, round(len(clips) * .2))
        val[name], train[name] = clips[:count], clips[count:]
    return train, val


def make_dataset(files, length, augment=False, min_count=40):
    rng = np.random.default_rng(42)
    batch, labels = [], []
    for i, paths in enumerate(files.values()):
        examples = [seq for path in paths for seq in windows(read_clip(path), length)]
        if augment:
            originals = len(examples)
            for j in range(originals, min_count):
                examples.append(augment_sequence(examples[j % originals], rng))
        batch.extend(examples)
        labels.extend([i] * len(examples))
    return np.stack(batch), np.array(labels, dtype=np.int32)
