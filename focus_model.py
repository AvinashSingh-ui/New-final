"""Portable temporal classifier. Focus 10 reserves its last output for rejection."""

import numpy as np

from gesture_data import ROOT, mirror_sequence

LABELS = ("I_Need_rest", "Suffering_with_Cough", "I_have_Fever",
          "Suffering_with_Stomach_pain", "I_have_Chest_Pain", "I_have_Shoulder_pain",
          "I_have_Throat_Infection", "I_have_tingling_hands", "Suffering_with_Arm_pain",
          "I_have_headche", "Other")
LENGTH = 22
STRICT_CONFIG = dict(threshold=.70, margin=.30, stable=5)
MODEL_FILE = ROOT / "focus10.npz"


def encode(centered, contact=False):
    """Encode a batch of shoulder-centered sequences, keeping missing-hand masks.

    MediaPipe reports x and y as fractions of different image dimensions.
    Measure x in shoulder spans and y in torso lengths so portrait clips and
    widescreen webcams have similar body coordinates. Fall back to the pose
    fingertips when detailed hand tracking drops out.
    """
    batch, steps = centered.shape[:2]
    flat = centered.reshape(-1, 258)
    p = flat[:, :132].reshape(-1, 33, 4)
    h = flat[:, 132:].reshape(-1, 2, 21, 3)
    width = np.abs(p[:, 11, 0] - p[:, 12, 0]).clip(.055, 1.5)
    height = p[:, 23:25, 1].mean(axis=1)
    height = np.where(height > .05, height, np.maximum(-2.4 * p[:, 0, 1], .1))
    scale = np.stack([width, height], axis=-1)[:, None, :]
    xy = p[:, :, :2] / scale
    head = xy[:, [0, 7, 8, 9, 10]]
    elbows, wrists = xy[:, 13:15], xy[:, 15:17]
    pose_tip = xy[:, 17:23].reshape(-1, 3, 2, 2).mean(1)
    detected = np.any(h != 0, axis=(2, 3))
    hand_xy = h[:, :, :, :2] / scale[:, :, None, :]
    tips = hand_xy[:, :, [4, 8, 12, 16, 20]]
    end = np.where(detected[..., None], tips.mean(2), pose_tip)
    palm = np.where(detected[..., None], hand_xy[:, :, [0, 5, 9, 13, 17]].mean(2),
                    .5 * (wrists + pose_tip))
    depth = (p[:, 13:17, 2] - np.tile(p[:, 11:13, 2], (1, 2))) / width[:, None]
    # Contact distances to head, shoulders, elbows and the opposite hand.
    targets = np.concatenate([head[:, :3], xy[:, 11:13], elbows], axis=1)
    dist = np.linalg.norm(end[:, :, None] - targets[:, None], axis=-1)
    relative = tips - palm[:, :, None]
    shape = np.where(detected[:, :, None, None], relative, 0)
    parts = [head, xy[:, 11:13, 1], elbows, wrists, end, palm, depth, dist,
             end[:, 0] - end[:, 1], shape, detected.astype(np.float32)]
    if contact:
        # The shared hand-opening motion can follow either headache or ear pain.
        # Keep signed height relative to the eyes as well as lateral displacement.
        eyes, ears = xy[:, [2, 5]], xy[:, [7, 8]]
        index = np.where(detected[..., None], hand_xy[:, :, 8], pose_tip)
        forehead = eyes.mean(1, keepdims=True) - np.array([0, .1], np.float32)
        for point in (index, end, wrists):
            for target in (eyes, ears, forehead):
                delta = point[:, :, None] - target[:, None]
                dist = np.linalg.norm(delta, axis=-1)
                near = dist.argmin(axis=-1)
                closest = np.take_along_axis(delta, near[..., None, None], axis=2)[:, :, 0]
                parts.extend([np.abs(closest[..., 0]), closest[..., 1], dist.min(-1)])
    v = np.concatenate([a.reshape(len(p), -1) for a in parts], axis=1)
    return v.reshape(batch, steps, -1).clip(-3, 3).astype(np.float32)


def build_network(features, outputs=len(LABELS)):
    import keras
    from keras import layers as L
    x = inp = keras.Input((LENGTH, features))
    x = L.Conv1D(48, 3, padding="same", activation="gelu")(x)
    x = L.LayerNormalization()(x)
    x = L.SpatialDropout1D(.12)(x)
    att = L.MultiHeadAttention(3, 16, dropout=.1)(x, x)
    x = L.LayerNormalization()(L.Add()([x, att]))
    ff = L.Dense(72, activation="gelu")(x)
    ff = L.Dropout(.2)(ff)
    x = L.LayerNormalization()(L.Add()([x, L.Dense(48)(ff)]))
    x = L.Concatenate()([L.GlobalAveragePooling1D()(x), L.GlobalMaxPooling1D()(x)])
    x = L.Dense(48, activation="gelu")(x)
    x = L.Dropout(.25)(x)
    return keras.Model(inp, L.Dense(outputs, activation="softmax")(x))


class FocusModel:
    def __init__(self, path=MODEL_FILE, labels=LABELS):
        import tensorflow as tf
        self.labels = tuple(labels)
        self.length = LENGTH
        with np.load(path, allow_pickle=False) as archive:
            self.contact = int(archive["format"]) == 2
            if (tuple(archive["labels"]) != self.labels or int(archive["length"]) != LENGTH
                    or int(archive["format"]) not in (1, 2)):
                raise ValueError("Incompatible checkpoint or label order")
            self.mean, self.std = archive["mean"], archive["std"]
            size = 124 if self.contact else 70
            if (self.mean.shape != (size,) or self.std.shape != (size,)
                    or not np.isfinite(self.mean).all() or not np.isfinite(self.std).all()
                    or np.any(self.std <= 0)):
                raise ValueError("Invalid normalization in checkpoint")
            self.model = build_network(len(self.mean), len(self.labels))
            self.model.set_weights([archive[f"w{i}"] for i in range(len(self.model.weights))])
        self.infer = tf.function(lambda x: self.model(x, training=False),
                                 input_signature=[tf.TensorSpec((None, LENGTH, len(self.mean)), tf.float32)])

    def predict(self, centered):
        # Average the two handedness views in one pass, even for a single live window.
        if centered.ndim != 3 or centered.shape[1:] != (LENGTH, 258):
            raise ValueError(f"Expected a batch of {LENGTH} centered frames")
        flipped = mirror_sequence(centered.reshape(-1, 258)).reshape(centered.shape)
        both = np.concatenate((centered, flipped))
        values = ((encode(both, self.contact) - self.mean) / self.std).clip(-5, 5)
        original, mirrored = np.split(self.infer(values).numpy(), 2)
        return .5 * (original + mirrored)
