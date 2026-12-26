"""Full vocabulary inference. Keep unsupported classes with their original model."""
import numpy as np

from focus_model import FocusModel, LENGTH
from gesture_data import ROOT, read_classes

DIZZY = "I_feel_dizzy"
CLASSES = tuple(read_classes())
ALL_SIGNS = CLASSES[1:]
PARTIAL_SIGNS = tuple(s for s in ALL_SIGNS if s != DIZZY)
PARTIAL_IDLE = ("Idle", *PARTIAL_SIGNS)
FULL_FILE = ROOT / "gestures.npz"
FULL_CONFIG = dict(threshold=.60, margin=.25, stable=4)


def load_specialist(path):
    with np.load(path, allow_pickle=False) as archive:
        labels = tuple(archive["labels"])
    if labels not in (ALL_SIGNS, PARTIAL_SIGNS, PARTIAL_IDLE, CLASSES):
        raise ValueError("Expected 20 signs or the 19-sign supplement, with matching Idle and class order")
    model = FocusModel(path, labels)
    if "Idle" in labels and not model.contact:
        raise ValueError("Idle checkpoints require format 2")
    return model


def combine(original, specialist, columns, weight=.50):
    """Blend only shared labels, preserving scores outside the trained subset."""
    result = original.copy()
    shared = original[:, columns]
    mass = shared.sum(axis=1, keepdims=True)
    result[:, columns] = (1 - weight) * shared + weight * mass * specialist
    return result


class FullModel:
    def __init__(self, path=None, folder=ROOT, custom=False):
        self.specialist = load_specialist(path) if path is not None else None
        if self.specialist and self.specialist.labels in (ALL_SIGNS, CLASSES):
            self.labels, self.length = self.specialist.labels, LENGTH
            self.mode = "Full 20 + Idle"
            return
        from gesture_model import load_bundle
        import tensorflow as tf
        model, labels, self.scaler = load_bundle(folder)
        if (not custom or self.specialist) and (
                tuple(labels) != CLASSES or len(labels) != 21 or DIZZY not in labels):
            raise ValueError("Expected the original 20 signs and Idle in classes.txt order")
        self.labels = tuple(labels)
        self.length = LENGTH if self.specialist else model.input_shape[1]
        self.mode = f"Legacy {len(self.labels) - 1} + Idle"
        if self.specialist:
            self.mode = "Full 20 + Idle (hybrid)"
            self.columns = [self.labels.index(name) for name in self.specialist.labels]
        # Match the time span of the two models while retaining all 30 legacy positions.
        self.indices = np.rint(np.linspace(0, self.length - 1, model.input_shape[1])).astype(int)
        self.infer = tf.function(lambda x: model(x, training=False),
                                 input_signature=[tf.TensorSpec((None, *model.input_shape[1:]), tf.float32)])

    def predict(self, centered):
        if centered.ndim != 3 or centered.shape[1:] != (self.length, 258):
            raise ValueError(f"Expected a batch of {self.length} centered frames")
        if self.specialist and self.specialist.labels in (ALL_SIGNS, CLASSES):
            return self.specialist.predict(centered)
        x = centered[:, self.indices]
        scaled = self.scaler.transform(x.reshape(-1, 258)).astype(np.float32).reshape(x.shape)
        original = self.infer(scaled).numpy()
        if not self.specialist:
            return original
        return combine(original, self.specialist.predict(centered), self.columns)
