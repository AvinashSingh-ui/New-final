"""Regression checks for low light, rejection, stream replay and the shipped weights."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from evaluate_focus import replay
from focus_data import ranked, records
from focus_model import FocusModel, LABELS, LENGTH, MODEL_FILE, STRICT_CONFIG, encode
from gesture_data import mirror_sequence, normalize_landmarks
from gesture_stream import GestureStream
from low_light import LowLightEnhancer, camera_size, estimate_luma


def raised_arm():
    raw = np.zeros(258, dtype=np.float32)
    pose = raw[:132].reshape(33, 4)
    for i, x, y in [(0, .5, .21), (11, .68, .39), (12, .32, .39),
                    (13, .75, .55), (14, .29, .63), (15, .56, .27),
                    (16, .26, .78), (23, .58, .83), (24, .42, .83)]:
        pose[i] = x, y, .1, .99
    return raw


class LightTests(unittest.TestCase):
    def test_dark_center_bright_sides(self):
        image = np.full((180, 320, 3), 212, dtype=np.uint8)
        image[:, 80:240] = 29
        self.assertGreater(estimate_luma(image), 105)
        out, boosted, level = LowLightEnhancer().enhance(image)
        self.assertLess(level, 105)
        self.assertTrue(boosted)
        self.assertGreater(estimate_luma(out[:, 80:240]), 29)
        self.assertEqual(out.shape, image.shape)

    def test_blackout_and_recovery(self):
        f = LowLightEnhancer()
        bright = np.full((50, 80, 3), 164, dtype=np.uint8)
        black = np.zeros_like(bright)
        dim = np.full_like(bright, 34)
        self.assertTrue(f.enhance(dim)[1])
        for enabled in (True, False):
            self.assertFalse(f.enhance(black, enabled=enabled)[1])
            self.assertTrue(f.too_dark)
            self.assertIsNone(f.level)
        self.assertIs(f.enhance(bright)[0], bright)
        self.assertFalse(f.too_dark)
        self.assertIs(f.enhance(dim, enabled=False)[0], dim)

    def test_camera_size_keeps_aspect_ratio(self):
        self.assertEqual(camera_size(np.zeros((720, 1280, 3), np.uint8)).shape, (360, 640, 3))


class FocusTests(unittest.TestCase):
    def test_rejection_does_not_become_a_phrase(self):
        stream = GestureStream(LABELS, LENGTH, **STRICT_CONFIG)
        for _ in range(LENGTH + 10):
            d = stream.observe(raised_arm())
            if d is None:
                d = stream.classify(np.eye(len(LABELS))[-1])
        self.assertTrue(d.state.startswith("Unclear"))
        self.assertEqual(d.label, "")
        self.assertEqual(stream.streak, 0)

    def test_replay_requires_five_consistent_predictions(self):
        n = LENGTH + 4
        raw = np.repeat(raised_arm()[None], n, axis=0)
        clips = [(LABELS[0], raw[:-1]), (LABELS[0], raw), ("Other", raw)]
        probs = np.eye(len(LABELS))[[0] * 9 + [-1] * 5]
        counts, mistakes = replay(clips, probs)
        self.assertFalse(mistakes)
        self.assertEqual(counts[LABELS[0]]["abstain"], 1)
        self.assertEqual(counts[LABELS[0]]["correct"], 1)
        self.assertEqual(counts["Other"]["abstain"], 1)

    def test_scaling_and_missing_hands(self):
        a = normalize_landmarks(raised_arm())
        b = a.copy()
        b[:132].reshape(33, 4)[:, [0, 2]] *= .65
        b[:132].reshape(33, 4)[:, 1] *= 1.22
        encoded = encode(np.stack([a, b])[:, None, :])
        self.assertTrue(np.isfinite(encoded).all())
        np.testing.assert_allclose(encoded[0], encoded[1], atol=1e-5)
        np.testing.assert_array_equal(encoded[:, :, -2:], 0)

    @unittest.skipUnless(MODEL_FILE.is_file(), "Requires the private Focus 10 checkpoint")
    def test_shipped_weights_and_handedness(self):
        model = FocusModel()
        seq = np.stack([normalize_landmarks(raised_arm())] * LENGTH)
        x = np.stack([seq, mirror_sequence(seq)])
        probs = model.predict(x)
        self.assertEqual(probs.shape, (2, 11))
        np.testing.assert_allclose(probs.sum(1), 1, atol=1e-5)
        np.testing.assert_allclose(probs[0], probs[1], atol=1e-5)

    def test_recording_split_fails_closed_on_changed_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / LABELS[0]
            folder.mkdir()
            np.save(folder / "clip.npy", raised_arm()[None])
            signature, _ = ranked(folder.glob("*.npy"))
            plan = root / "split.json"
            plan.write_text(json.dumps({LABELS[0]: dict(signature=signature, split=["test"])}))
            self.assertEqual(list(records(root, plan))[0][-1], "test")
            np.save(folder / "another.npy", raised_arm()[None])
            with self.assertRaisesRegex(ValueError, "Recordings changed"):
                list(records(root, plan))


if __name__ == "__main__":
    unittest.main()
