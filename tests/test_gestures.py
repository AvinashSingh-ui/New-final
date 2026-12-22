"""Run with python -m unittest discover -s tests -v."""
import tempfile
import unittest
from zipfile import is_zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from gesture_data import (ROOT, audit_clips, augment_sequence, extract_landmarks, inventory,
                          make_dataset, mirror_sequence, normalize_landmarks, read_classes,
                          read_clip, split_clips, windows)
from gesture_stream import GestureStream, hand_near_head
from low_light import compute_gamma, estimate_luma


def pose(wrist_y=.78):
    row = np.zeros(258, np.float32)
    points = row[:132].reshape(33, 4)
    for k, x, y in ((0, .5, .2), (11, .7, .35), (12, .3, .35),
                    (13, .7, .58), (14, .3, .58), (15, .7, wrist_y),
                    (16, .3, wrist_y), (23, .6, .72), (24, .4, .72)):
        points[k] = (x, y, 0, .99)
    return row


class DecisionTests(unittest.TestCase):
    def setUp(self):
        self.stream = GestureStream(["Idle", "I_have_Fever", "Cough"], 30)
        self.up = pose(.2)

    def feed(self, frame, scores=(.01, .98, .01), n=35):
        for _ in range(n):
            result = self.stream.observe(frame)
            if result is None:
                result = self.stream.classify(scores)
        return result

    def test_lowering_arms_clears_confident_sign_and_restores_idle(self):
        self.assertEqual(self.feed(self.up).label, "I_have_Fever")
        self.assertFalse(self.feed(pose(), n=1).label)
        self.assertEqual(self.feed(pose(), n=5).label, "Idle")
        self.assertIsNone(self.stream.average)
        self.assertEqual(len(self.stream.sequence), 0)
        self.assertEqual(self.feed(self.up, (.02, .01, .97)).label, "Cough")

    def test_no_person_and_missing_wrists_do_not_become_symptoms(self):
        self.feed(self.up)
        self.assertIn("No person", self.feed(np.zeros(258)).state)
        self.assertFalse(self.stream.sequence)
        self.assertIsNone(self.stream.average)
        row = pose(.55)
        row[63] = row[67] = 0
        self.assertEqual(self.feed(row).state, "Hands not tracked")

    def test_model_idle_is_visible(self):
        self.assertEqual(self.feed(self.up, (.94, .03, .03)).state, "Idle")

    def test_unclear_is_distinct_from_idle(self):
        for p in ((.02, .56, .42), (.31, .35, .34), (.13, .32, .55)):
            result = self.feed(self.up, p)
            self.assertIn("Unclear", result.state)
            self.assertFalse(result.label)

    def test_stable_and_switch(self):
        self.assertFalse(self.feed(self.up, n=31).label)
        self.assertEqual(self.feed(self.up, n=1).label, "I_have_Fever")
        self.assertFalse(self.feed(self.up, (.01, .01, .98), n=1).label)
        self.assertFalse(self.stream.classify([1, np.nan, 0]).label)

    def test_static_sign_stays_active(self):
        self.assertEqual(self.feed(self.up, n=100).label, "I_have_Fever")
        self.assertFalse(self.feed(pose(.57)).label)

    def test_calibrated_desk_rest(self):
        desk = pose(.60)
        self.assertFalse(self.stream.calibrate([self.up] * 30))
        self.assertFalse(self.stream.calibrate([np.zeros(258)] * 30))
        self.assertTrue(self.stream.calibrate([desk] * 30))
        self.assertEqual(self.feed(desk).label, "Idle")
        self.assertEqual(self.feed(self.up).label, "I_have_Fever")

    def test_tracking_resets_before_new_gesture(self):
        self.feed(self.up)
        self.feed(np.zeros(258), n=1)
        self.assertIn("Buffering", self.feed(self.up, n=29).state)

    def test_dim_light_shoulder_visibility_and_brief_hand_drop(self):
        dim = pose(.2)
        dim[:132].reshape(33, 4)[11:13, 3] = 0.40
        self.assertEqual(self.feed(dim).label, "I_have_Fever")
        drop = pose(.55)
        drop[:132].reshape(33, 4)[15:17, 3] = 0.1
        self.assertIn("Tracking hands", self.feed(drop, n=2).state)
        self.assertEqual(len(self.stream.sequence), 30)
        self.assertEqual(self.feed(dim, n=1).state, "Checking gesture")
        self.assertEqual(self.feed(dim, n=2).label, "I_have_Fever")
        self.assertEqual(self.feed(drop, n=3).state, "Hands not tracked")
        self.assertEqual(len(self.stream.sequence), 0)

    def test_seated_invisible_hips_do_not_swallow_gesture(self):
        seated = pose(.78)
        seated[:132].reshape(33, 4)[23:25, 3] = 0.05
        self.assertEqual(self.feed(seated, (.01, .01, .98)).label, "Cough")

    def test_moving_low_gesture_is_not_swallowed_as_idle(self):
        low_a = pose(.78)
        low_b = pose(.78)
        low_b[:132].reshape(33, 4)[15:17, 1] += 0.05
        result = None
        for i in range(40):
            frame = low_a if i % 2 == 0 else low_b
            result = self.stream.observe(frame)
            if result is None:
                result = self.stream.classify((.01, .01, .98))
        self.assertEqual(result.label, "Cough")

    def test_hand_near_head_fallback_and_zero_mask(self):
        self.assertFalse(hand_near_head(normalize_landmarks(pose(.78))))
        low_vis_wrist = pose(.40)
        low_vis_wrist[:132].reshape(33, 4)[15:17, 3] = 0.35
        self.assertTrue(hand_near_head(normalize_landmarks(low_vis_wrist)))
        pose_finger = pose(.60)
        pts = pose_finger[:132].reshape(33, 4)
        pts[15:17, 3] = 0.0
        pts[19] = (0.65, 0.25, 0.0, 0.40)
        self.assertTrue(hand_near_head(normalize_landmarks(pose_finger)))
        seated_up = pose(.20)
        seated_up[:132].reshape(33, 4)[23:25, 3] = 0.05
        self.assertTrue(hand_near_head(normalize_landmarks(seated_up)))

    def test_unclear_reasons_and_calibration_drop_tolerance(self):
        self.assertIn("low confidence", self.feed(self.up, (.31, .35, .34)).state)
        self.assertIn("close match", self.feed(self.up, (.02, .56, .42)).state)
        self.assertIn("raise hand near head", self.feed(pose(.60), (.01, .98, .01)).state)
        desk = pose(.60)
        self.assertTrue(self.stream.calibrate([desk] * 28 + [np.zeros(258)] * 2))
        self.assertFalse(self.stream.calibrate([desk] * 20 + [np.zeros(258)] * 10))


class LowLightTests(unittest.TestCase):
    def test_gamma_and_luma_bounds(self):
        self.assertEqual(compute_gamma(140.0), 1.0)
        self.assertEqual(compute_gamma(0.0), 1.0)
        self.assertEqual(compute_gamma(float("nan")), 1.0)
        self.assertEqual(compute_gamma(10.0), 0.42)
        gamma_40 = compute_gamma(40.0)
        self.assertGreaterEqual(gamma_40, 0.42)
        self.assertLess(gamma_40, 0.7)
        dark = np.full((48, 64, 3), 20, dtype=np.uint8)
        self.assertAlmostEqual(estimate_luma(dark), 20.0, places=3)
        self.assertEqual(estimate_luma(None), 0.0)


class DatasetTests(unittest.TestCase):
    def test_normalization_and_padding(self):
        row = pose()
        raw = np.stack([row] * 8)
        batch = windows(raw, 30)
        self.assertEqual(batch.shape, (1, 30, 258))
        np.testing.assert_array_equal(batch[0, -1], normalize_landmarks(row))
        self.assertFalse(batch[0, :, 132:].any())
        np.testing.assert_array_equal(raw[0], pose())

    def test_missing_landmarks(self):
        empty = SimpleNamespace(pose_landmarks=None, left_hand_landmarks=None,
                                right_hand_landmarks=None)
        np.testing.assert_array_equal(extract_landmarks(empty), np.zeros(258))

    def test_mirror_preserves_both_hands_and_visibility(self):
        seq = np.stack([normalize_landmarks(pose())] * 12)
        seq[:, 132:135] = (.4, .5, .6)
        seq[:, 195:198] = (-.2, .1, .3)
        flip = mirror_sequence(seq)
        np.testing.assert_allclose(flip[0, 132:135], [.2, .1, .3])
        np.testing.assert_allclose(flip[0, 195:198], [-.4, .5, .6])
        np.testing.assert_array_equal(mirror_sequence(flip), seq)
        aug = augment_sequence(seq, np.random.default_rng(5))
        self.assertTrue(np.all((aug[:, 3:132:4] >= 0) & (aug[:, 3:132:4] <= 1)))
        self.assertFalse(np.array_equal(aug[:, :3], seq[:, :3]))

    def test_source_split_and_real_idle_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = np.random.default_rng(42)
            for name in ("Idle", "A"):
                (root / name).mkdir()
                for i in range(4):
                    np.save(root / name / f"{i}.npy", rng.random((30, 258)))
            files = inventory(root, ["Idle", "A"])
            train, val = split_clips(files)
            for name in files:
                self.assertFalse(set(train[name]) & set(val[name]))
            _, train_y = make_dataset(train, 30, True, 10)
            x, val_y = make_dataset(val, 30)
            self.assertEqual(len(train_y), 20)
            self.assertEqual(list(val_y), [0, 1])
            np.testing.assert_array_equal(x[0], windows(read_clip(val["Idle"][0]), 30)[0])
            files["Idle"] = []
            with self.assertRaisesRegex(ValueError, "Idle"):
                split_clips(files)

    def test_duplicate_cross_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "example.npy"
            np.save(path, np.stack([pose()] * 30))
            files = {"Idle": [path], "A": [path]}
            self.assertEqual(audit_clips(files)[0][0], "identical")
            with self.assertRaisesRegex(ValueError, "conflicting"):
                split_clips(files)

    def test_partial_data_keeps_original_indices(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "B").mkdir()
            np.save(Path(tmp) / "B" / "one.npy", np.stack([pose()] * 32))
            _, y = make_dataset(inventory(tmp, ["Idle", "A", "B"]), 30)
            self.assertEqual(list(y), [2, 2])


class PublishedModelTest(unittest.TestCase):
    @unittest.skipUnless(any(is_zipfile(ROOT / name) for name in
                             ("gesture_model_best.keras", "gesture_model.keras")),
                         "Run git lfs pull for legacy weights")
    def test_published_bundle(self):
        from gesture_model import load_bundle
        model, labels, scaler = load_bundle(ROOT)
        self.assertEqual(labels, read_classes())
        self.assertEqual(labels[0], "Idle")
        self.assertEqual(len(labels), 21)
        self.assertEqual(model.input_shape, (None, 30, 258))
        seq = scaler.transform(windows(np.stack([pose()] * 30), 30)[0])
        probs = model(seq[None], training=False).numpy()[0]
        self.assertEqual(probs.shape, (21,))
        self.assertAlmostEqual(probs.sum(), 1., places=5)


if __name__ == "__main__":
    unittest.main()
