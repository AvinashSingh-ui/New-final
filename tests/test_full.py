"""Full-vocabulary coverage and camera fallback regressions."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import is_zipfile

import numpy as np

from focus_data import make_manifest, ranked, records
from focus_model import LABELS, LENGTH
from full_model import (ALL_SIGNS, CLASSES, DIZZY, FULL_CONFIG, FULL_FILE,
                        PARTIAL_SIGNS, FullModel, combine, load_specialist)
from gesture_data import ROOT, normalize_landmarks
from gesture_stream import GestureStream
from test_focus import raised_arm


class FullTests(unittest.TestCase):
    def test_all_twenty_are_reachable_including_dizzy(self):
        self.assertEqual(len(ALL_SIGNS), 20)
        self.assertEqual(set(ALL_SIGNS) - set(PARTIAL_SIGNS), {DIZZY})
        columns = [CLASSES.index(label) for label in PARTIAL_SIGNS]
        original = np.eye(len(CLASSES))
        specialist = np.ones((len(CLASSES), len(columns))) / len(columns)
        specialist[columns] = np.eye(len(columns))
        scores = combine(original, specialist, columns)
        np.testing.assert_allclose(scores, original)
        for i, label in enumerate(CLASSES):
            stream = GestureStream(CLASSES, LENGTH, **FULL_CONFIG)
            for _ in range(LENGTH + FULL_CONFIG["stable"] - 1):
                decision = stream.observe(raised_arm())
                if decision is None:
                    decision = stream.classify(scores[i])
            self.assertEqual(decision.label, label)
            self.assertEqual(decision.state, "Idle" if i == 0 else "Gesture")

    def test_blend_preserves_idle_dizzy_and_total(self):
        rng = np.random.default_rng(42)
        original = rng.dirichlet(np.ones(21), 4)
        specialist = rng.dirichlet(np.ones(19), 4)
        columns = [CLASSES.index(label) for label in PARTIAL_SIGNS]
        scores = combine(original, specialist, columns)
        np.testing.assert_allclose(scores.sum(1), 1.)
        np.testing.assert_array_equal(scores[:, [0, CLASSES.index(DIZZY)]],
                                      original[:, [0, CLASSES.index(DIZZY)]])

    def test_bad_label_order_and_ten_sign_weights_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.npz"
            for labels in (LABELS, PARTIAL_SIGNS[::-1], ALL_SIGNS[::-1], CLASSES[::-1]):
                np.savez(path, labels=labels)
                with self.assertRaisesRegex(ValueError, "Expected 20 signs"):
                    load_specialist(path)

    def test_full_split_requires_dizzy_and_keeps_individual_labels(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            names = set(PARTIAL_SIGNS) - set(LABELS)
            plan = {}
            for name in names:
                folder = root / name
                folder.mkdir()
                np.save(folder / "a.npy", raised_arm()[None])
                digest, _ = ranked(folder.glob("*.npy"))
                plan[name] = {"signature": digest, "split": ["val"]}
            manifest = root / "plan.json"
            with self.assertRaisesRegex(ValueError, DIZZY):
                make_manifest(root, manifest, labels=ALL_SIGNS)
            manifest.write_text(json.dumps(plan))
            self.assertEqual({label for _, label, _ in records(root, manifest, ALL_SIGNS)}, names)

    def test_default_never_silently_selects_focus10(self):
        from webcam_demo import select_model
        args = SimpleNamespace(focus10=False, legacy=False, model_dir=None, weights=None)
        with patch("webcam_demo.FullModel") as load, patch("webcam_demo.FocusModel") as old:
            select_model(args)
            load.assert_called_once_with(FULL_FILE if FULL_FILE.is_file() else None)
            old.assert_not_called()

    @unittest.skipUnless(FULL_FILE.is_file() and is_zipfile(ROOT / "gesture_model_best.keras"),
                         "Requires the runnable package")
    def test_bundled_model_on_real_networks(self):
        model = FullModel(FULL_FILE)
        x = np.tile(normalize_landmarks(raised_arm()), (2, LENGTH, 1))
        prob = model.predict(x)
        self.assertEqual(set(model.labels) - {"Idle"}, set(ALL_SIGNS))
        self.assertEqual(prob.shape, (2, len(model.labels)))
        np.testing.assert_allclose(prob.sum(1), 1., atol=.0001)
        self.assertTrue(np.isfinite(prob).all())


if __name__ == "__main__":
    unittest.main()
