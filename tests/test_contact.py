"""Checks on the new feature encoder, switch logic, rest split and local test UI."""
from collections import Counter
import csv
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from camera_check import CameraCheck, verdict
from focus_model import encode
from full_model import CLASSES, DIZZY, PARTIAL_IDLE, combine
from gesture_data import normalize_landmarks
from gesture_stream import Decision, GestureStream
from rest_data import segments, rest_span
from test_focus import raised_arm
from test_gestures import pose


class ContactTests(unittest.TestCase):
    def test_hand_height_reaches_extended_features_without_hand_landmarks(self):
        a = normalize_landmarks(raised_arm())
        b = a.copy()
        b[15 * 4 + 1] -= .09
        x = encode(np.stack([a, b])[:, None], contact=True)
        self.assertEqual(x.shape, (2, 1, 124))
        self.assertTrue(np.isfinite(x).all())
        self.assertFalse(np.allclose(x[0, :, 70:], x[1, :, 70:]))

    def test_dizzy_column_survives_idle_supplement(self):
        cols = [CLASSES.index(k) for k in PARTIAL_IDLE]
        p = np.eye(21)[[0, CLASSES.index(DIZZY)]]
        new = np.ones((2, 20)) / 20
        out = combine(p, new, cols)
        np.testing.assert_allclose(out.sum(1), 1)
        np.testing.assert_array_equal(out[:, CLASSES.index(DIZZY)], [0, 1])

    def test_no_brief_head_ear_swap_and_sustained_change_works(self):
        st = GestureStream(["I_have_Ear_pain", "I_have_headche"], 22, stable=4)
        for _ in range(25):
            d = st.observe(raised_arm())
            if d is None:
                d = st.classify([1, 0])
        self.assertEqual(d.label, "I_have_Ear_pain")
        for _ in range(7):
            self.assertFalse(st.classify([0, 1]).label)
        for _ in range(5):
            d = st.classify([0, 1])
        self.assertEqual(d.label, "I_have_headche")
        for _ in range(6):
            d = st.observe(pose())
        self.assertEqual(d.state, "Idle")
        self.assertIsNone(st.last_gesture)

    def test_wrist_jitter_does_not_restart_idle(self):
        st = GestureStream(CLASSES, 22)
        for y in [.78, .78, .81, .78, .78, .78]:
            d = st.observe(pose(y))
        self.assertEqual(d.state, "Idle")

    def test_rest_and_active_frames_disjoint_and_same_split(self):
        raw = np.arange(64, dtype=np.float32)
        key = hashlib.sha256(raw.astype("<f4").tobytes()).hexdigest()
        marks = {key: {"start": 25, "stop": 39, "split": "train"}}
        span = rest_span(raw, "train", marks)
        for half in [False, True]:
            parts, neutral = segments(raw[::2] if half else raw, span, half)
            joined = np.concatenate(parts)
            self.assertFalse(np.intersect1d(joined, neutral).size)
            self.assertTrue(np.all((neutral >= 25) & (neutral < 39)))
        with self.assertRaisesRegex(ValueError, "split"):
            rest_span(raw, "test", marks)

    def test_test_mode_cannot_pass_with_no_votes_or_a_tie(self):
        self.assertEqual(verdict(DIZZY, Counter(), "Idle")[1], "unclear")
        self.assertEqual(verdict("Idle", Counter(), "No person")[1], "unclear")
        self.assertEqual(verdict("Idle", Counter(), "Idle")[1], "correct")
        self.assertEqual(verdict("a", Counter(a=1, b=1), "Gesture")[1], "unclear")

    @patch("builtins.print")
    def test_camera_check_csv_reports_actual_votes(self, _print):
        with tempfile.TemporaryDirectory() as folder:
            check = CameraCheck(Path(folder))
            self.assertEqual(set(check.targets), set(CLASSES))
            st = GestureStream(CLASSES, 22)
            for _ in check.targets:
                self.assertTrue(check.start(0))
                for i in range(51):
                    check.update(Decision("Gesture", "I_have_Fever"), 42, i / 10, st)
            self.assertTrue(check.done)
            self.assertEqual(check.correct, 1)
            with check.path.open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 21)
            self.assertEqual(rows[1]["prompt"], DIZZY)
            self.assertEqual(rows[1]["result"], "wrong")
            self.assertEqual(rows[1]["prediction"], "I_have_Fever")


if __name__ == "__main__":
    unittest.main()
