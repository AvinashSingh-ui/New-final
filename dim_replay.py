"""Re-extract videos through the camera pipeline under controlled dimming."""
import argparse
from pathlib import Path
import hashlib

import cv2
import numpy as np

from gesture_data import extract_landmarks
from low_light import LowLightEnhancer, camera_size, compute_gamma, estimate_luma


class TrainingBlur(LowLightEnhancer):
    """Alternate soft webcam processing for training augmentation only."""

    def enhance(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        global_luma = estimate_luma(frame_bgr)
        local = estimate_luma(frame_bgr[h//7:h-h//7, w//4:w-w//4])
        luma = min(global_luma, .85 * local + .15 * global_luma)
        self.too_dark = local < 8 or global_luma < 6
        if self.too_dark:
            self.level = None
            return frame_bgr, False, luma
        if self.level is None or abs(luma - self.level) > 32:
            self.level = luma
        else:
            self.level = .8 * self.level + .2 * luma
        gamma = compute_gamma(self.level)
        if gamma >= .96:
            return frame_bgr, False, luma
        dim = self.level < self.denoise_threshold
        source = cv2.GaussianBlur(frame_bgr, (3, 3), .7) if dim else frame_bgr
        bright = cv2.LUT(source, self._gamma_lut(gamma))
        ycc = cv2.cvtColor(bright, cv2.COLOR_BGR2YCrCb)
        y = ycc[:, :, 0]
        clahe = self._clahe_strong if dim else self._clahe_mild
        strength = min(.8, (1 - gamma) * 1.8)
        ycc[:, :, 0] = cv2.addWeighted(y, 1 - strength, clahe.apply(y), strength, 0)
        return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR), True, luma


def simulate(frame, rng, gain):
    """Approximate reduced exposure, motion blur and sensor noise for a stress test."""
    small = cv2.GaussianBlur(frame, (3, 3), .65)
    noise = rng.normal(0, 3.0, (*frame.shape[:2], 1)).astype(np.float32)
    return np.clip(small.astype(np.float32) * gain + noise, 0, 255).astype(np.uint8)


def extract(path, tracker, enhancer, gain, stride=2, seed=1):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open {path}")
    tracker.reset()
    if enhancer:
        enhancer.reset()
    rng = np.random.default_rng(seed)
    seq, luma, i = [], [], 0
    try:
        while cap.grab():
            i += 1
            if (i - 1) % stride:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                raise ValueError(f"Cannot decode {path}")
            frame = camera_size(frame)
            if gain < 1:
                frame = simulate(frame, rng, gain)
            if enhancer:
                frame, _, level = enhancer.enhance(frame)
                luma.append(level)
                if enhancer.too_dark:
                    seq.append(np.zeros(258, dtype=np.float32))
                    continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            seq.append(extract_landmarks(tracker.process(rgb)))
    finally:
        cap.release()
    if not seq:
        raise ValueError(f"No decodable frames in {path}")
    return np.stack(seq), float(np.mean(luma)) if luma else 0.


def main():
    import mediapipe as mp
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gain", type=float, default=.22, help="1 for original pixels")
    parser.add_argument("--vary-gain", action="store_true",
                        help="Cycle through training gains by recording index (numeric stems)")
    opts = parser.add_mutually_exclusive_group()
    opts.add_argument("--no-boost", action="store_true")
    opts.add_argument("--training-blur", action="store_true", help="Use the alternate training transform")
    args = parser.parse_args()
    if not 0 < args.gain <= 1:
        parser.error("Gain must be in (0, 1].")
    files = sorted(f for f in args.source.glob("*/*") if f.suffix.lower() in {".mp4", ".mov", ".avi"})
    if not files:
        parser.error("Expected videos under one folder per class")
    enhancer = None if args.no_boost else LowLightEnhancer()
    if args.training_blur:
        enhancer = TrainingBlur()
    with mp.solutions.holistic.Holistic(min_detection_confidence=.45, min_tracking_confidence=.35) as tracker:
        for path in files:
            out = (args.output / path.relative_to(args.source)).with_suffix(".npy")
            out.parent.mkdir(parents=True, exist_ok=True)
            seed = int.from_bytes(hashlib.sha256(path.name.encode()).digest()[:4], 'little')
            gain = args.gain
            if args.vary_gain:
                if not path.stem.isdigit():
                    parser.error("--vary-gain needs numbered files")
                gain = (.17, .23, .29, .34)[int(path.stem) % 4]
            seq, level = extract(path, tracker, enhancer, gain, seed=seed)
            np.save(out, seq)
            print(out, len(seq), round(level, 1))


if __name__ == "__main__":
    main()
