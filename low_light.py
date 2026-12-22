"""Adaptive low-light enhancement for MediaPipe Holistic webcam and video frames."""
import math

import numpy as np

DARK_THRESHOLD = 105.0
TARGET_LUMA = 112.0
MIN_LUMA = 3.0
MIN_GAMMA = 0.42
DENOISE_THRESHOLD = 65.0


def compute_gamma(luma, dark_threshold=DARK_THRESHOLD, target_luma=TARGET_LUMA,
                  min_gamma=MIN_GAMMA, min_luma=MIN_LUMA):
    """Return a gamma <= 1.0 to brighten dark frames, or 1.0 to leave them untouched."""
    value = float(luma)
    if not math.isfinite(value) or value < min_luma or value >= dark_threshold:
        return 1.0
    safe_target = max(dark_threshold, target_luma)
    gamma = math.log(safe_target / 255.0) / math.log(value / 255.0)
    return float(max(min_gamma, min(1.0, gamma)))


def estimate_luma(frame_bgr):
    """Fast Rec.601 luminance estimate on a strided subsample."""
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[2] < 3 or frame_bgr.size == 0:
        return 0.0
    sample = frame_bgr[::4, ::4, :3].astype(np.float32)
    return float((0.114 * sample[:, :, 0] + 0.587 * sample[:, :, 1] + 0.299 * sample[:, :, 2]).mean())


class LowLightEnhancer:
    """Applies gamma + mild denoising + LAB CLAHE only when a frame is genuinely dim."""

    def __init__(self, dark_threshold=DARK_THRESHOLD, target_luma=TARGET_LUMA,
                 min_gamma=MIN_GAMMA, denoise_threshold=DENOISE_THRESHOLD):
        import cv2
        self._cv2 = cv2
        self.dark_threshold = float(dark_threshold)
        self.target_luma = float(target_luma)
        self.min_gamma = float(min_gamma)
        self.denoise_threshold = float(denoise_threshold)
        self._cached_gamma = None
        self._cached_lut = None
        self._clahe_mild = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
        self._clahe_strong = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))

    def _gamma_lut(self, gamma):
        rounded = round(gamma, 2)
        if self._cached_gamma != rounded:
            table = np.array(
                [min(255, int(round(((i / 255.0) ** rounded) * 255.0))) for i in range(256)],
                dtype=np.uint8,
            )
            self._cached_gamma = rounded
            self._cached_lut = table
        return self._cached_lut

    def enhance(self, frame_bgr):
        """Return (processed_frame, was_enhanced, estimated_luma)."""
        luma = estimate_luma(frame_bgr)
        gamma = compute_gamma(luma, self.dark_threshold, self.target_luma, self.min_gamma)
        if gamma >= 0.96:
            return frame_bgr, False, luma
        cv2 = self._cv2
        brightened = cv2.LUT(frame_bgr, self._gamma_lut(gamma))
        lab = cv2.cvtColor(brightened, cv2.COLOR_BGR2LAB)
        lightness, a_chan, b_chan = cv2.split(lab)
        if luma < self.denoise_threshold:
            lightness = cv2.bilateralFilter(lightness, d=5, sigmaColor=25, sigmaSpace=25)
            lightness = self._clahe_strong.apply(lightness)
        else:
            lightness = self._clahe_mild.apply(lightness)
        merged = cv2.merge((lightness, a_chan, b_chan))
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR), True, luma
