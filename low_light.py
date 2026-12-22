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


def camera_size(frame):
    """Use the same resolution limit during video replay and live inference."""
    import cv2
    scale = 640 / max(frame.shape[:2])
    if scale >= 1:
        return frame
    return cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


class LowLightEnhancer:
    """Use edge-preserving enhancement when dim, metering the signer in backlight."""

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

        self.reset()

    def reset(self):
        self.level = None
        self.too_dark = False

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

    def enhance(self, frame_bgr, enabled=True):
        """Return (processed_frame, was_enhanced, estimated_luma)."""
        cv2 = self._cv2
        # Limit the influence of bright walls and windows behind the signer.
        h, w = frame_bgr.shape[:2]
        center = frame_bgr[h//7:h - h//7, w//4:w - w//4]
        global_luma = estimate_luma(frame_bgr)
        local = estimate_luma(center)
        # Ignore small center/background differences in uniformly dim rooms.
        backlight = np.clip((global_luma - local - 15.) / 35., 0., 1.)
        luma = float(global_luma + .85 * backlight * (local - global_luma))
        self.too_dark = local < 8 or global_luma < 6
        if self.too_dark or not enabled:
            self.level = None
            return frame_bgr, False, luma
        if not backlight or self.level is None or abs(luma - self.level) > 32:
            self.level = luma
        else:
            self.level = .8 * self.level + .2 * luma
        gamma = compute_gamma(self.level, self.dark_threshold, self.target_luma, self.min_gamma)
        if gamma >= .96:
            return frame_bgr, False, luma
        # Bilateral filtering preserves finger boundaries better than spatial blurring.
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
