"""Live demo for ten gestures plus Idle, with an optional legacy model."""
import argparse
from datetime import datetime
import os
from pathlib import Path
import time
from zipfile import is_zipfile

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import cv2
import mediapipe as mp
import numpy as np

from gesture_data import ROOT, extract_landmarks
from focus_model import FocusModel, LABELS, LENGTH, MODEL_FILE, STRICT_CONFIG
from gesture_stream import GestureStream, Decision
from low_light import LowLightEnhancer, camera_size

SENSITIVE_CONFIG = (0.45, 0.18, 2)


def get_working_camera(preferred_idx=0):
    indices = [preferred_idx] + [i for i in [0, 1, 2, 3] if i != preferred_idx]
    backends = [(cv2.CAP_DSHOW, "DSHOW"), (cv2.CAP_MSMF, "MSMF"), (cv2.CAP_ANY, "ANY")]
    for idx in indices:
        for backend, backend_name in backends:
            cap = cv2.VideoCapture(idx, backend)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                test_frame = None
                for _ in range(5):
                    ret, frame = cap.read()
                    if ret and frame is not None:
                        test_frame = frame
                        if frame.mean() > 5.0:
                            break
                if test_frame is not None:
                    h, w = test_frame.shape[:2]
                    print(f"[Camera] Initialized camera {idx} ({backend_name}, {w}x{h})")
                    return cap
            cap.release()
    return None


def display_name(name):
    return name.replace("headche", "headache").replace("_", " ")


def draw_ui(frame, decision, debug=False, low_light_active=False,
            low_light_enabled=True, sensitive=False, fps=0.0, luma=None):
    height, width = frame.shape[:2]
    if decision.state == "Gesture":
        title = f"{display_name(decision.label)} ({decision.scores[0][1]:.0%})"
        color = (125, 245, 120)
    else:
        title = "Idle - no gesture" if decision.state == "Idle" else decision.state
        color = (245, 225, 180)
    lines = [(title, color, 0.82, 2)]
    if debug:
        if decision.scores:
            for k, p in decision.scores[:2]:
                lines.append((f"Model {display_name(k)}  {p:.1%}", (200, 200, 200), 0.52, 1))
        status_parts = []
        if luma is not None:
            status_parts.append(f"Luma {luma:.0f}")
        if low_light_active:
            status_parts.append("Low-light BOOST")
        elif not low_light_enabled:
            status_parts.append("Low-light OFF")
        if fps > 0:
            status_parts.append(f"{fps:.1f} FPS")
        status_parts.append("Sensitive" if sensitive else "Strict")
        lines.append((" | ".join(status_parts), (180, 215, 245), 0.48, 1))
    cv2.rectangle(frame, (0, 0), (width, 17 + 30 * len(lines)), (22, 25, 29), -1)
    badge_parts = []
    if low_light_active:
        badge_parts.append("LOW-LIGHT BOOST")
    if sensitive:
        badge_parts.append("SENSITIVE")
    badge_w = 0
    if badge_parts:
        badge = "  ".join(badge_parts)
        badge_scale = 0.42
        bw = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, badge_scale, 1)[0][0]
        badge_w = bw + 20
        cv2.putText(frame, badge, (max(12, width - bw - 12), 26),
                    cv2.FONT_HERSHEY_SIMPLEX, badge_scale, (120, 220, 255), 1, cv2.LINE_AA)
    for i, (text, text_color, base_scale, thickness) in enumerate(lines):
        avail = width - 26 - (badge_w if i == 0 else 0)
        size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, base_scale, thickness)[0][0]
        scale = base_scale * min(1.0, max(40, avail) / max(1, size))
        cv2.putText(frame, text, (12, 31 + i * 30), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    text_color, thickness, cv2.LINE_AA)
    footer = "I Calibrate  C Clear  L Low-light  M Mode  D Scores  Q Quit"
    footer_scale = 0.44
    footer_w = cv2.getTextSize(footer, cv2.FONT_HERSHEY_SIMPLEX, footer_scale, 1)[0][0]
    footer_scale *= min(1.0, (width - 20) / max(1, footer_w))
    cv2.putText(frame, footer, (10, height - 15),
                cv2.FONT_HERSHEY_SIMPLEX, footer_scale, (235, 235, 235), 1, cv2.LINE_AA)
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    models = parser.add_mutually_exclusive_group()
    models.add_argument("--legacy", action="store_true", help="Run the original 20 gestures + Idle")
    models.add_argument("--model-dir", type=Path, help="Run a legacy Keras bundle from this directory")
    models.add_argument("--weights", type=Path, help="Use an alternative ten-gesture .npz file")
    parser.add_argument("--threshold", type=float, help="Minimum score (default 0.70, legacy 0.55)")
    parser.add_argument("--margin", type=float, default=.30, help="Minimum top-two probability gap")
    parser.add_argument("--stable", type=int, help="Consecutive decisive predictions (default 5, legacy 3)")
    parser.add_argument("--sensitive", action="store_true",
                        help="Start in Sensitive mode (threshold 0.45, margin 0.18, stable 2)")
    parser.add_argument("--det-conf", type=float, default=.45,
                        help="MediaPipe Holistic minimum detection confidence")
    parser.add_argument("--track-conf", type=float, default=.35,
                        help="MediaPipe Holistic minimum tracking confidence")
    parser.add_argument("--no-low-light", action="store_true",
                        help="Disable adaptive low-light frame enhancement")
    parser.add_argument("--debug", action="store_true", help="Show top two scores and diagnostics")
    parser.add_argument("--save-idle", type=Path, help="Optionally save I-key calibration clips in this Idle folder")
    args = parser.parse_args()
    if not (0.0 < args.det_conf <= 1.0 and 0.0 < args.track_conf <= 1.0):
        parser.error("--det-conf and --track-conf must be in (0, 1].")
    if args.weights is not None and not args.weights.is_file():
        parser.error(f"Cannot find checkpoint {args.weights}")
    legacy = args.legacy or args.model_dir is not None
    if not legacy and args.weights is None and not MODEL_FILE.is_file():
        if any(is_zipfile(ROOT / name) for name in ("gesture_model_best.keras", "gesture_model.keras")):
            print("focus10.npz is absent. Starting the original legacy model. "
                  "Use the supplied Windows package for Focus 10.")
            legacy = True
        else:
            parser.error("Missing focus10.npz. Extract the full runnable package, supply --weights, "
                         "or run git lfs pull and use --legacy.")
    if legacy:
        from gesture_model import load_bundle
        model, classes, scaler = load_bundle(args.model_dir or ROOT)
        length = model.input_shape[1]
    else:
        model = FocusModel(args.weights or MODEL_FILE)
        classes, length = LABELS, LENGTH
    default_threshold = .55 if legacy else STRICT_CONFIG["threshold"]
    default_stable = 3 if legacy else STRICT_CONFIG["stable"]
    strict_cfg = (default_threshold if args.threshold is None else args.threshold, args.margin,
                  default_stable if args.stable is None else args.stable)
    sensitive = bool(args.sensitive)
    threshold, margin, stable = SENSITIVE_CONFIG if sensitive else strict_cfg
    stream = GestureStream(classes, length, threshold, margin, stable)
    enhancer = LowLightEnhancer()
    low_light_enabled = not args.no_low_light
    mode = "Legacy 20 + Idle" if legacy else "Focus 10 + Idle"
    print(f"Loaded {mode}, {length} frames. Press I while resting to calibrate.")
    print(f"Mode: {'Sensitive' if sensitive else 'Strict'} | Low-light boost: {'ON' if low_light_enabled else 'OFF'}")
    cap = get_working_camera(args.camera)
    if cap is None:
        raise SystemExit("Cannot read webcam. Check camera permissions or use --camera 1.")
    title = f"MediGesture | {mode}"
    holistic = mp.solutions.holistic
    capture = None
    message, message_frames, failed = "", 0, 0
    fps, last_time = 0.0, time.perf_counter()
    try:
        with holistic.Holistic(
            min_detection_confidence=args.det_conf,
            min_tracking_confidence=args.track_conf,
        ) as tracker:
            while cap.isOpened():
                ok, frame = cap.read()
                if not ok or frame is None:
                    stream.reset()
                    capture = None
                    enhancer.reset()
                    failed += 1
                    if failed > 10:
                        raise SystemExit("Webcam stopped delivering frames.")
                    continue
                failed = 0
                now = time.perf_counter()
                dt = now - last_time
                last_time = now
                if dt > 0:
                    inst_fps = 1.0 / dt
                    fps = inst_fps if fps == 0.0 else 0.85 * fps + 0.15 * inst_fps
                frame = camera_size(frame)
                work_frame, low_light_active, luma = enhancer.enhance(frame, enabled=low_light_enabled)
                # Training sees the original image orientation. Mirror only the displayed result.
                results = None
                if not enhancer.too_dark:
                    rgb = cv2.cvtColor(work_frame, cv2.COLOR_BGR2RGB)
                    rgb.flags.writeable = False
                    results = tracker.process(rgb)
                    raw = extract_landmarks(results)
                if enhancer.too_dark:
                    stream.reset()
                    capture, message_frames = None, 0
                    decision = Decision("Too dark - add light in front")
                elif capture is not None:
                    capture.append(raw)
                    target = max(30, length)
                    decision = Decision(f"Rest your hands  {len(capture)}/{target}")
                    if len(capture) >= target:
                        if stream.calibrate(capture):
                            message = "Idle calibrated"
                            if args.save_idle:
                                args.save_idle.mkdir(parents=True, exist_ok=True)
                                name = datetime.now().strftime("rest_%Y%m%d_%H%M%S_%f.npy")
                                np.save(args.save_idle / name, np.stack(capture))
                                print(f"Saved {args.save_idle / name}")
                        else:
                            message = "Calibration failed - stay still and press I"
                        message_frames, capture = 15, None
                elif message_frames:
                    message_frames -= 1
                    decision = Decision(message)
                else:
                    decision = stream.observe(raw)
                    if decision is None:
                        sequence = np.stack(stream.sequence)
                        if legacy:
                            x = scaler.transform(sequence).astype(np.float32)
                            probs = model(x[None], training=False).numpy()[0]
                        else:
                            probs = model.predict(sequence[None])[0]
                        decision = stream.classify(probs)
                display_frame = work_frame.copy() if low_light_active else frame
                if results is not None:
                    for points, edges in [(results.pose_landmarks, holistic.POSE_CONNECTIONS),
                                          (results.left_hand_landmarks, holistic.HAND_CONNECTIONS),
                                          (results.right_hand_landmarks, holistic.HAND_CONNECTIONS)]:
                        if points:
                            mp.solutions.drawing_utils.draw_landmarks(display_frame, points, edges)
                cv2.imshow(
                    title,
                    draw_ui(
                        cv2.flip(display_frame, 1),
                        decision,
                        args.debug,
                        low_light_active=low_light_active,
                        low_light_enabled=low_light_enabled,
                        sensitive=sensitive,
                        fps=fps,
                        luma=luma,
                    ),
                )
                key = cv2.waitKey(1) & 0xff
                if 65 <= key <= 90:
                    key += 32
                if key in (ord("q"), 27) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key == ord("i"):
                    stream.reset()
                    capture, message_frames = [], 0
                elif key == ord("c"):
                    stream.profile = None
                    stream.reset()
                    capture, message_frames = None, 0
                elif key == ord("l"):
                    stream.reset()
                    enhancer.reset()
                    tracker.reset()
                    capture = None
                    low_light_enabled = not low_light_enabled
                    message = "Low-light boost ON" if low_light_enabled else "Low-light boost OFF"
                    message_frames = 15
                elif key == ord("m"):
                    sensitive = not sensitive
                    stream.threshold, stream.margin, stream.stable = (
                        SENSITIVE_CONFIG if sensitive else strict_cfg
                    )
                    stream.reset()
                    capture = None
                    message = "Sensitive mode ON" if sensitive else "Strict mode ON"
                    message_frames = 15
                elif key == ord("d"):
                    args.debug = not args.debug
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
