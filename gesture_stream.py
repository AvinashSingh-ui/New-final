"""State used by the demo and by offline video replay. No camera or TF imports."""
from collections import deque
from dataclasses import dataclass

import numpy as np

from gesture_data import FEATURES, normalize_landmarks

HEAD_PAIR = frozenset({"I_have_Ear_pain", "I_have_headche"})


@dataclass(frozen=True)
class Decision:
    state: str
    label: str = ""
    scores: tuple = ()


def body_position(frame, min_shoulder_visibility=.35):
    """Get torso-relative arm positions from raw MediaPipe landmarks."""
    if frame.shape != (FEATURES,) or not np.all(np.isfinite(frame)):
        return None
    pose = frame[:132].reshape(33, 4)
    shoulders = pose[11:13]
    if shoulders[:, 3].min() < min_shoulder_visibility:
        return None
    origin = shoulders[:, :2].mean(axis=0)
    width = abs(shoulders[0, 0] - shoulders[1, 0])
    hips_visible = pose[23:25, 3].min() >= min_shoulder_visibility
    height = pose[23:25, 1].mean() - origin[1] if hips_visible else width
    if height <= .04:
        height = width
    if height <= .04:
        return None
    # Prefer hand wrists when visible. Pose wrists can remain tracked with hands
    # outside the camera view, especially when seated at a laptop.
    arms = pose[[13, 14, 15, 16], :2].copy()
    hands = frame[132:].reshape(2, 21, 3)
    visible = np.any(hands != 0, axis=(1, 2))
    arms[2:][visible] = hands[visible, 0, :2]
    relative = (arms - origin) / height
    elbows, wrists = relative[:2], relative[2:]
    nose_up = pose[0, 3] >= min_shoulder_visibility and pose[0, 1] < origin[1] - .12 * height
    # Require visible hips, an upright torso, and lowered, uncrossed arms.
    # Lack of movement alone would suppress static signs such as a hand held
    # on the forehead, and invisible laptop hips would distort torso height.
    down = (hips_visible and nose_up and width > .40 * height
            and np.all(elbows[:, 1] > .28)
            and np.all(wrists[:, 1] > .95)
            and np.all(wrists[:, 1] - elbows[:, 1] > .16)
            and wrists[0, 0] * wrists[1, 0] < 0)
    return relative, visible, bool(down)


def hand_near_head(row):
    """A centered fingertip/pose-hand above the shoulders or a wrist near shoulder height."""
    pose = row[:132].reshape(33, 4)
    hips_visible = pose[23:25, 3].min() >= .35
    width = abs(pose[11, 0] - pose[12, 0])
    torso = max(.1, pose[23:25, 1].mean() if hips_visible else width)
    hands = row[132:].reshape(42, 3)
    hand_active = np.any(hands[:, :2] != 0, axis=1)
    hand_up = bool(np.any(hands[hand_active, 1] < .03 * torso))
    wrists = pose[15:17]
    wrist_up = bool(np.any((wrists[:, 3] >= .3) & (wrists[:, 1] < .18 * torso)))
    # Fall back to pose pinky/index/thumb points when Hands drops in dim light.
    pose_hands = pose[17:23]
    pose_hand_up = bool(np.any((pose_hands[:, 3] >= .3) & (pose_hands[:, 1] < .05 * torso)))
    return hand_up or wrist_up or pose_hand_up


class GestureStream:
    def __init__(self, classes, length, threshold=.55, margin=.30, stable=3,
                 rest_frames=6, max_drop_frames=3, min_shoulder_visibility=.35):
        if (not (0 <= threshold <= 1 and 0 <= margin <= 1 and 0 <= min_shoulder_visibility <= 1)
                or min(stable, rest_frames, length, max_drop_frames) <= 0):
            raise ValueError("Probabilities must be in [0, 1] and frame counts must be positive.")
        self.classes = classes
        self.length = length
        self.threshold = threshold
        self.margin = margin
        self.stable = stable
        self.rest_frames = rest_frames
        self.max_drop_frames = max_drop_frames
        self.min_shoulder_visibility = min_shoulder_visibility
        self.sequence = deque(maxlen=length)
        self.rest_context = deque(maxlen=min(8, length // 3))
        self.profile = None
        self.reset()

    def reset(self):
        self.sequence.clear()
        self.rest_context.clear()
        self.average = None
        self.candidate = None
        self.streak = self.rest = self.drop_streak = 0
        self.prev_arms = None
        self.prev_was_low = False
        self.last_gesture = None
        self.low_motion = deque(maxlen=5)

    def calibrate(self, frames):
        """An optional user-marked resting posture, kept only for this session."""
        positions = [body_position(frame, self.min_shoulder_visibility) for frame in frames]
        valid = [p for p in positions if p is not None]
        required = max(self.rest_frames, int(np.ceil(0.8 * len(frames))))
        if len(valid) < required:
            return False
        arms, hands, _ = zip(*valid)
        center = np.median(arms, axis=0)
        distance = np.linalg.norm(np.asarray(arms) - center, axis=-1)
        if np.percentile(distance, 95) > .14 or np.min(center[2:, 1]) < .32:
            return False
        self.profile = (center, np.mean(hands, axis=0) > .5)
        self.reset()
        return True

    def observe(self, frame):
        """Return a UI decision, or None when a full window needs model scores."""
        position = body_position(frame, self.min_shoulder_visibility)
        if position is None:
            self.reset()
            return Decision("No person / tracking lost")
        arms, hands, down = position
        # Avoid swallowing active low gestures (e.g. knee/back/stomach pain,
        # itching, shivering, tingling hands) as Idle while arms are moving.
        # A single wrist jump is common when dim tracking alternates between
        # hand and pose landmarks. Sustained motion or a large movement is active.
        moving_while_low = False
        if down and self.prev_was_low and self.prev_arms is not None:
            speed = float(np.max(np.linalg.norm(arms - self.prev_arms, axis=1)))
            self.low_motion.append(speed)
            moving_while_low = speed > .15 or (
                sum(v > .06 for v in self.low_motion) >= 3
            )
        else:
            self.low_motion.clear()
        matched = False
        if self.profile is not None:
            center, visible = self.profile
            matched = (np.array_equal(hands, visible)
                       and np.max(np.linalg.norm(arms - center, axis=1)) <= .15)
        if (down and not moving_while_low) or matched:
            self.drop_streak = 0
            self.prev_arms = arms
            self.prev_was_low = bool(down)
            normalized = normalize_landmarks(frame)
            self.rest_context.append(normalized)
            self.rest += 1
            if self.rest >= self.rest_frames:
                self.sequence.clear()
                self.candidate, self.streak, self.average = None, 0, None
                self.last_gesture = None
                return Decision("Idle", "Idle")
            self.candidate, self.streak = None, 0
            self.sequence.append(normalized)
            return Decision("Checking posture")
        if down and moving_while_low:
            self.prev_arms = arms
            self.prev_was_low = True
        else:
            self.prev_arms = None
            self.prev_was_low = False
        if not hands.any() and frame[:132].reshape(33, 4)[15:17, 3].max() < .3:
            self.drop_streak += 1
            if self.drop_streak >= self.max_drop_frames:
                self.reset()
                # Stay in the lost state until a tracked wrist returns.
                self.drop_streak = self.max_drop_frames
                return Decision("Hands not tracked")
            self.prev_was_low = False
            self.prev_arms = None
            self.candidate, self.streak = None, 0
            return Decision("Tracking hands...")
        self.drop_streak = 0
        if self.rest >= self.rest_frames:
            # Preserve a short lead-in for brief signs, never the previous gesture.
            self.sequence.extend(self.rest_context)
        self.rest_context.clear()
        self.rest = 0
        self.sequence.append(normalize_landmarks(frame))
        if len(self.sequence) < self.length:
            return Decision(f"Buffering {len(self.sequence)}/{self.length}")
        return None

    def classify(self, probabilities):
        scores = np.asarray(probabilities, dtype=float)
        if (scores.shape != (len(self.classes),) or not np.isfinite(scores).all()
                or np.any(scores < 0) or not np.isclose(scores.sum(), 1, atol=.001)):
            self.reset()
            return Decision("Unclear - repeat gesture")
        self.average = scores if self.average is None else .6 * scores + .4 * self.average
        order = np.argsort(self.average)[::-1]
        best, runner_up = order[:2]
        top = tuple((self.classes[i], float(self.average[i])) for i in order[:5])
        # Both the current window and its smoothed prediction must be decisive.
        # This prevents the last confident sign from persisting through a change.
        raw_gap = scores[best] - np.max(np.delete(scores, best))
        gap = self.average[best] - self.average[runner_up]
        if self.classes[best] == "Other" or self.classes[np.argmax(scores)] == "Other":
            self.candidate, self.streak = None, 0
            return Decision("Unclear - try a supported gesture", scores=top)
        if min(scores[best], self.average[best]) < self.threshold:
            self.candidate, self.streak = None, 0
            return Decision("Unclear - low confidence", scores=top)
        if min(gap, raw_gap) < self.margin or min(gap, raw_gap) <= 0:
            self.candidate, self.streak = None, 0
            return Decision("Unclear - close match", scores=top)
        # A confident head-touch sign must have recent support from a raised
        # hand/wrist. The checkpoint can keep predicting a face touch after release.
        head_touch = self.classes[best] in {
            "I_have_Ear_pain", "I_have_Eye_pain", "I_have_headche", "I_have_Fever"
        }
        if head_touch and not any(map(hand_near_head, self.sequence)):
            self.candidate, self.streak = None, 0
            return Decision("Unclear - raise hand near head", scores=top)
        self.streak = self.streak + 1 if self.candidate == best else 1
        self.candidate = best
        label = self.classes[best]
        required = self.stable
        if label in HEAD_PAIR and self.last_gesture in HEAD_PAIR and label != self.last_gesture:
            # Both gestures open the hands after contact. A brief change during release
            # should clear the display instead of flashing the other symptom.
            required = max(8, 2 * self.stable)
        if self.streak < required:
            return Decision("Checking gesture", scores=top)
        self.last_gesture = label if label != "Idle" else None
        return Decision("Idle" if label == "Idle" else "Gesture", label, top)
