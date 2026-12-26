"""A local, prompted test of Idle and all twenty gestures. No recordings are saved."""
import csv
from collections import Counter
from datetime import datetime

from full_model import CLASSES, DIZZY
from gesture_data import ROOT


def verdict(expected, votes, last_state):
    """Score confirmed labels. Missing predictions and ties never count as correct."""
    if expected == "Idle" and not votes and last_state == "Idle":
        return "Idle", "correct"
    top = votes.most_common(2)
    if not top or (len(top) > 1 and top[0][1] == top[1][1]):
        return "", "unclear"
    predicted = top[0][0]
    return predicted, "correct" if predicted == expected else "wrong"


class CameraCheck:
    def __init__(self, output=ROOT):
        first = ("Idle", DIZZY, "I_feel_nausea", "I_have_headche", "I_have_Ear_pain")
        self.targets = first + tuple(k for k in CLASSES if k not in first)
        self.index = self.correct = 0
        self.started = None
        self.previous = ""
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.path = output / f"camera_check_{stamp}.csv"

    @property
    def done(self):
        return self.index == len(self.targets)

    def start(self, now):
        if self.done or self.started is not None:
            return False
        self.started = now
        self.votes = Counter()
        self.luma = []
        return True

    def update(self, decision, luma, now, stream):
        if self.done:
            return f"Done {self.correct}/{len(self.targets)} - Q to quit"
        label = self.targets[self.index]
        title = label.replace("headche", "headache").replace("_", " ")
        prefix = f"{self.index+1}/{len(self.targets)} {title}"
        if self.started is None:
            return f"{self.previous}{prefix} - SPACE to start"
        elapsed = now - self.started
        if elapsed < 1:
            stream.reset()
            return f"Ready - {prefix}"
        if decision.state == "Gesture":
            self.votes[decision.label] += 1
        self.luma.append(luma)
        if elapsed < 4.5 or len(self.luma) < stream.length + stream.stable + 5:
            return f"Perform {prefix} - {len(self.luma)} frames"
        predicted, result = verdict(label, self.votes, decision.state)
        wrong = sorted(k for k in self.votes if k != label)
        with self.path.open("a", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            if not self.index:
                writer.writerow(["prompt", "prediction", "result", "other_displays", "mean_luma", "frames"])
            writer.writerow([label, predicted, result, " / ".join(wrong),
                             round(sum(self.luma) / len(self.luma), 1), len(self.luma)])
        self.correct += int(result == "correct")
        self.index += 1
        self.previous = f"Last {result} | "
        self.started = None
        stream.reset()
        print(f"{self.index}/{len(self.targets)} {label} -> {predicted or 'Unclear'} ({result})")
        return f"{result.upper()} - lower your hands"
