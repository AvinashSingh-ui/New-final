"""Reviewed neutral spans in source frame coordinates, keyed by recording."""
import hashlib
import json
from pathlib import Path


def load_rest(path):
    if path is None:
        return {}
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rest_span(raw, split, annotations):
    if not annotations:
        return None
    digest = hashlib.sha256(raw.astype("<f4").tobytes()).hexdigest()
    span = annotations.get(digest)
    if span is None:
        return None
    start, end = span["start"], span["stop"]
    if span["split"] != split or not (0 <= start < end <= len(raw)):
        raise ValueError("Neutral span does not match this source recording and split")
    return start, end


def segments(clip, span, half_rate):
    """Never assign the same frames to both a symptom and Idle."""
    if span is None:
        return [clip], None
    start, end = span
    if half_rate:
        start, end = (start + 1) // 2, (end + 1) // 2
    if end > len(clip):
        raise ValueError("Replay shorter than the annotated neutral interval")
    return [part for part in (clip[:start], clip[end:]) if len(part) >= 12], clip[start:end]
