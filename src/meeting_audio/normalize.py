"""Keep all recognized text, including text without reliable word timestamps."""
from __future__ import annotations

import bisect
import math
from collections import defaultdict

from .common import validate_transcript


class IntervalIndex:
    def __init__(self, rows: list[dict]):
        self.rows = sorted(rows, key=lambda r: (r["start"], r["end"], r["speaker"]))
        self.starts = [r["start"] for r in self.rows]
        # Prefix maxima support overlapping intervals without assuming ordered ends.
        self.max_ends = []
        top = -math.inf
        for r in self.rows:
            if not 0 <= r["start"] <= r["end"] or not math.isfinite(r["end"]):
                raise ValueError("話者区間の時刻が不正です。")
            top = max(top, r["end"])
            self.max_ends.append(top)

    def query(self, start: float, end: float) -> list[dict]:
        lo = bisect.bisect_right(self.max_ends, start)
        hi = bisect.bisect_left(self.starts, end)
        return [r for r in self.rows[lo:hi] if r["end"] > start]

    def assign(self, start: float, end: float) -> tuple[str, list[str]]:
        weights: dict[str, float] = defaultdict(float)
        for r in self.query(start, end):
            weights[r["speaker"]] += max(0.0, min(end, r["end"]) - max(start, r["start"]))
        if not weights:
            return "UNKNOWN", ["speaker_unassigned"]
        ordered = sorted(weights.items(), key=lambda p: (-p[1], p[0]))
        total = sum(weights.values())
        # These are conservative engineering thresholds, not calibrated probabilities.
        if total < 0.2 * max(0.001, end - start) or ordered[0][1] < 0.6 * total:
            return "UNKNOWN", ["speaker_ambiguous"]
        flags = ["mixed_speakers_in_interval"] if len(ordered) > 1 and ordered[1][1] > 0.2 * total else []
        return ordered[0][0], flags

    def overlaps_speech(self, start: float, end: float) -> bool:
        rows = self.query(start, end)
        active: list[dict] = []
        for row in rows:
            a, b = max(start, row["start"]), min(end, row["end"])
            active = [other for other in active if other["end"] > a + 0.01]
            if b > a + 0.01 and any(other["speaker"] != row["speaker"] for other in active):
                return True
            active.append(row)
        return False


def timed_pieces(segment: dict) -> list[dict] | None:
    """Partition the exact segment text. Fall back rather than silently discard tokens."""
    text = segment["text"]
    words = segment.get("words")
    if not words:
        return None
    pieces = []
    cursor = 0
    last_start = segment["start"] - 0.1
    for word in words:
        token = word.get("word", "")
        if not token:
            continue
        a, b = word.get("start"), word.get("end")
        if (not isinstance(a, (int, float)) or not isinstance(b, (int, float))
                or not math.isfinite(a) or not math.isfinite(b) or a > b
                or a < last_start - 0.001 or a < segment["start"] - 0.1
                or b > segment["end"] + 0.1):
            return None
        position = text.find(token, cursor)
        if position < 0 or text[cursor:position].strip():
            return None
        stop = position + len(token)
        pieces.append({"start": a, "end": b, "text": text[cursor:stop]})
        cursor = stop
        last_start = a
    if not pieces or text[cursor:].strip():
        return None
    pieces[-1]["text"] += text[cursor:]
    return pieces


def normalize(aligned: dict, diarization: dict, duration: float, source: dict) -> dict:
    exclusive = IntervalIndex(diarization["exclusive"])
    regular = IntervalIndex(diarization["regular"])
    utterances = []
    for number, seg in enumerate(aligned.get("segments", [])):
        if not isinstance(seg.get("text"), str):
            raise ValueError("文字起こしに文字列でない text があります。")
        if not seg["text"].strip():
            continue
        if not 0 <= seg["start"] <= seg["end"] <= duration + 0.1:
            raise ValueError("時刻整合結果が音声長の範囲外です。")
        pieces = timed_pieces(seg)
        fallback = pieces is None
        if fallback:
            pieces = [{"start": seg["start"], "end": seg["end"], "text": seg["text"]}]
        group = None
        for piece in pieces:
            start = min(duration, max(0.0, piece["start"]))
            end = min(duration, max(start, piece["end"]))
            speaker, flags = exclusive.assign(start, end)
            if fallback:
                flags.append("word_alignment_incomplete")
            if regular.overlaps_speech(start, end):
                flags.append("overlapping_speech")
            if (group is None or group["speaker"] != speaker
                    or start - group["end"] > 0.8
                    or end - group["start"] > 30
                    or len(group["text"]) + len(piece["text"]) > 250):
                if group is not None:
                    utterances.append(group)
                group = {"start": start, "end": end, "speaker": speaker,
                         "text": piece["text"], "flags": list(flags),
                         "alignment_segment": number}
            else:
                group["end"] = max(group["end"], end)
                group["text"] += piece["text"]
                group["flags"] = sorted(set(group["flags"] + flags))
        if group is not None:
            utterances.append(group)
    # A stable sort does not change the textual order inside a normal aligned segment.
    utterances.sort(key=lambda u: u["start"])
    utterances = [u for u in utterances if u["text"].strip()]
    for i, u in enumerate(utterances, 1):
        u["id"] = f"U{i:06d}"
        u["start"] = round(u["start"], 3)
        u["end"] = round(u["end"], 3)
        u["flags"] = sorted(set(u["flags"]))
    before = "".join("".join(seg["text"].split()) for seg in aligned.get("segments", []))
    after = "".join("".join(u["text"].split()) for u in utterances)
    if before != after:
        raise ValueError("話者割当後に認識文字列の欠落または順序変更が発生しました。自動採用しません。")
    speakers = {r["speaker"] for r in diarization["regular"]}
    speakers.update(u["speaker"] for u in utterances)
    t = {"schema_version": "1.0", "language": "ja", "source": source,
         "duration_seconds": duration, "review_status": "unreviewed",
         "speakers": {s: None for s in sorted(speakers)}, "utterances": utterances}
    validate_transcript(t)
    return t



def transcript_markdown(t: dict) -> str:
    """Backward-compatible readable renderer; new code should import render.py."""
    from .render import readable_transcript_markdown
    return readable_transcript_markdown(t)
