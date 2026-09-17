"""Render canonical transcript data without changing its evidence units.

The JSON transcript remains the source of truth.  This module only derives
human-readable Markdown views from it.
"""
from __future__ import annotations

from copy import deepcopy

from .common import stamp, validate_transcript

UNKNOWN_BRIDGE_MAX_SECONDS = 2.0
UNKNOWN_BRIDGE_MAX_CHARS = 16
UNKNOWN_BRIDGE_MAX_GAP_SECONDS = 0.8
READABLE_MAX_GAP_SECONDS = 1.5
READABLE_MAX_DURATION_SECONDS = 45.0
READABLE_MAX_CHARS = 350
BRIDGE_BLOCKING_FLAGS = {"overlapping_speech", "mixed_speakers_in_interval"}


def _single_known_speaker(t: dict, configured_num_speakers: int | None) -> str | None:
    if configured_num_speakers != 1:
        return None
    speakers = sorted(s for s in t["speakers"] if s != "UNKNOWN")
    return speakers[0] if len(speakers) == 1 else None


def _gap(left: dict, right: dict) -> float:
    return max(0.0, float(right["start"]) - float(left["end"]))


def _display_speakers(t: dict, configured_num_speakers: int | None) -> list[str]:
    """Return display-only speaker labels for each immutable utterance."""
    utterances = t["utterances"]
    effective = [u["speaker"] for u in utterances]
    sole = _single_known_speaker(t, configured_num_speakers)
    if sole is not None:
        return [sole if speaker == "UNKNOWN" else speaker for speaker in effective]

    for i in range(1, len(utterances) - 1):
        u = utterances[i]
        if u["speaker"] != "UNKNOWN":
            continue
        previous = utterances[i - 1]
        following = utterances[i + 1]
        if previous["speaker"] == "UNKNOWN" or previous["speaker"] != following["speaker"]:
            continue
        if float(u["end"]) - float(u["start"]) > UNKNOWN_BRIDGE_MAX_SECONDS:
            continue
        if len(u["text"].strip()) > UNKNOWN_BRIDGE_MAX_CHARS:
            continue
        if _gap(previous, u) > UNKNOWN_BRIDGE_MAX_GAP_SECONDS or _gap(u, following) > UNKNOWN_BRIDGE_MAX_GAP_SECONDS:
            continue
        if BRIDGE_BLOCKING_FLAGS.intersection(u.get("flags", [])):
            continue
        effective[i] = previous["speaker"]
    return effective


def build_readable_blocks(t: dict, *, configured_num_speakers: int | None = None) -> list[dict]:
    """Group adjacent display utterances while preserving all source IDs and text."""
    validate_transcript(t)
    effective = _display_speakers(t, configured_num_speakers)
    blocks: list[dict] = []
    for u, speaker in zip(t["utterances"], effective):
        item = {"speaker": speaker, "start": u["start"], "end": u["end"],
                "ids": [u["id"]], "text": u["text"]}
        if not blocks:
            blocks.append(item)
            continue
        block = blocks[-1]
        merged_duration = float(u["end"]) - float(block["start"])
        merged_chars = len(block["text"]) + len(u["text"])
        can_merge = (
            block["speaker"] == speaker
            and _gap({"end": block["end"]}, u) <= READABLE_MAX_GAP_SECONDS
            and merged_duration <= READABLE_MAX_DURATION_SECONDS
            and merged_chars <= READABLE_MAX_CHARS
        )
        if can_merge:
            block["end"] = u["end"]
            block["ids"].append(u["id"])
            # Exact concatenation preserves the canonical recognized text.
            block["text"] += u["text"]
        else:
            blocks.append(item)
    return blocks


def readable_transcript_markdown(t: dict, *, configured_num_speakers: int | None = None) -> str:
    """Human-readable view. Evidence anchors remain valid for every canonical U ID."""
    validate_transcript(t)
    # Defensive check: rendering must never mutate the canonical transcript object.
    snapshot = deepcopy(t)
    blocks = build_readable_blocks(t, configured_num_speakers=configured_num_speakers)
    out = ["# 話者付き文字起こし", "", f"校正状態: {t['review_status']}", "",
           "読みやすさのため同一話者の連続発話をまとめています。詳細な自動判定・要確認フラグは transcript.audit.md を確認してください。", "",
           "人名・数値・否定・決定事項は原音声で確認してください。", ""]
    for block in blocks:
        name = t["speakers"].get(block["speaker"]) or block["speaker"]
        for uid in block["ids"]:
            out.append(f'<a id="{uid}"></a>')
        out += [f"### {stamp(block['start'])}–{stamp(block['end'])} | {name}", "",
                "\n".join("> " + line for line in block["text"].splitlines()), ""]
    if not blocks:
        out += ["発言を認識できませんでした。音声内容と入力ストリームを確認してください。", ""]
    if t != snapshot:
        raise RuntimeError("表示処理がtranscriptを変更しました。")
    return "\n".join(out)


def audit_transcript_markdown(t: dict) -> str:
    """Detailed one-utterance-per-section view retained for review and audit."""
    validate_transcript(t)
    out = ["# 話者付き文字起こし（詳細確認用）", "", f"校正状態: {t['review_status']}", "",
           "自動認識・話者割当の細かな単位と要確認フラグを表示します。", ""]
    for u in t["utterances"]:
        name = t["speakers"][u["speaker"]] or u["speaker"]
        out += [f'<a id="audit-{u["id"]}"></a>',
                f"### {u['id']} | {stamp(u['start'])}–{stamp(u['end'])} | {name}", "",
                "\n".join("> " + line for line in u["text"].splitlines()), ""]
        if u["flags"]:
            out += ["要確認: " + ", ".join(u["flags"]), ""]
    if not t["utterances"]:
        out += ["発言を認識できませんでした。音声内容と入力ストリームを確認してください。", ""]
    return "\n".join(out)
