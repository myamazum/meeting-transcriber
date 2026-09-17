from __future__ import annotations

import copy
from pathlib import Path

from .common import read_json, sha256_file, utc_now, validate_transcript, write_json, write_text
from .render import audit_transcript_markdown, readable_transcript_markdown


def corrected_transcript(raw: dict, changes: dict) -> dict:
    validate_transcript(raw)
    if set(changes) != {"reviewer", "speaker_names", "changes"}:
        raise ValueError("校正JSONは reviewer / speaker_names / changes の3項目です。")
    if not isinstance(changes["reviewer"], str) or not changes["reviewer"].strip():
        raise ValueError("reviewer に校正者を記載してください。")
    t = copy.deepcopy(raw)
    names = changes["speaker_names"]
    if not isinstance(names, dict) or not isinstance(changes["changes"], list):
        raise ValueError("校正JSONの形式が不正です。")
    for sid, name in names.items():
        if sid not in t["speakers"] or sid == "UNKNOWN" or not isinstance(name, str) or not name.strip():
            raise ValueError(f"話者名対応が不正です: {sid}")
        t["speakers"][sid] = name
    by_id = {u["id"]: u for u in t["utterances"]}
    seen = set()
    for change in changes["changes"]:
        if set(change) != {"id", "original_text", "corrected_text", "speaker", "reason"}:
            raise ValueError("各修正は id / original_text / corrected_text / speaker / reason を指定してください。")
        uid = change["id"]
        if uid not in by_id or uid in seen:
            raise ValueError(f"発言IDが存在しないか、重複しています: {uid}")
        seen.add(uid)
        u = by_id[uid]
        if u["text"] != change["original_text"]:
            raise ValueError(f"校正前の文字列が一致しません: {uid}")
        if not isinstance(change["reason"], str) or not change["reason"].strip():
            raise ValueError("修正理由（例: 原音確認）を記載してください。")
        if change["corrected_text"] is not None:
            if not isinstance(change["corrected_text"], str) or not change["corrected_text"].strip():
                raise ValueError("corrected_text は null または空でない文字列です。")
            u["text"] = change["corrected_text"]
        if change["speaker"] is not None:
            if change["speaker"] not in t["speakers"]:
                raise ValueError("既知の話者IDだけを指定してください。")
            u["speaker"] = change["speaker"]
        u["flags"] = sorted(set(u["flags"] + ["human_corrected"]))
    t["review_status"] = "corrections_applied_not_fully_verified"
    validate_transcript(t)
    return t


def apply_corrections(job: Path, corrections: Path) -> None:
    raw_path = job / "transcript.raw.json"
    raw_hash = sha256_file(raw_path)
    patch = read_json(corrections)
    t = corrected_transcript(read_json(raw_path), patch)
    write_json(job / "transcript.json", t)
    settings_path = job / "settings.input.json"
    configured_num_speakers = read_json(settings_path).get("num_speakers") if settings_path.is_file() else None
    write_text(job / "transcript.md", readable_transcript_markdown(
        t, configured_num_speakers=configured_num_speakers))
    write_text(job / "transcript.audit.md", audit_transcript_markdown(t))
    # Each patch describes a COMPLETE correction set against the immutable raw file.
    write_json(job / "corrections.applied.json", {"applied_at": utc_now(),
               "raw_sha256": raw_hash, "corrections": patch})
    if sha256_file(raw_path) != raw_hash:
        raise RuntimeError("原文ファイルが変更されました。処理を中断します。")
