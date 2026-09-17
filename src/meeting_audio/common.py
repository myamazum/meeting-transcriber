from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parents[2]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def write_text(path: Path, text: str) -> None:
    """Replace atomically; incomplete results are never advertised as final files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def write_json(path: Path, data: Any) -> None:
    write_text(path, json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def sha256_json(data: Any) -> str:
    return hashlib.sha256(json.dumps(data, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def stamp(seconds: float) -> str:
    ms = int(round(max(0.0, seconds) * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02}.{ms:03}"


def safe_job_id(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", value):
        raise ValueError("job ID は先頭が英数字、全体が英数字・_・-の1〜80文字にしてください。")
    return value


def redact(text: str) -> str:
    text = re.sub(r"hf_[A-Za-z0-9]+", "hf_[REDACTED]", text)
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        secret = os.getenv(key)
        if secret:
            text = text.replace(secret, "[REDACTED]")
    return text


@contextlib.contextmanager
def file_lock(path: Path) -> Iterator[None]:
    """Linux/WSL lock; kernel releases it after interruption or process exit."""
    import fcntl
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as f:
        try:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise RuntimeError(f"別の処理が実行中です: {path}") from e
        try:
            yield
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def validate_settings(s: dict) -> None:
    required = {"language", "model", "compute_type", "batch_size", "device",
                "align_device", "diarize_device", "diarization_model",
                "segmentation_batch_size", "embedding_batch_size", "cpu_threads",
                "num_speakers", "min_speakers", "max_speakers", "initial_prompt"}
    if set(s) != required:
        raise ValueError(f"設定キーが一致しません。missing={required-set(s)}, extra={set(s)-required}")
    if s["language"] != "ja":
        raise ValueError("v0.2 は日本語（ja）専用です。")
    if s["model"] not in {"large-v3", "medium", "small"}:
        raise ValueError("model は large-v3 / medium / small のいずれかです。")
    if s["compute_type"] not in {"float16", "int8_float16", "int8", "float32"}:
        raise ValueError("compute_type が未対応です。")
    for key in ("device", "align_device", "diarize_device"):
        if s[key] not in {"cuda", "cpu"}:
            raise ValueError(f"{key} は cuda / cpu のいずれかです。")
    if s["device"] == "cpu" and s["compute_type"] not in {"int8", "float32"}:
        raise ValueError("CPU ASRには int8 / float32 を指定してください。")
    if s["diarization_model"] != "pyannote/speaker-diarization-community-1":
        raise ValueError("音声のクラウド送信を防ぐため、Community-1 のみを許可します。")
    for key in ("batch_size", "segmentation_batch_size", "embedding_batch_size", "cpu_threads"):
        if type(s[key]) is not int or not 1 <= s[key] <= 128:
            raise ValueError(f"{key} は1〜128の整数です。")
    for key in ("num_speakers", "min_speakers", "max_speakers"):
        if s[key] is not None and (type(s[key]) is not int or not 1 <= s[key] <= 100):
            raise ValueError(f"{key} は null または1〜100の整数です。")
    if s["num_speakers"] is not None and (s["min_speakers"] is not None or s["max_speakers"] is not None):
        raise ValueError("num_speakers と min/max_speakers は併用しないでください。")
    if s["min_speakers"] and s["max_speakers"] and s["min_speakers"] > s["max_speakers"]:
        raise ValueError("min_speakers は max_speakers 以下にしてください。")
    if not isinstance(s["initial_prompt"], str) or len(s["initial_prompt"]) > 1000:
        raise ValueError("initial_prompt は1000文字以内の用語一覧です。")


def validate_transcript(t: dict) -> None:
    if t.get("schema_version") != "1.0" or not isinstance(t.get("utterances"), list):
        raise ValueError("transcript の構造が不正です。")
    duration = t.get("duration_seconds")
    if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not math.isfinite(duration) or duration <= 0:
        raise ValueError("duration_seconds は正の有限数が必要です。")
    if not isinstance(t.get("speakers"), dict):
        raise ValueError("speakers が不正です。")
    seen: set[str] = set()
    previous_start = -1.0
    for u in t["utterances"]:
        if not isinstance(u.get("id"), str) or not re.fullmatch(r"U\d{6,}", u["id"]) or u["id"] in seen:
            raise ValueError("発言IDの重複・形式不正を検出しました。")
        seen.add(u["id"])
        a, b = u.get("start"), u.get("end")
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in (a, b)):
            raise ValueError("発言時刻が有限数ではありません。")
        if not 0 <= a <= b <= duration + 0.1 or a < previous_start - 0.001:
            raise ValueError(f"発言時刻の範囲・順序が不正です: {u['id']}")
        previous_start = a
        if not isinstance(u.get("text"), str) or not u["text"].strip():
            raise ValueError("空の発言があります。")
        if u.get("speaker") not in t["speakers"]:
            raise ValueError("未定義の話者IDがあります。")
        if not isinstance(u.get("flags"), list) or not all(isinstance(f, str) for f in u["flags"]):
            raise ValueError("flags の形式が不正です。")
