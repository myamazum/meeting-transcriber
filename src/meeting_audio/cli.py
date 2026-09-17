"""Host entry point: stdlib only; Docker does audio processing, host Codex writes minutes."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import uuid
from datetime import datetime
from pathlib import Path

from .common import ROOT, file_lock, read_json, safe_job_id, validate_settings, write_json
from .minutes import check_job, generate_minutes, prepare_request
from .review import apply_corrections


def compose_env(input_dir: Path | None = None) -> dict:
    env = os.environ.copy()
    env["LOCAL_UID"] = str(os.getuid())
    env["LOCAL_GID"] = str(os.getgid())
    env["AUDIO_INPUT_DIR"] = str((input_dir or ROOT / "input").resolve())
    for name in ("input", "out", "cache"):
        (ROOT / name).mkdir(exist_ok=True)
    for name in ("huggingface", "torch", "xdg", "numba"):
        (ROOT / "cache" / name).mkdir(exist_ok=True)
    return env


def docker_compose(arguments: list[str], input_dir: Path | None = None) -> None:
    if not shutil.which("docker"):
        raise RuntimeError("dockerが見つかりません。docs/SETUP.md のホスト設定を実施してください。")
    command = ["docker", "compose", "--project-directory", str(ROOT), "-f", str(ROOT / "compose.yaml")]
    result = subprocess.run(command + arguments, cwd=ROOT, env=compose_env(input_dir), check=False)
    if result.returncode:
        raise RuntimeError(f"Docker Composeが終了コード{result.returncode}を返しました。上のエラーまたはjob内logsを確認してください。")


def job_path(value: str) -> Path:
    p = Path(value).expanduser()
    if not p.exists() and not p.is_absolute() and len(p.parts) == 1:
        p = ROOT / "out" / p
    p = p.resolve()
    if not p.is_dir() or not p.is_relative_to((ROOT / "out").resolve()):
        raise ValueError("このパッケージの out/ 内のjobディレクトリを指定してください。")
    return p


def transcribe(args) -> Path:
    path = Path(args.input).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"入力ファイルが見つかりません: {path}")
    if args.resume and not args.job:
        raise ValueError("--resume には再開対象の --job が必要です。")
    identifier = safe_job_id(args.job or (datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]))
    job = ROOT / "out" / identifier
    s = read_json(ROOT / "config/settings.json")
    if args.speakers is not None:
        s.update(num_speakers=args.speakers, min_speakers=None, max_speakers=None)
    validate_settings(s)
    with file_lock(ROOT / "out/.gpu.lock"):
        if job.exists() and not args.resume:
            raise ValueError(f"jobが存在します: {job}。新しいID、または同じ入力・設定で --resume を指定してください。")
        if args.resume:
            if not job.is_dir() or not (job / "settings.input.json").is_file():
                raise ValueError("再開対象のjobが見つかりません。")
            if read_json(job / "settings.input.json") != s:
                raise ValueError("再開時の設定が異なります。--speakersも含め元と同じ指定にしてください。設定変更時は新しいjobを使います。")
        job.mkdir(parents=True, exist_ok=True)
        with file_lock(job / ".job.lock"):
            if not args.resume:
                write_json(job / "settings.input.json", s)
            docker_compose(["run", "--rm", "--no-deps", "audio", "transcribe", "--input", "/input/" + path.name,
                            "--job", "/data/" + identifier], path.parent)
            prepare_request(job)
    print("文字起こし出力: " + str(job), flush=True)
    return job


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="MPEG → 日本語・話者付き文字起こし → Codex議事録")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("build", help="音声処理用Dockerイメージを構築")
    sub.add_parser("doctor", help="Docker内のCUDA・依存ライブラリを確認（モデル精度試験ではない）")
    for name in ("transcribe", "run"):
        q = sub.add_parser(name, help="文字起こしのみ" if name == "transcribe" else "文字起こしから議事録まで一括")
        q.add_argument("input", help="MPEG/MP3/MP4/WAVなどの入力ファイル")
        q.add_argument("--job", help="出力job ID。省略時は自動生成")
        q.add_argument("--speakers", type=int, help="既知の話者数。わからない場合は省略")
        q.add_argument("--resume", action="store_true", help="同じ入力・設定の完了段階を再利用")
        if name == "run":
            q.add_argument("--allow-cloud", action="store_true", help="Codex接続先への文字起こし送信を許可")
    q = sub.add_parser("minutes", help="既存の文字起こしから議事録を生成")
    q.add_argument("job_dir")
    q.add_argument("--allow-cloud", action="store_true")
    q.add_argument("--overwrite", action="store_true", help="既存の議事録案を再生成・置換")
    q = sub.add_parser("correct", help="原文を保持して人が確認した校正JSONを適用")
    q.add_argument("job_dir")
    q.add_argument("corrections", type=Path)
    q = sub.add_parser("check", help="構造、根拠ID、議事録の元ファイルとの一致を検査")
    q.add_argument("job_dir")
    return p


def main() -> int:
    p = make_parser()
    args = p.parse_args()
    try:
        if args.command == "build":
            docker_compose(["build", "audio"])
        elif args.command == "doctor":
            docker_compose(["run", "--rm", "--no-deps", "audio", "doctor", "--output", "/data/doctor.json"])
        elif args.command in {"run", "transcribe"}:
            if args.command == "run":
                if not args.allow_cloud:
                    raise ValueError("run はCodexへ文字起こしを送ります。--allow-cloud を指定するか、transcribeを使ってください。")
                if not shutil.which("codex"):
                    raise RuntimeError("ホストでcodexを設定してからrunするか、transcribeを使ってください。")
            job = transcribe(args)
            if args.command == "run":
                with file_lock(job / ".job.lock"):
                    generate_minutes(job, allow_cloud=True)
                print("議事録案: " + str(job / "minutes.md"))
        elif args.command == "minutes":
            job = job_path(args.job_dir)
            with file_lock(job / ".job.lock"):
                generate_minutes(job, allow_cloud=args.allow_cloud, overwrite=args.overwrite)
            print("議事録案: " + str(job / "minutes.md"))
        elif args.command == "correct":
            job = job_path(args.job_dir)
            with file_lock(job / ".job.lock"):
                apply_corrections(job, args.corrections.expanduser().resolve())
                prepare_request(job)
            print("校正を適用しました。既存議事録は自動変更していません。必要な場合は minutes --overwrite で再生成してください。")
        elif args.command == "check":
            job = job_path(args.job_dir)
            with file_lock(job / ".job.lock"):
                print(json.dumps(check_job(job), ensure_ascii=False, indent=2))
        return 0
    except (ValueError, RuntimeError, OSError, json.JSONDecodeError, KeyError) as e:
        print("ERROR: " + str(e), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("中断しました。完了済みの段階は保持されています。", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
