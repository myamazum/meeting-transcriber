"""Container worker. Each model stage runs in a new process and exits afterwards."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
import wave
from pathlib import Path

from . import __version__
from .common import (read_json, redact, sha256_file, sha256_json, utc_now,
                     validate_settings, write_json, write_text)
from .normalize import normalize
from .render import audit_transcript_markdown, readable_transcript_markdown


STAGE_LABELS = {
    "prepare": "音声抽出",
    "asr": "日本語文字起こし",
    "align": "時刻整合",
    "diarize": "話者分離",
}
STAGE_HEARTBEAT_SECONDS = 10.0


def installed_versions() -> dict:
    names = ["whisperx", "faster-whisper", "ctranslate2", "pyannote.audio", "torch",
             "torchaudio", "torchvision", "torchcodec", "transformers", "huggingface-hub",
             "numpy", "pandas", "nltk"]
    result = {"python": sys.version, "package": __version__}
    for name in names:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = "NOT_INSTALLED"
    return result


def doctor(output: Path | None = None) -> dict:
    import torch
    import ctranslate2
    import whisperx  # noqa: F401
    from pyannote.audio import Pipeline  # noqa: F401
    result = {"versions": installed_versions(), "cuda_available": torch.cuda.is_available(),
              "torch_cuda": torch.version.cuda, "hf_token_present": bool(os.getenv("HF_TOKEN")),
              "ffmpeg_present": bool(shutil.which("ffmpeg")),
              "pyannote_metrics_enabled": os.getenv("PYANNOTE_METRICS_ENABLED")}
    try:
        import torchcodec  # noqa: F401
        from torchcodec.decoders import AudioDecoder  # noqa: F401
        result["torchcodec_native"] = "PASS"
    except Exception as exc:
        result["torchcodec_native"] = f"WARN: {type(exc).__name__}: {exc}"
    if not result["cuda_available"]:
        raise RuntimeError("CUDAが利用できません。ホストドライバとDockerのGPU受渡しを確認してください。")
    result.update({"gpu": torch.cuda.get_device_name(0),
                   "compute_capability": list(torch.cuda.get_device_capability(0)),
                   "torch_arch_list": torch.cuda.get_arch_list(),
                   "ctranslate2_compute_types": sorted(ctranslate2.get_supported_compute_types("cuda"))})
    # Test a kernel, not just device discovery.
    tensor = torch.ones((64, 64), device="cuda", dtype=torch.float16)
    product = tensor @ tensor
    torch.cuda.synchronize()
    if float(product[0, 0].item()) != 64.0:
        raise RuntimeError("CUDA行列演算の自己テストに失敗しました。")
    result["cuda_matmul"] = "PASS"
    if shutil.which("nvidia-smi"):
        result["nvidia_smi"] = subprocess.run([
            "nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used",
            "--format=csv"], capture_output=True, text=True, check=False).stdout.strip()
    if output:
        write_json(output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return result


def settings(job: Path) -> dict:
    s = read_json(job / "settings.input.json")
    validate_settings(s)
    return s


def preprocess(input_path: Path, job: Path) -> None:
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format",
                            "-of", "json", str(input_path)], capture_output=True, text=True, check=False)
    if probe.returncode:
        raise RuntimeError("ffprobeが入力を解析できません: " + probe.stderr[-2000:])
    info = json.loads(probe.stdout)
    audio_streams = [s for s in info.get("streams", []) if s.get("codec_type") == "audio"]
    if not audio_streams:
        raise ValueError("入力ファイルに音声ストリームがありません。")
    tmp = job / "work/audio.tmp.wav"
    proc = subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                           "-i", str(input_path), "-map", "0:a:0", "-vn", "-ac", "1",
                           "-ar", "16000", "-c:a", "pcm_s16le", str(tmp)],
                          capture_output=True, text=True, check=False)
    if proc.returncode:
        raise RuntimeError("FFmpeg音声抽出に失敗しました: " + proc.stderr[-2000:])
    with wave.open(str(tmp), "rb") as audio:
        duration = audio.getnframes() / audio.getframerate()
        if duration <= 0 or audio.getnchannels() != 1 or audio.getframerate() != 16000:
            raise ValueError("抽出音声の長さ・形式が不正です。")
    os.replace(tmp, job / "audio.wav")
    write_json(job / "audio.meta.json", {"duration_seconds": duration, "sample_rate": 16000,
               "channels": 1, "pcm_bits": 16, "audio_stream_selected": "0:a:0",
               "input_audio_stream_count": len(audio_streams),
               "input_audio_codec": audio_streams[0].get("codec_name"),
               "input_channels": audio_streams[0].get("channels"),
               "warning": "複数音声ストリームは最初の1本だけを利用。複数チャンネルはmonoへ混合。"})


def asr(job: Path) -> None:
    import ctranslate2
    import whisperx
    s = settings(job)
    supported = ctranslate2.get_supported_compute_types(s["device"])
    if s["compute_type"] not in supported:
        raise RuntimeError(f"compute_type={s['compute_type']} は未対応です。利用可能: {sorted(supported)}")
    options = {"condition_on_previous_text": False, "suppress_numerals": False,
               "initial_prompt": s["initial_prompt"] or None}
    model = whisperx.load_model(s["model"], device=s["device"], compute_type=s["compute_type"],
                                language="ja", vad_method="pyannote", asr_options=options,
                                threads=s["cpu_threads"])
    audio = whisperx.load_audio(str(job / "audio.wav"))
    result = model.transcribe(audio, batch_size=s["batch_size"], language="ja",
                              chunk_size=30, print_progress=True)
    # Keep original ASR segments independently of subsequent alignment output.
    write_json(job / "work/asr.json", result)


def align(job: Path) -> None:
    import whisperx
    s = settings(job)
    raw = read_json(job / "work/asr.json")
    if not raw.get("segments"):
        write_json(job / "work/aligned.json", {"segments": [], "language": "ja"})
        return
    audio = whisperx.load_audio(str(job / "audio.wav"))
    model, metadata = whisperx.load_align_model(language_code="ja", device=s["align_device"])
    result = whisperx.align(raw["segments"], model, metadata, audio, s["align_device"],
                            return_char_alignments=False, print_progress=True)
    # Alignment must not silently delete recognized non-whitespace characters.
    before = "".join("".join(x["text"].split()) for x in raw["segments"])
    after = "".join("".join(x["text"].split()) for x in result["segments"])
    if before != after:
        write_json(job / "work/aligned.unaccepted.json", result)
        raise RuntimeError("時刻整合前後で認識文字列が変わりました。原文は保持されています。自動継続はしません。")
    result["language"] = "ja"
    write_json(job / "work/aligned.json", result)


def diarize(job: Path) -> None:
    import torch
    import whisperx
    from pyannote.audio import Pipeline
    s = settings(job)
    if not read_json(job / "work/asr.json").get("segments"):
        write_json(job / "work/diarization.json", {"regular": [], "exclusive": [],
                   "note": "ASR発言未検出のため話者分離未実行。無音であるとの判定ではない。"})
        return
    pipeline = Pipeline.from_pretrained(s["diarization_model"], token=os.getenv("HF_TOKEN"))
    if pipeline is None:
        raise RuntimeError("Community-1を読み込めません。利用条件の同意とHF_TOKENの権限を確認してください。")
    pipeline.to(torch.device(s["diarize_device"]))
    for key in ("segmentation_batch_size", "embedding_batch_size"):
        if not hasattr(pipeline, key):
            raise RuntimeError(f"pyannoteのAPIが想定と異なります: {key} がありません。")
        setattr(pipeline, key, s[key])
    # Avoid an extra audio-decoder dependency at runtime by passing a waveform.
    audio = whisperx.load_audio(str(job / "audio.wav"))
    waveform = torch.from_numpy(audio[None, :])
    kwargs = {k: s[k] for k in ("num_speakers", "min_speakers", "max_speakers") if s[k] is not None}
    result = pipeline({"waveform": waveform, "sample_rate": 16000}, **kwargs)
    if not hasattr(result, "exclusive_speaker_diarization"):
        raise RuntimeError("Community-1のexclusive diarization出力がありません。依存バージョンを確認してください。")
    def rows(annotation):
        return [{"start": float(turn.start), "end": float(turn.end), "speaker": str(label)}
                for turn, _, label in annotation.itertracks(yield_label=True)]
    write_json(job / "work/diarization.json", {"regular": rows(result.speaker_diarization),
               "exclusive": rows(result.exclusive_speaker_diarization)})


def gpu_used_mib() -> float | None:
    try:
        output = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0"],
                                capture_output=True, text=True, timeout=3, check=False)
        return float(output.stdout.splitlines()[0].strip())
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None


def _log_tail(path: Path, lines: int = 30) -> str:
    try:
        content = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(content[-lines:])


def run_stage(name: str, command: list[str], paths: list[Path], job: Path, manifest: dict) -> None:
    entry = manifest["stages"].get(name)
    if entry and entry.get("status") == "completed":
        for path in paths:
            if not path.is_file() or sha256_file(path) != entry["outputs"].get(str(path.relative_to(job))):
                raise RuntimeError(f"チェックポイントが変更されています: {path}。別jobで再実行してください。")
        print(f"[{name}] 完了済みの結果を利用", flush=True)
        return
    started = time.monotonic()
    entry = {"status": "running", "started_at": utc_now()}
    manifest["stages"][name] = entry
    write_json(job / "run.json", manifest)
    print(f"[{name}] 開始: {STAGE_LABELS.get(name, name)}（詳細: logs/{name}.log）", flush=True)
    stopped = threading.Event()
    samples: list[tuple[float, float]] = []

    def monitor():
        next_report = STAGE_HEARTBEAT_SECONDS
        while not stopped.is_set():
            elapsed = time.monotonic() - started
            used = gpu_used_mib()
            if used is not None:
                samples.append((elapsed, used))
            if elapsed >= next_report:
                gpu_text = f" / GPU {used:.0f} MiB" if used is not None else ""
                print(f"[{name}] 実行中: {elapsed:.0f} 秒{gpu_text}", flush=True)
                next_report += STAGE_HEARTBEAT_SECONDS
            stopped.wait(1.0)

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    log_path = job / f"logs/{name}.log"
    code = -1
    try:
        # Redact tokens before logs reach disk; invoke arguments directly, never through a shell.
        with log_path.open("w", encoding="utf-8") as log:
            proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, encoding="utf-8", errors="replace", bufsize=1)
            try:
                assert proc.stdout is not None
                stream = proc.stdout
                try:
                    for line in stream:
                        safe = redact(line)
                        log.write(safe)
                        log.flush()
                        stripped = safe.strip()
                        # WhisperX 3.8.x emits "Progress: xx.xx%..." for ASR/alignment.
                        if stripped.startswith("Progress:"):
                            print(f"[{name}] {stripped}", flush=True)
                finally:
                    stream.close()
                code = proc.wait()
            except BaseException:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                raise
    finally:
        stopped.set()
        thread.join(timeout=4)
        entry["elapsed_seconds"] = round(time.monotonic() - started, 3)
        entry["gpu_board_peak_mib_sampled"] = max((x[1] for x in samples), default=None)
        write_text(job / f"logs/{name}.gpu.csv", "elapsed_seconds,board_memory_used_mib\n" +
                   "".join(f"{a:.3f},{b:.0f}\n" for a, b in samples))
        entry["status"] = "completed" if code == 0 and all(p.is_file() for p in paths) else "failed"
        if entry["status"] == "completed":
            entry["outputs"] = {str(p.relative_to(job)): sha256_file(p) for p in paths}
        write_json(job / "run.json", manifest)
    if entry["status"] != "completed":
        tail = _log_tail(log_path)
        if tail:
            print(f"[{name}] 失敗。ログ末尾:\n--- {log_path} ---\n{tail}\n--- end ---", file=sys.stderr, flush=True)
        raise RuntimeError(f"{name}が失敗しました（exit={code}）。{log_path} を確認してください。失敗を成功として扱いません。")
    print(f"[{name}] 完了: {entry['elapsed_seconds']:.1f} 秒", flush=True)


def pipeline(input_path: Path, job: Path) -> None:
    pipeline_started = time.monotonic()
    job.mkdir(parents=True, exist_ok=True)
    for name in ("work", "logs"):
        (job / name).mkdir(exist_ok=True)
    s = settings(job)
    source = {"name": input_path.name, "sha256": sha256_file(input_path),
              "size_bytes": input_path.stat().st_size}
    implementation = sha256_json({p.name: sha256_file(p) for p in Path(__file__).parent.glob("*.py")})
    versions = installed_versions()
    fingerprint = sha256_json({"source": source, "settings": s, "package": __version__,
                               "implementation": implementation, "versions": versions})
    run_path = job / "run.json"
    if run_path.exists():
        manifest = read_json(run_path)
        if manifest["fingerprint"] != fingerprint:
            raise ValueError("入力・設定・パッケージ版が既存jobと異なります。新しいjob IDを使ってください。")
    else:
        manifest = {"schema_version": "1.0", "fingerprint": fingerprint, "created_at": utc_now(),
                    "source": source, "settings": s, "versions": versions,
                    "implementation_sha256": implementation, "stages": {}}
        write_json(run_path, manifest)
        freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True)
        write_text(job / "environment.freeze.txt", freeze.stdout)
        baked = Path("/opt/meeting-build.freeze.txt")
        if baked.exists():
            shutil.copyfile(baked, job / "image-build.freeze.txt")
    if not (job / "transcript.raw.json").exists():
        token = os.getenv("HF_TOKEN", "").strip()
        if not token or token in {"hf_REPLACE_ME", "YOUR_HF_TOKEN"}:
            raise ValueError(".env のHF_TOKENを設定し、Community-1の利用条件に同意してください。")
        from huggingface_hub import hf_hub_download
        # Check gated access before spending time transcribing the whole file.
        hf_hub_download(s["diarization_model"], "config.yaml", token=token)
    commands = [
        ("prepare", [sys.executable, "-m", "meeting_audio.worker", "_prepare", "--job", str(job), "--input", str(input_path)],
         [job / "audio.wav", job / "audio.meta.json"]),
        ("asr", [sys.executable, "-m", "meeting_audio.worker", "_asr", "--job", str(job)], [job / "work/asr.json"]),
        ("align", [sys.executable, "-m", "meeting_audio.worker", "_align", "--job", str(job)], [job / "work/aligned.json"]),
        ("diarize", [sys.executable, "-m", "meeting_audio.worker", "_diarize", "--job", str(job)], [job / "work/diarization.json"]),
    ]
    total_stages = len(commands)
    for index, (name, command, outputs) in enumerate(commands, start=1):
        print(f"\n=== {index}/{total_stages}: {STAGE_LABELS.get(name, name)} ===", flush=True)
        run_stage(name, command, outputs, job, manifest)
        if name == "prepare" and (job / "audio.meta.json").is_file():
            duration = read_json(job / "audio.meta.json").get("duration_seconds")
            if isinstance(duration, (int, float)):
                print(f"[prepare] 音声長: {duration / 60:.1f} 分", flush=True)
    if sha256_file(input_path) != source["sha256"]:
        raise RuntimeError("処理中に入力が変更されました。結果を採用しません。")
    raw_path = job / "transcript.raw.json"
    if raw_path.exists():
        if sha256_file(raw_path) != manifest.get("transcript_raw_sha256"):
            raise RuntimeError("原文ファイルのハッシュが一致しません。上書きせず停止します。")
    else:
        duration = read_json(job / "audio.meta.json")["duration_seconds"]
        t = normalize(read_json(job / "work/aligned.json"), read_json(job / "work/diarization.json"), duration, source)
        write_json(raw_path, t)
        manifest["transcript_raw_sha256"] = sha256_file(raw_path)
        write_json(run_path, manifest)
    if not (job / "transcript.json").exists():
        t = read_json(raw_path)
        write_json(job / "transcript.json", t)
    t = read_json(job / "transcript.json")
    write_text(job / "transcript.md", readable_transcript_markdown(
        t, configured_num_speakers=s["num_speakers"]))
    write_text(job / "transcript.audit.md", audit_transcript_markdown(t))
    if not (job / "corrections.template.json").exists():
        write_json(job / "corrections.template.json", {"reviewer": "", "speaker_names": {}, "changes": []})
    refs = {}
    hub = Path(os.getenv("HF_HOME", "/cache/huggingface")) / "hub"
    for ref in hub.glob("models--*/refs/*"):
        if ref.is_file():
            refs[str(ref.relative_to(hub))] = ref.read_text().strip()
    write_json(job / "model-cache-refs.json", refs)
    manifest["status"] = "transcribed"
    manifest["finished_at"] = utc_now()
    write_json(run_path, manifest)
    total_elapsed = time.monotonic() - pipeline_started
    print(f"\n文字起こし完了: {job / 'transcript.md'}", flush=True)
    print(f"総処理時間: {total_elapsed:.1f} 秒", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["doctor", "transcribe", "_prepare", "_asr", "_align", "_diarize"])
    parser.add_argument("--job", type=Path)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "doctor":
            doctor(args.output)
        elif args.command == "transcribe":
            if not args.job or not args.input:
                parser.error("--job と --input が必要です。")
            pipeline(args.input, args.job)
        elif args.command == "_prepare":
            preprocess(args.input, args.job)
        else:
            {"_asr": asr, "_align": align, "_diarize": diarize}[args.command](args.job)
        return 0
    except Exception:
        print(redact(traceback.format_exc()), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
