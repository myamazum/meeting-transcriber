from __future__ import annotations

import copy
import json
import os
import subprocess
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from meeting_audio.common import (ROOT, read_json, safe_job_id, sha256_file,
                                  stamp, validate_settings, validate_transcript, write_json)
from meeting_audio.minutes import (check_job, generate_minutes, prepare_request,
                                   render_minutes, validate_minutes)
from meeting_audio.normalize import IntervalIndex, normalize, timed_pieces, transcript_markdown
from meeting_audio.render import (audit_transcript_markdown, build_readable_blocks,
                                  readable_transcript_markdown)
from meeting_audio.review import apply_corrections, corrected_transcript
from meeting_audio.worker import STAGE_HEARTBEAT_SECONDS, preprocess, run_stage


def sample_transcript():
    return {"schema_version": "1.0", "language": "ja", "duration_seconds": 20.0,
            "review_status": "unreviewed", "source": {"name": "EXAMPLE_NOT_REAL_AUDIO.mpeg"},
            "speakers": {"SPEAKER_00": None, "SPEAKER_01": None},
            "utterances": [
                {"id": "U000001", "start": 0.0, "end": 4.0, "speaker": "SPEAKER_00",
                 "text": "今日は録音処理の試験について確認します。", "flags": []},
                {"id": "U000002", "start": 4.2, "end": 8.0, "speaker": "SPEAKER_01",
                 "text": "最初に五分間の録音で確認する案を提案します。", "flags": []},
                {"id": "U000003", "start": 8.2, "end": 12.0, "speaker": "SPEAKER_00",
                 "text": "では、最初は五分間で試験することにします。", "flags": []},
                {"id": "U000004", "start": 12.2, "end": 17.0, "speaker": "SPEAKER_01",
                 "text": "結果の確認は私が担当します。期限はまだ決めていません。", "flags": []}]}


def sample_minutes():
    return {"summary": [{"text": "録音処理の試験について確認した。", "evidence_ids": ["U000001"]}],
            "discussions": [{"text": "最初に五分間の録音で確認する案が提案された。", "evidence_ids": ["U000002"]}],
            "decisions": [{"text": "最初は五分間で試験する。", "evidence_ids": ["U000003"]}],
            "actions": [{"task": "試験結果を確認する。", "owner": "SPEAKER_01", "deadline": None, "evidence_ids": ["U000004"]}],
            "open_issues": [{"text": "結果確認の期限は未定。", "evidence_ids": ["U000004"]}]}


def sample_patch():
    return {"reviewer": "TEST_ONLY", "speaker_names": {}, "changes": [
        {"id": "U000003", "original_text": "では、最初は五分間で試験することにします。",
         "corrected_text": "では、最初は5分間で試験することにします。", "speaker": None,
         "reason": "例示: 表記統一。実音声確認の結果ではありません。"}]}


class CommonTests(unittest.TestCase):
    def test_timestamp(self):
        self.assertEqual(stamp(3661.125), "01:01:01.125")
        self.assertEqual(stamp(59.9996), "00:01:00.000")

    def test_path_traversal_rejected(self):
        for value in ("../other", "a/b", "a b", "-x", "", "a;rm"):
            with self.assertRaises(ValueError):
                safe_job_id(value)

    def test_settings_default(self):
        validate_settings(read_json(ROOT / "config/settings.json"))

    def test_cloud_diarizer_rejected(self):
        s = read_json(ROOT / "config/settings.json")
        s["diarization_model"] = "pyannote/speaker-diarization-precision-2"
        with self.assertRaises(ValueError):
            validate_settings(s)

    def test_speaker_constraint_conflict(self):
        s = read_json(ROOT / "config/settings.json")
        s.update(num_speakers=2, min_speakers=1)
        with self.assertRaises(ValueError):
            validate_settings(s)

    def test_zero_batch_rejected(self):
        s = read_json(ROOT / "config/settings.json")
        s["batch_size"] = 0
        with self.assertRaises(ValueError):
            validate_settings(s)

    def test_atomic_json_roundtrip(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "a.json"
            write_json(p, {"text": "日本語"})
            self.assertEqual(read_json(p), {"text": "日本語"})

    def test_nan_not_serialized(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError):
                write_json(Path(temp) / "a.json", {"n": float("nan")})

    def test_valid_transcript(self):
        validate_transcript(sample_transcript())

    def test_duplicate_id_rejected(self):
        t = sample_transcript()
        t["utterances"][1]["id"] = t["utterances"][0]["id"]
        with self.assertRaises(ValueError):
            validate_transcript(t)

    def test_nonfinite_time_rejected(self):
        t = sample_transcript()
        t["utterances"][0]["end"] = float("nan")
        with self.assertRaises(ValueError):
            validate_transcript(t)

    def test_undefined_speaker_rejected(self):
        t = sample_transcript()
        t["utterances"][0]["speaker"] = "MISSING"
        with self.assertRaises(ValueError):
            validate_transcript(t)


class AlignmentTests(unittest.TestCase):
    def test_interval_assignment(self):
        i = IntervalIndex([{"start": 0, "end": 5, "speaker": "A"}])
        self.assertEqual(i.assign(1, 2)[0], "A")
        self.assertEqual(i.assign(7, 8)[0], "UNKNOWN")

    def test_ambiguity_not_invented(self):
        i = IntervalIndex([{"start": 0, "end": 1, "speaker": "A"}, {"start": 1, "end": 2, "speaker": "B"}])
        self.assertEqual(i.assign(0, 2)[0], "UNKNOWN")

    def test_sparse_coverage_is_unknown(self):
        i = IntervalIndex([{"start": 0, "end": .1, "speaker": "A"}])
        self.assertEqual(i.assign(0, 5)[0], "UNKNOWN")

    def test_overlap_detection(self):
        i = IntervalIndex([{"start": 0, "end": 3, "speaker": "A"}, {"start": 2, "end": 4, "speaker": "B"}])
        self.assertTrue(i.overlaps_speech(2, 3))
        self.assertFalse(i.overlaps_speech(0, 1))

    def test_long_nested_interval_index(self):
        rows = [{"start": 0, "end": 100, "speaker": "A"}, {"start": 1, "end": 2, "speaker": "B"}]
        self.assertEqual(len(IntervalIndex(rows).query(50, 51)), 1)

    def test_mixed_japanese_english_preserved(self):
        seg = {"text": "ROS 2 の仕様です。", "start": 0, "end": 4,
               "words": [{"word": "ROS", "start": 0, "end": 1}, {"word": "2", "start": 1, "end": 2},
                         {"word": "の仕様です。", "start": 2, "end": 4}]}
        pieces = timed_pieces(seg)
        self.assertEqual("".join(p["text"] for p in pieces), seg["text"])

    def test_unaligned_digit_falls_back_without_loss(self):
        seg = {"text": "費用は500円です。", "start": 0, "end": 3,
               "words": [{"word": "費用は", "start": 0, "end": 1}, {"word": "500"}, {"word": "円です。", "start": 2, "end": 3}]}
        self.assertIsNone(timed_pieces(seg))
        t = normalize({"segments": [seg]}, {"regular": [], "exclusive": []}, 4, {})
        self.assertEqual(t["utterances"][0]["text"], seg["text"])
        self.assertIn("word_alignment_incomplete", t["utterances"][0]["flags"])

    def test_unmatched_tokens_fall_back(self):
        seg = {"text": "原文", "start": 0, "end": 1, "words": [{"word": "異なる文", "start": 0, "end": 1}]}
        self.assertIsNone(timed_pieces(seg))

    def test_turn_split_without_text_loss(self):
        seg = {"text": "はい。了解です。", "start": 0, "end": 3,
               "words": [{"word": "はい。", "start": 0, "end": 1}, {"word": "了解です。", "start": 1.1, "end": 3}]}
        rows = [{"start": 0, "end": 1, "speaker": "A"}, {"start": 1.1, "end": 3, "speaker": "B"}]
        t = normalize({"segments": [seg]}, {"regular": rows, "exclusive": rows}, 4, {})
        self.assertEqual([u["speaker"] for u in t["utterances"]], ["A", "B"])
        self.assertEqual("".join(u["text"] for u in t["utterances"]), seg["text"])

    def test_empty_asr_stays_empty(self):
        t = normalize({"segments": []}, {"regular": [], "exclusive": []}, 4, {})
        self.assertEqual(t["utterances"], [])

    def test_out_of_range_alignment_stops(self):
        with self.assertRaises(ValueError):
            normalize({"segments": [{"text": "不正", "start": 0, "end": 100}]}, {"regular": [], "exclusive": []}, 1, {})

    def test_markdown_contains_evidence_anchor(self):
        md = transcript_markdown(sample_transcript())
        self.assertIn('<a id="U000001"></a>', md)


class ReadableRenderTests(unittest.TestCase):
    def make_bridge_transcript(self):
        return {"schema_version": "1.0", "language": "ja", "duration_seconds": 30.0,
                "review_status": "unreviewed", "source": {"name": "example.m4a"},
                "speakers": {"SPEAKER_00": None, "SPEAKER_01": None, "UNKNOWN": None},
                "utterances": [
                    {"id": "U000001", "start": 0.0, "end": 2.0, "speaker": "SPEAKER_00",
                     "text": "進めていま", "flags": []},
                    {"id": "U000002", "start": 2.0, "end": 2.3, "speaker": "UNKNOWN",
                     "text": "す。", "flags": ["speaker_ambiguous"]},
                    {"id": "U000003", "start": 2.4, "end": 5.0, "speaker": "SPEAKER_00",
                     "text": "次の説明です。", "flags": []}]}

    def test_same_speaker_is_grouped_for_readability(self):
        t = self.make_bridge_transcript()
        blocks = build_readable_blocks(t)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0]["ids"], ["U000001", "U000002", "U000003"])
        self.assertEqual(blocks[0]["text"], "進めています。次の説明です。")

    def test_bridge_does_not_change_canonical_transcript(self):
        t = self.make_bridge_transcript()
        original = copy.deepcopy(t)
        readable_transcript_markdown(t)
        self.assertEqual(t, original)

    def test_unknown_between_different_speakers_is_not_absorbed(self):
        t = self.make_bridge_transcript()
        t["utterances"][2]["speaker"] = "SPEAKER_01"
        blocks = build_readable_blocks(t)
        self.assertEqual([b["speaker"] for b in blocks], ["SPEAKER_00", "UNKNOWN", "SPEAKER_01"])

    def test_overlap_unknown_is_not_absorbed(self):
        t = self.make_bridge_transcript()
        t["utterances"][1]["flags"].append("overlapping_speech")
        blocks = build_readable_blocks(t)
        self.assertEqual([b["speaker"] for b in blocks], ["SPEAKER_00", "UNKNOWN", "SPEAKER_00"])

    def test_long_unknown_is_not_absorbed(self):
        t = self.make_bridge_transcript()
        t["utterances"][1].update(start=2.0, end=5.0, text="これは長い未割当区間なので自動吸収しません。")
        t["utterances"][2].update(start=5.1, end=8.0)
        blocks = build_readable_blocks(t)
        self.assertEqual([b["speaker"] for b in blocks], ["SPEAKER_00", "UNKNOWN", "SPEAKER_00"])

    def test_single_speaker_mode_displays_all_unknown_as_sole_speaker(self):
        t = self.make_bridge_transcript()
        t["speakers"] = {"SPEAKER_00": None, "UNKNOWN": None}
        t["utterances"][1].update(start=2.0, end=8.0, text="長いUNKNOWNも単一話者指定では表示上だけ同じ話者です。")
        t["utterances"][2].update(start=8.1, end=10.0)
        blocks = build_readable_blocks(t, configured_num_speakers=1)
        self.assertTrue(all(b["speaker"] == "SPEAKER_00" for b in blocks))
        self.assertEqual(t["utterances"][1]["speaker"], "UNKNOWN")

    def test_readable_markdown_retains_every_evidence_anchor(self):
        t = self.make_bridge_transcript()
        md = readable_transcript_markdown(t)
        for u in t["utterances"]:
            self.assertIn(f'<a id="{u["id"]}"></a>', md)

    def test_audit_markdown_retains_flags_and_unknown(self):
        t = self.make_bridge_transcript()
        md = audit_transcript_markdown(t)
        self.assertIn("speaker_ambiguous", md)
        self.assertIn("UNKNOWN", md)
        self.assertIn("U000002", md)

    def test_block_limits_prevent_overlong_merge(self):
        t = self.make_bridge_transcript()
        t["utterances"] = [
            {"id": "U000001", "start": 0.0, "end": 30.0, "speaker": "SPEAKER_00",
             "text": "A" * 200, "flags": []},
            {"id": "U000002", "start": 30.1, "end": 46.0, "speaker": "SPEAKER_00",
             "text": "B" * 100, "flags": []},
        ]
        t["duration_seconds"] = 50.0
        blocks = build_readable_blocks(t)
        self.assertEqual(len(blocks), 2)

    def test_existing_minutes_links_have_targets_in_readable_markdown(self):
        t = sample_transcript()
        md = readable_transcript_markdown(t)
        minutes = render_minutes(sample_minutes(), t)
        for uid in ["U000001", "U000002", "U000003", "U000004"]:
            self.assertIn(f"transcript.md#{uid}", minutes)
            self.assertIn(f'<a id="{uid}"></a>', md)


class ReviewTests(unittest.TestCase):
    def test_raw_object_is_not_mutated(self):
        raw = sample_transcript()
        original = copy.deepcopy(raw)
        edited = corrected_transcript(raw, sample_patch())
        self.assertEqual(raw, original)
        self.assertIn("5分間", edited["utterances"][2]["text"])

    def test_original_text_mismatch_stops(self):
        patch_data = sample_patch()
        patch_data["changes"][0]["original_text"] = "違う原文"
        with self.assertRaises(ValueError):
            corrected_transcript(sample_transcript(), patch_data)

    def test_unknown_name_not_identified(self):
        t = sample_transcript()
        t["speakers"]["UNKNOWN"] = None
        change = sample_patch()
        change["speaker_names"] = {"UNKNOWN": "推定された人物"}
        with self.assertRaises(ValueError):
            corrected_transcript(t, change)

    def test_duplicate_correction_stops(self):
        p = sample_patch()
        p["changes"].append(p["changes"][0])
        with self.assertRaises(ValueError):
            corrected_transcript(sample_transcript(), p)

    def test_raw_file_is_unchanged(self):
        with tempfile.TemporaryDirectory() as temp:
            job = Path(temp)
            write_json(job / "transcript.raw.json", sample_transcript())
            original = sha256_file(job / "transcript.raw.json")
            write_json(job / "patch.json", sample_patch())
            apply_corrections(job, job / "patch.json")
            self.assertEqual(sha256_file(job / "transcript.raw.json"), original)
            self.assertTrue((job / "corrections.applied.json").exists())


class MinutesTests(unittest.TestCase):
    def test_schema_and_references(self):
        validate_minutes(sample_minutes(), sample_transcript())

    def test_missing_reference_rejected(self):
        m = sample_minutes()
        m["decisions"][0]["evidence_ids"] = ["U999999"]
        with self.assertRaises(ValueError):
            validate_minutes(m, sample_transcript())

    def test_no_evidence_rejected(self):
        m = sample_minutes()
        m["decisions"][0]["evidence_ids"] = []
        with self.assertRaises(ValueError):
            validate_minutes(m, sample_transcript())

    def test_undefined_json_field_rejected(self):
        m = sample_minutes()
        m["invented_date"] = "2026-09-16"
        with self.assertRaises(ValueError):
            validate_minutes(m, sample_transcript())

    def test_nullable_owner_and_deadline(self):
        m = sample_minutes()
        m["actions"][0]["owner"] = None
        validate_minutes(m, sample_transcript())
        self.assertIn("担当: 未確認", render_minutes(m, sample_transcript()))

    def test_cloud_consent_required_before_processing(self):
        with patch("meeting_audio.minutes.subprocess.run") as run:
            with self.assertRaises(ValueError):
                generate_minutes(Path("does-not-exist"), allow_cloud=False)
            run.assert_not_called()

    def test_request_omits_source_file_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            job = Path(temp)
            write_json(job / "transcript.json", sample_transcript())
            request = prepare_request(job)
            self.assertNotIn("EXAMPLE_NOT_REAL_AUDIO.mpeg", request)
            self.assertIn("U000004", request)

    def test_long_transcript_not_truncated(self):
        with tempfile.TemporaryDirectory() as temp:
            job = Path(temp)
            write_json(job / "transcript.json", sample_transcript())
            with patch("meeting_audio.minutes.MAX_INPUT_CHARS", 10):
                with self.assertRaises(ValueError):
                    prepare_request(job)

    def test_empty_transcript_not_sent(self):
        with tempfile.TemporaryDirectory() as temp:
            job = Path(temp)
            t = sample_transcript()
            t["utterances"] = []
            write_json(job / "transcript.json", t)
            with self.assertRaises(ValueError):
                generate_minutes(job, allow_cloud=True)

    def fake_codex(self, directory: Path, result: dict, code: int = 0) -> Path:
        script = directory / "codex"
        text = f'''#!{sys.executable}
import json, os, pathlib, sys
if '--version' in sys.argv:
    print('FAKE-CODEX-FOR-LOCAL-TEST-ONLY')
    raise SystemExit(0)
assert 'HF_TOKEN' not in os.environ
assert '--sandbox' in sys.argv and sys.argv[sys.argv.index('--sandbox')+1] == 'read-only'
assert '--skip-git-repo-check' in sys.argv
assert sys.stdin.read()
if {code}:
    raise SystemExit({code})
path=pathlib.Path(sys.argv[sys.argv.index('--output-last-message')+1])
path.write_text({json.dumps(json.dumps(result, ensure_ascii=False))}, encoding='utf-8')
'''
        script.write_text(text)
        script.chmod(0o755)
        return script

    def test_mock_codex_integration_and_stale_detection(self):
        with tempfile.TemporaryDirectory() as temp:
            job = Path(temp) / "job"
            job.mkdir()
            write_json(job / "transcript.json", sample_transcript())
            fake = self.fake_codex(Path(temp), sample_minutes())
            with patch("meeting_audio.minutes.shutil.which", return_value=str(fake)), patch.dict(os.environ, {"HF_TOKEN": "hf_SECRET"}):
                generate_minutes(job, allow_cloud=True)
            self.assertEqual(check_job(job)["minutes"], "STRUCTURE_AND_REFERENCES_PASS_DRAFT")
            t = sample_transcript()
            t["utterances"][0]["text"] += "校正"
            write_json(job / "transcript.json", t)
            with self.assertRaises(ValueError):
                check_job(job)

    def test_mock_codex_failure_preserves_transcript(self):
        with tempfile.TemporaryDirectory() as temp:
            job = Path(temp) / "job"
            job.mkdir()
            write_json(job / "transcript.json", sample_transcript())
            before = sha256_file(job / "transcript.json")
            fake = self.fake_codex(Path(temp), {}, code=5)
            with patch("meeting_audio.minutes.shutil.which", return_value=str(fake)):
                with self.assertRaises(RuntimeError):
                    generate_minutes(job, allow_cloud=True)
            self.assertFalse((job / "minutes.json").exists())
            self.assertEqual(sha256_file(job / "transcript.json"), before)

    def test_invalid_codex_json_not_promoted(self):
        with tempfile.TemporaryDirectory() as temp:
            job = Path(temp) / "job"
            job.mkdir()
            write_json(job / "transcript.json", sample_transcript())
            fake = self.fake_codex(Path(temp), {"incorrect": []})
            with patch("meeting_audio.minutes.shutil.which", return_value=str(fake)):
                with self.assertRaises(RuntimeError):
                    generate_minutes(job, allow_cloud=True)
            self.assertFalse((job / "minutes.json").exists())
            self.assertTrue((job / "minutes.invalid-response.txt").exists())


class ExecutionTests(unittest.TestCase):
    def test_stage_failure_is_not_completed(self):
        with tempfile.TemporaryDirectory() as temp:
            job = Path(temp)
            (job / "logs").mkdir()
            manifest = {"stages": {}}
            with patch("meeting_audio.worker.gpu_used_mib", return_value=None):
                with self.assertRaises(RuntimeError):
                    run_stage("bad", [sys.executable, "-c", "raise SystemExit(7)"], [job / "missing.json"], job, manifest)
            self.assertEqual(read_json(job / "run.json")["stages"]["bad"]["status"], "failed")

    def test_checkpoint_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            job = Path(temp)
            (job / "logs").mkdir()
            result = job / "a.txt"
            result.write_text("changed")
            m = {"stages": {"done": {"status": "completed", "outputs": {"a.txt": "different-hash"}}}}
            with self.assertRaises(RuntimeError):
                run_stage("done", [], [result], job, m)

    def test_stage_logs_redact_hf_tokens(self):
        with tempfile.TemporaryDirectory() as temp:
            job = Path(temp)
            (job / "logs").mkdir()
            result = job / "a.txt"
            cmd = [sys.executable, "-c", f"from pathlib import Path; print('hf_SECRET123'); Path({str(result)!r}).write_text('ok')"]
            m = {"stages": {}}
            with patch("meeting_audio.worker.gpu_used_mib", return_value=100):
                run_stage("ok", cmd, [result], job, m)
            self.assertNotIn("hf_SECRET123", (job / "logs/ok.log").read_text())
            self.assertIn("REDACTED", (job / "logs/ok.log").read_text())

    def test_progress_line_is_visible(self):
        with tempfile.TemporaryDirectory() as temp:
            job = Path(temp)
            (job / "logs").mkdir()
            result = job / "a.txt"
            cmd = [sys.executable, "-c",
                   f"from pathlib import Path; print('Progress: 25.00%...'); Path({str(result)!r}).write_text('ok')"]
            m = {"stages": {}}
            out = io.StringIO()
            with patch("meeting_audio.worker.gpu_used_mib", return_value=100), contextlib.redirect_stdout(out):
                run_stage("asr", cmd, [result], job, m)
            self.assertIn("[asr] Progress: 25.00%...", out.getvalue())

    def test_failure_prints_log_tail(self):
        with tempfile.TemporaryDirectory() as temp:
            job = Path(temp)
            (job / "logs").mkdir()
            m = {"stages": {}}
            err = io.StringIO()
            cmd = [sys.executable, "-c", "print('specific failure marker'); raise SystemExit(9)"]
            with patch("meeting_audio.worker.gpu_used_mib", return_value=None), contextlib.redirect_stderr(err):
                with self.assertRaises(RuntimeError):
                    run_stage("asr", cmd, [job / "missing"], job, m)
            self.assertIn("specific failure marker", err.getvalue())

    def test_worker_uses_pyannote_vad_not_silero(self):
        worker_source = (ROOT / "src/meeting_audio/worker.py").read_text(encoding="utf-8")
        self.assertIn('vad_method="pyannote"', worker_source)
        self.assertNotIn('vad_method="silero"', worker_source)

    def test_codex_minutes_feature_is_preserved(self):
        self.assertTrue((ROOT / "src/meeting_audio/minutes.py").is_file())
        self.assertTrue((ROOT / "prompts/minutes.ja.md").is_file())
        self.assertTrue((ROOT / "schemas/minutes.schema.json").is_file())
        cli_source = (ROOT / "src/meeting_audio/cli.py").read_text(encoding="utf-8")
        self.assertIn('sub.add_parser("minutes"', cli_source)
        self.assertIn('{"run", "transcribe"}', cli_source)

    @unittest.skipUnless(__import__('shutil').which('ffmpeg') and __import__('shutil').which('ffprobe'), 'FFmpeg is not installed')
    def test_real_mpeg_audio_extraction(self):
        # This tests decoding/container handling only, NOT Japanese ASR or diarization.
        with tempfile.TemporaryDirectory(prefix="会議 test ") as temp:
            directory = Path(temp)
            input_path = directory / "input with spaces.mpeg"
            proc = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
                                   "sine=frequency=440:duration=0.5", "-c:a", "mp2", "-f", "mpeg",
                                   str(input_path)], capture_output=True, check=False)
            self.assertEqual(proc.returncode, 0, proc.stderr.decode())
            job = directory / "job"
            (job / "work").mkdir(parents=True)
            preprocess(input_path, job)
            metadata = read_json(job / "audio.meta.json")
            self.assertEqual(metadata["sample_rate"], 16000)
            self.assertEqual(metadata["channels"], 1)
            self.assertGreater(metadata["duration_seconds"], 0.4)


if __name__ == "__main__":
    unittest.main()
