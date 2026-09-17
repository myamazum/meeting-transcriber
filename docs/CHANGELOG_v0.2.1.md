# v0.2.1 change log

基底: v0.2.0-r2

## 変更

- `src/meeting_audio/render.py` を追加し、canonical transcriptと表示処理を分離。
- `transcript.json` / `transcript.raw.json` / U IDの仕様は変更しない。
- `transcript.md` では同一話者の近接発話を表示時のみ連結。
- 短いUNKNOWN bridgeを保守的条件で前後の同一話者へ表示上のみ吸収。
- `--speakers 1` のjobではUNKNOWNを唯一の既知話者として表示。
- `transcript.audit.md` を新設し、従来相当のU ID単位表示と要確認フラグを保持。
- `transcript.md` に全U ID anchorを保持し、既存のCodex議事録のevidence linkを維持。
- 校正後も可読版・詳細確認版の両Markdownを再生成。
- パッケージ版、Compose image tag、関連文書を0.2.1へ更新。

## 変更していないもの

- WhisperX / pyannote / Torch / CUDA等の依存バージョン。
- ASR、alignment、diarization、canonical normalizationの処理。
- transcript schema_version 1.0。
- 校正JSONの形式。
- Codex議事録機能、minutes schema、evidence IDの意味。
