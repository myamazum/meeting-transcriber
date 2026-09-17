# v0.2.0 変更履歴

作成日: 2026-09-16

## 修正

- WhisperX ASRのVADを `silero` 固定から `pyannote` へ変更。Silero初回取得時の `torch.hub` / GitHub API rate limitによる403を回避。
- Dockerへ `libpython3.12t64` を追加し、TorchCodecネイティブロードをビルド時に検査。
- `doctor` にTorchCodecネイティブロード結果を追加。
- 各処理段階の名称、10秒ごとの経過時間/GPUメモリ、WhisperXの進捗率を端末へ表示。
- 処理失敗時に該当stageログ末尾を端末へ表示。
- パッケージ版数を0.2.0へ更新。

## 非変更

- Codex議事録生成 (`minutes.py`, `minutes`, `run`) を保持。
- `prompts/minutes.ja.md` と `schemas/minutes.schema.json` を保持。
- 校正、根拠発言ID検査、外部送信の明示許可、Codex関連テストを保持。
- ASRモデル、量子化、batch size、話者分離モデルなどの初期設定は変更なし。

## 既知事項

- 実機Docker/GPUでの最終確認は対象PC上で実施する。
- v0.1.0で失敗したjobはコード指紋が変わるため、新しいjob IDで再試験する。
