# Codexへ渡す実機調整指示

対象: meeting-transcriber-rtx2070 v1.0.0。必要なGPU: NVIDIA GPU（VRAM 8GB以上）。動作確認環境: RTX 2070（8GB VRAM）。

この文書は構成の新規提案を求めるものではない。同梱実装を最小限修正し、MPEGから日本語話者付き文字起こし、必要な校正、議事録案までを実機で成立させるための指示である。


## 既に反映済みの修正

- ASR VADは `pyannote`。Silero/`torch.hub` を再導入しない。
- DockerはTorchCodecのネイティブロードをビルド時に確認する。
- workerは段階表示、10秒ごとの経過時間/GPUメモリ、WhisperX進捗率、失敗時ログ末尾を表示する。
- Codex議事録機能はv0.1.0から保持している。ASR障害対応を理由に削除・再設計しない。

## 1. 使用するCodex設定

利用者が使える「5.5 terra／高」を選択する。表示名を公開APIモデルID、Azureデプロイ名、プロファイル名へ勝手に置き換えない。既存の認証・エンドポイント設定を保持する。

`AGENTS.md` → `docs/VALIDATION.md` → `docs/SETUP.md` → `docs/DESIGN_AND_IMPLEMENTATION.md` の順に読む。

## 2. 変更しない範囲

GUI、FastAPI、DB、ジョブサーバー、MCP、リアルタイム録音、複数ASR方式は追加しない。Dockerを主経路とし、pixi環境を重複して作らない。GPUモデルの逐次プロセス実行、原文保持、根拠ID、外部送信の明示許可を維持する。

人名・数値・否定・決定事項を「文章として自然だから」という理由で校正しない。実録音を音源とする品質評価を、人工JSONや模擬CodexのPASSで代用しない。

## 3. 実施順序

### A. ホスト確認と現状保存

Docker、Compose、NVIDIAドライバ、GPU名、VRAM、RAM、OS/WSL、ホストPython、Codex CLIの実際のバージョンを記録する。`.env` の内容、HF_TOKEN、認証ファイルは表示しない。既存のROS、CUDA、Python環境を無断で変更しない。

`bash scripts/test.sh` を実行し、初期結果を保存する。FFmpeg未導入でデコード試験がSKIPされた場合は明示する。

### B. Dockerビルド

`./meeting build` を実行する。失敗時は依存解決・import・OSライブラリのどこで止まるかを特定する。

特にTorch/torchaudio/torchvisionの組合せ、cu128、CTranslate2とcuDNN、pyannote.audio 4系とtorchcodec、transformersとhuggingface-hubの関係を確認する。必要な箇所だけ変更し、`requirements-gpu.txt` と `constraints-gpu.txt` の整合を保つ。

全パッケージを最新版にする、ホストへpipで混在インストールする、`--no-deps` で矛盾を隠す、TLS検証を無効にする、といった回避をしない。

### C. GPUとモデルAPIの確認

`./meeting doctor` を実行し、CUDA行列演算と `int8_float16` の対応を確認する。doctorの成功を日本語推論の成功と取り違えない。

モデル規約同意・トークンが不足する場合は利用者に必要事項を伝え、その制限を回避しない。HF_TOKENをログへ転記しない。

### D. 2〜5分の実録音による文字起こし

利用者が指定し、利用を許可した録音だけを使う。

```bash
./meeting transcribe input/meeting.mpeg --job trial001 --speakers 2
```

人数が分からなければ `--speakers` を省略する。上の「2」は例であり実録音に合わせる。

ASR、alignment、diarizationの成否とメモリを別々に記録する。OOM時はまずbatch_sizeを2から1へ下げる。alignmentが原因ならCPUで確認する。diarizationが原因ならsegmentation/embeddingのバッチを下げる。設定変更後は別job IDで実行する。

`work/asr.json` と `transcript.raw.json` の空白以外の文字列保持、発言順、時刻範囲、話者切替、UNKNOWNの扱いを確認する。日本語のalignmentによる数字・記号の欠落があれば、自動的に捨てるのではなく原文保持規則を保って修正する。

### E. 校正と議事録

原音に照らして必要な校正がある場合は `docs/REVIEW.md` の形式で記録する。議事録送信は利用者が許可した場合にのみ行う。

```bash
./meeting minutes out/trial001 --allow-cloud
./meeting check out/trial001
```

CLIの引数が利用者のCodex版と違う場合、`codex exec --help` を確認して `minutes.py` の呼出し部分だけ修正する。read-only、構造化出力、発言ID検査を維持し、権限を無制限にしない。実際に使えるモデルIDが分からない場合、表示名から発明しない。

### F. 受入と保存

短い録音の確認後、10〜60分程度の録音を1本処理する。これは推奨される検証順序であり、処理可能な録音長を実証済みという意味ではない。100,000文字制限に達したら切捨てず、実際のモデル上限と入力サイズを確認する。今回の範囲を超える階層要約は無断で追加しない。

`docs/LOCAL_VALIDATION.md` を新しく作り、次の結果を埋める。

| 確認事項 | 必要な記録 |
|---|---|
| ホスト | OS、RAM、GPU、ドライバ、WSL設定の関連部分 |
| Docker | ビルド成功、イメージID、pip check、依存の実際のfreeze |
| CUDA | doctor結果と演算成功 |
| ASR | 使用録音長、モデル、量子化、batch、成否、時間 |
| Alignment | 文字列保持、時刻の明らかな異常、成否 |
| 話者分離 | 実際の話者数、推定話者数、切替・重なりの確認箇所 |
| 校正 | 数値・人名・否定・決定事項の確認結果と修正箇所 |
| Codex | 使用プロファイル、実際のCLI版、接続成功。秘密情報は含めない |
| 議事録 | 提案と決定の区別、担当・期限の推測がないこと、全根拠ID有効 |
| 異常系 | 再開、JSON不正、校正後の古い議事録検出、失敗時停止 |

実機受入後に依存一覧とモデル参照を保存する。モデル重量や録音を新しい配布ZIPに含める前に、ライセンス・機密性・サイズを利用者と確認する。

## 4. 最終報告

変更ファイルと理由、実行した試験、実測した数値、未実施・未解決項目を分けて報告する。「動くはず」「公式のベンチマーク上は高速」を実機の成功として記載しない。

## 5. 最初に貼り付ける指示

```text
このディレクトリのAGENTS.mdとdocs/CODEX_TASK.mdを読み、既存実装を使って
VRAM 8GB以上のNVIDIA GPUで、MPEGから日本語話者付き文字起こし、議事録案まで
動作させてください。構成の作り直しや多機能化はしないでください。

最初にGPU不要テストを実行し、Docker build、doctor、短い実録音の順に確認してください。
依存やAPIの不一致があれば必要なファイルだけ修正し、根拠と検証結果を記録してください。
音声モデルは別プロセスで順番に実行し、原文を保持し、議事録の根拠発言IDを検査してください。
HF_TOKENや認証情報を表示しないでください。実録音と文字起こしを外部送信する処理は、
私が許可した場合だけ実行してください。未実施試験を成功扱いにしないでください。
最後にdocs/LOCAL_VALIDATION.mdへ実機での結果をまとめてください。
```
