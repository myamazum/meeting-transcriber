# meeting-transcriber

音声・動画ファイルから、日本語の話者付き文字起こしを作成するCLIツールです。WhisperX / faster-whisperで音声認識と時刻整合、pyannote Community-1で話者区分（誰がいつ話したかの推定）を行います。

作成者: Mitsuhiro Yamazumi

- MPEG・MP3・MP4・M4A・WAVなど、FFmpegで読み込めるファイルに対応
- 話者ID・時刻・発言ID付きの文字起こしをJSON / Markdownで出力
- 自動認識の原文を保持し、本文・話者の校正と話者名の設定に対応
- 任意でCodex CLIを使い、根拠発言へのリンク付き議事録案を生成

話者区分は発言区間の推定であり、声からの実名特定や、重なった声の音源分離は行いません。

## 必要環境

- Linux x86_64（Ubuntuなど）、またはWindows + WSL2 Ubuntu
- NVIDIA GPU（VRAM 8GB以上）・対応ドライバ、GPUを利用できるDocker / Compose環境
- ホストのPython 3.10以上
- 議事録を生成する場合のみ、導入・認証済みのCodex CLI

動作確認環境: NVIDIA GeForce RTX 2070（8GB VRAM）

## セットアップ

ホストの準備は[環境構築ガイド](docs/SETUP.md)を参照してください。音声処理の依存ライブラリはDocker内に導入します。初回はイメージ・モデルのダウンロードが必要です。

1. Hugging Faceで `pyannote/speaker-diarization-community-1` の利用条件に同意し、モデルの読み取り権限を持つトークンを取得します。
2. パッケージのルートで初期化します。

   ```bash
   bash scripts/init.sh
   ```

3. 作成された `.env` をエディタで開き、`HF_TOKEN` を設定します。
4. Dockerイメージを構築し、GPU・依存ライブラリを確認します。

   ```bash
   ./meeting build
   ./meeting doctor
   ```

## 使い方

### 文字起こし

```bash
./meeting transcribe input/meeting.mpeg --job meeting001 --speakers 2
```

結果は `out/meeting001/` に保存されます。まず `transcript.md` を開き、話者判定や要確認箇所は `transcript.audit.md` と原音声で確認してください。`--speakers` は人数が不明なら省略でき、`--job` を省略すると出力IDを自動生成します。

### 校正・議事録の生成

校正する場合は、[校正ガイド](docs/REVIEW.md)に沿って修正内容と話者名を記録します。

```bash
cp out/meeting001/corrections.template.json out/meeting001/corrections.json
# corrections.json を編集してから適用
./meeting correct out/meeting001 out/meeting001/corrections.json
```

議事録を生成するには、文字起こしを確認したうえで次を実行します。

```bash
./meeting minutes out/meeting001 --allow-cloud
./meeting check out/meeting001
```

**`--allow-cloud` は、文字起こし本文・話者表示名・時刻などをCodexの設定済み接続先へ送信する許可です。** 音声認識と話者区分はローカルで実行します。

`minutes.md` に概要・討議内容・決定事項・対応事項・未決事項を出力します。`check` は形式・根拠ID・元データとの整合性を検査します。認識や議事録の内容の正しさは、人による確認が必要です。

校正を挟まず議事録案まで続ける場合は、`transcribe` の代わりに `run` を使います。

```bash
./meeting run input/meeting.mpeg --job meeting002 --speakers 2 --allow-cloud
```

### 再開・再生成

```bash
# 同じ入力・設定で、完了済みの段階を再利用
./meeting transcribe input/meeting.mpeg --job meeting001 --speakers 2 --resume

# 校正後などに議事録だけを再生成
./meeting minutes out/meeting001 --allow-cloud --overwrite
```

入力・設定・コード・主要依存環境を変更した場合は、新しい `--job` を指定してください。全コマンドは `./meeting --help` で確認できます。

## 主な出力

| ファイル（`out/<job>/` 内） | 内容 |
|---|---|
| `transcript.md` | 同一話者の連続発話をまとめた可読版 |
| `transcript.audit.md` | 発言単位の話者判定・要確認フラグを残した詳細版 |
| `transcript.raw.json` | 上書きしない自動認識・話者割当の原結果 |
| `transcript.json` | 校正を反映する文字起こし。議事録の入力データ |
| `audio.wav` | 原音確認用の変換済み音声 |
| `minutes.md` / `minutes.json` | 議事録を生成した場合の未承認案 |
| `run.json` / `logs/` | 処理状況・実行時間・段階別ログ |

## 設定と詳細資料

設定は [config/settings.json](config/settings.json) で変更します。初期値は日本語固定、`large-v3` / `int8_float16` / バッチサイズ `2` です。GPUメモリの使用を抑えるため、音声認識・時刻整合・話者区分を別プロセスで順番に実行します。

- [環境構築・トラブルシューティング](docs/SETUP.md)
- [校正・話者名の設定・結果の確認](docs/REVIEW.md)
- [出力サンプル（人工データ）](examples/README.md)
- [構成と処理仕様](docs/DESIGN_AND_IMPLEMENTATION.md)
- [変更履歴](docs/CHANGELOG.md)

GPU不要のテストは `bash scripts/test.sh` で実行できます。

## License

[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) © 2026 Mitsuhiro Yamazumi。依存ソフトウェア・モデルの利用条件は[参照資料](docs/REFERENCES.md)を確認してください。
