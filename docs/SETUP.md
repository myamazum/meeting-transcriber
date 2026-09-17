# 環境構築

対象はLinux x86_64。NVIDIA GPU（VRAM 8GB以上）が必要で、RTX 2070（8GB VRAM）で動作確認しています。1ファイルずつ処理する構成です。**ビルド済みイメージの配布ではありません。初回の `./meeting build` が必要です。**

## 1. ホストを選ぶ

### A. Windows + WSL2 + Docker Desktop

Windows側で使用するGPUに対応するNVIDIAドライバを更新し、WSL2 UbuntuとDocker DesktopのWSL2 backend / WSL Integrationを有効にします。Docker DesktopのGPU対応条件は公式文書 [R5] に従ってください。会社での利用可否・Docker Desktopの契約条件も組織で確認してください。

**WSL内へLinux用のNVIDIAディスプレイドライバを追加インストールしないでください。** Windows側のドライバを利用します [R6]。Docker Desktop方式では、WSL内の別Docker Engineを重ねて導入しないでください。

パッケージは、可能ならWindows側の大規模な作業フォルダではなく、WSLの `~/work/meeting-transcriber-rtx2070` などへ展開します。入力音声だけを `/mnt/c/...` から渡すこともできます。

```bash
# WSLのUbuntuターミナル
python3 --version        # 3.10以上
nvidia-smi
docker version
docker compose version
```

WSL側でメモリ不足が生じる場合は、Windows側の使用量とWSLのメモリ上限を確認してください。

### B. ネイティブUbuntu + Docker Engine

使用するGPUに対応するNVIDIAドライバ、Docker Engine、Compose plugin、NVIDIA Container Toolkitが必要です。既に使えるDocker環境があれば変更しません。

NVIDIA Container Toolkitのインストールは公式手順 [R7] に従ってください。Toolkitを導入済みで、Dockerへ設定していない場合の公式設定コマンドは次の通りです。**Dockerの再起動は他のコンテナに影響するため、利用状況を確認して実施してください。**

```bash
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

このパッケージの初期化スクリプトは、ドライバやDockerのシステム設定を変更しません。Dockerソケットをコンテナに渡しません。

## 2. 作業領域

初回はイメージ・CUDA対応wheel・モデルの取得で複数GBのダウンロードが発生します。Dockerのビルドキャッシュとモデルキャッシュを含め、**入力動画とは別に40GB程度の空き容量を確保することを運用上の目安**にします。これは実測したインストールサイズでも、ソフトウェアの厳密な最低容量でもありません。

元動画はコンテナへ読取専用でマウントし、パッケージ内へ自動複製しません。作業用PCM16音声は1時間あたり約115.2MBです（16,000 samples/s × 2 bytes × 3,600s、ヘッダ除外）。モデル推論ではfloat32配列等も使用するため、このWAV容量をRAM所要量とみなさないでください。

## 3. Hugging Faceモデルのアクセス準備

Community-1はローカル推論用モデルですが、初回取得にアカウントと条件への同意が必要です [R2]。

1. 自分のHugging Faceアカウントで `pyannote/speaker-diarization-community-1` の利用条件に同意します。
2. そのモデルを読む権限のあるトークンを作成します。read token、または適切なgated-repo read権限を持つfine-grained tokenを使用します。
3. パッケージのルートで以下を実行し、作成された `.env` をエディタで編集します。

```bash
bash scripts/init.sh
# エディタで .env の HF_TOKEN を設定。トークンをコマンド引数や共有ログに書かない。
```

このツールは書込権限のトークンを要求しません。トークン自体をDockerイメージに組み込みません。実行時の環境変数として渡すため、ホストのDocker管理権限を持つ利用者には見える可能性があります。

## 4. Dockerの構築と確認

```bash
./meeting build
./meeting doctor
```

初期構成:

| 構成要素 | 選定値 |
|---|---|
| ベースイメージ | nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04 |
| コンテナPython | Ubuntu 24.04のPython 3.12系 |
| PyTorch / torchaudio / torchvision | 2.8.0 / 2.8.0 / 0.23.0、cu128 wheel |
| WhisperX | 3.8.6 |
| faster-whisper / CTranslate2 | 1.2.1 / 4.6.0 |
| pyannote.audio | 4.0.4 |
| torchcodec | 0.7.0 |
| transformers / huggingface-hub | 4.57.6 / 0.36.0 |

最新版への追随ではなく、組合せを固定した開始案です。WhisperXの公開依存条件と公式CUDA対応wheelを参照して選定しました [R1][R3][R4]。**この作成環境で依存解決・イメージビルドを完了したことを意味しません。** build時の `pip check` とimport検査、続くdoctorで確認してください。推移的依存すべてを固定したlockfileではありません。

doctorはCUDAの検出だけでなく、小さなFP16行列演算、CTranslate2の対応計算形式、ライブラリimportを確認し、`out/doctor.json` に保存します。doctorのPASSだけではASR・話者分離モデルの動作や認識精度は確認できません。

## 5. Codex

議事録の自動生成には、**同じホスト・同じWSLディストリビューションのシェルから** `codex` が使える必要があります。Codex IDE拡張だけでCLIがPATHにない場合、自動呼出しはできません。Codex CLIの導入・認証は公式資料 [R8] に従い、既存の会社・Azure等の設定を勝手に置き換えないでください。

```bash
codex --version
codex exec --help
```

`exec` に `--sandbox`、`--output-schema`、`--output-last-message`、`--skip-git-repo-check` があることを確認します [R8]。モデル推論の接続先・料金・データの扱いは既存設定に従います。

開発時は、お使いの「5.5 terra／高」をCodex側で選択してください。議事録の自動実行では既存のデフォルト設定を使用し、reasoning effortをhighとして渡します。異なるプロファイルが必要な場合だけ、実際に登録済みの名前を指定します。

```bash
# 例: meeting というプロファイルを自分で登録済みの場合だけ
export CODEX_PROFILE=meeting
# CODEX_MODEL は通常未設定のまま。必要な場合は実際に利用可能なIDを指定。
```

`CODEX_PROFILE` / `CODEX_MODEL` はホストシェルの環境変数です。Docker用の `.env` に書いてもホストのCodexへは渡りません。自動処理は標準入力とJSON Schemaを渡すだけで、Codexにプロジェクトを編集させません。既存MCP等の設定を引き継ぐため、議事録専用の不要な接続を外したプロファイルを利用することを推奨します。

CLIを使わず手動でCodexを使う場合は、`out/<job>/codex_request.md` と `schemas/minutes.schema.json` を入力にできます。ただし、この場合は自動検査・Markdown生成まで自動では連結しません。まず自動処理の成立を優先するならCLIを使用してください。

## 6. 問題が起きたとき

| 症状 | 最初に確認する事項 |
|---|---|
| `docker` が見つからない | Dockerの導入、WSL integration、実行しているシェル |
| `could not select device driver` | GPU runtime / NVIDIA Container Toolkit / Docker Desktop backend |
| CUDA driver insufficient / CUDA unavailable | ホストNVIDIAドライバ、DockerへのGPU受渡し。WSL内へLinux GPUドライバを入れない |
| `libcublas` / `libcudnn` 等の不足 | entrypoint経由で起動したか、CUDA wheelの版が固定通りか |
| HF 401 / 403 / gated repo | 同じアカウントでのモデル条件への同意、トークンのread権限 |
| CUDA out of memory（ASR） | 他のGPU処理を止め、batch_sizeを2→1。新しいjobで再試験 |
| CUDA out of memory（align） | `align_device` を `cpu` にして新しいjobで試験 |
| CUDA out of memory（diarize） | segmentation / embedding batchを8→4→2。必要ならCPUで試験 |
| int8_float16が未対応 | doctorの対応形式を確認。勝手なCPUフォールバックはしない |
| モデル取得に失敗 | プロキシ・証明書・到達性を確認。TLS検証を無効化して回避しない |
| Codexのみ失敗 | 音声結果は残る。`logs/codex.stderr.log` を確認しminutesだけ再実行 |
| 話者番号が不適切 | まず録音品質と実際の話者数を確認。常に人数を固定して解決しようとしない |

量子化や小さいモデルへの変更は精度に影響し得ます。処理速度だけで採用せず、`docs/REVIEW.md` の同じ試験録音で比較します。

### TorchCodecとVAD

DockerイメージはUbuntu 24.04の `libpython3.12t64` を導入し、ビルド時にTorchCodecのネイティブロードを確認します。ASRのVADは `pyannote` を使用し、Sileroの `torch.hub` / GitHub API取得経路は使用しません。
