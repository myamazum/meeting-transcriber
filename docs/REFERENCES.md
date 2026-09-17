# 参照資料

確認日: 2026-09-16。公開資料の確認と実機での検証は別です。本パッケージの設計判断・開始設定は、下記の仕様を参考にしたものであり、対象PCの測定値ではありません。

[R1] WhisperX: README、公開依存定義、3.8.6リリース
- https://github.com/m-bain/whisperX
- https://github.com/m-bain/whisperX/blob/main/pyproject.toml
- https://github.com/m-bain/whisperX/releases/tag/v3.8.6
- https://pypi.org/project/whisperx/3.8.6/
参照事項: Python API、バッチサイズ・計算形式、時刻整合、話者分離、依存バージョン。mainは3.8.7rc1であり、配布版3.8.6のすべてのコードと同一であるとは扱わない。配布版に対する実際の呼出し確認は実機試験項目。

[R2] pyannote Community-1モデルカード
- https://huggingface.co/pyannote/speaker-diarization-community-1
参照事項: 利用条件の同意、token、CPU/GPU、waveform入力、人数制約、exclusive diarization、ローカル推論。モデルのアクセス条件とライセンスは利用時にも確認する。

[R3] faster-whisper README
- https://github.com/SYSTRAN/faster-whisper
参照事項: CTranslate2、CUDA 12・cuDNN 9、計算形式、Dockerで必要なライブラリ。公開ベンチマークをRTX 2070の実測値としては使用しない。

[R4] PyTorch過去版の公式インストール手順
- https://pytorch.org/get-started/previous-versions/
参照事項: torch 2.8.0 / torchvision 0.23.0 / torchaudio 2.8.0 とcu128 wheel。

[R5] Docker Desktop GPU support
- https://docs.docker.com/desktop/features/gpu/
参照事項: Windows上のGPU対応に関するWSL2 backend等の条件。

[R6] NVIDIA CUDA on WSL User Guide
- https://docs.nvidia.com/cuda/wsl-user-guide/index.html
参照事項: WindowsドライバとWSLの関係、WSLへLinux NVIDIAドライバを追加しないこと。

[R7] NVIDIA Container Toolkit install guide
- https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html
参照事項: LinuxのDocker GPU runtimeの準備。ホスト設定変更は利用者の確認の下で行う。

[R8] Codex non-interactive mode / CLI
- https://developers.openai.com/codex/noninteractive/
- https://developers.openai.com/codex/cli/
参照事項: codex exec、read-only sandbox、--output-schema、--output-last-message、既存認証、--skip-git-repo-check。文書の移転先へリダイレクトされる場合がある。

[R9] pyannote telemetry
- https://github.com/pyannote/pyannote-audio
- https://github.com/pyannote/pyannote-audio/blob/main/src/pyannote/audio/telemetry/metrics.py
参照事項: PYANNOTE_METRICS_ENABLED による無効化。これはOSレベルの通信遮断ではない。

[R10] NVIDIA CUDA公式イメージ
- https://hub.docker.com/r/nvidia/cuda
- https://hub.docker.com/layers/nvidia/cuda/12.8.1-cudnn-runtime-ubuntu24.04/images/sha256-24cb02c4b8dcaad75f6194f004874070f2bbe6040eed1002ced31cc9d717c24d
参照事項: 12.8.1-cudnn-runtime-ubuntu24.04タグの存在。リンクされた個別manifestはarm64だが、タグはmulti-platform。本パッケージはComposeでlinux/amd64を指定し、実際のpull/buildでそのアーキテクチャを確認する。

[R11] 版の存在・リリース履歴
- https://pypi.org/project/pyannote-audio/
- https://pypi.org/project/faster-whisper/1.2.1/
- https://pypi.org/project/ctranslate2/4.6.0/
- https://pypi.org/project/transformers/4.57.6/
参照事項: 選定版の存在。pyannote.audioの選定は4.0.4であり、確認日の最新版4.0.7を採用したという意味ではない。

## 再配布とライセンス

このZIPに第三者の学習済みモデル、CUDA wheel、コンテナレイヤーを同梱していない。利用時には各依存ソフトウェア・モデル・Docker製品等のライセンスと利用条件が適用される。配布物への再同梱、社外提供、製品組込みを行う場合は個別に確認する。
