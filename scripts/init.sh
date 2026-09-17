#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$ROOT/input" "$ROOT/out" "$ROOT/cache"/{huggingface,torch,xdg,numba}
if [ ! -e "$ROOT/.env" ]; then
    cp "$ROOT/.env.example" "$ROOT/.env"
    chmod 600 "$ROOT/.env"
    printf '%s\n' '.env を作成しました。HF_TOKEN を設定してください。'
else
    printf '%s\n' '既存の .env を保持しました。'
fi
chmod +x "$ROOT/meeting" "$ROOT/scripts/"*.sh
printf '%s\n' '次の順序: ./meeting build → ./meeting doctor → ./meeting transcribe 入力ファイル'
