# Build recipe, not a pre-built or GPU-validated image.
FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app/src \
    HF_HOME=/cache/huggingface \
    TORCH_HOME=/cache/torch \
    XDG_CACHE_HOME=/cache/xdg \
    NUMBA_CACHE_DIR=/cache/numba \
    NLTK_DATA=/opt/nltk_data \
    HF_HUB_DISABLE_TELEMETRY=1 \
    PYANNOTE_METRICS_ENABLED=0 \
    DO_NOT_TRACK=1 \
    TOKENIZERS_PARALLELISM=false

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-venv libpython3.12t64 ffmpeg libsndfile1 libgomp1 ca-certificates git \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv /opt/venv

COPY requirements-gpu.txt constraints-gpu.txt /tmp/deps/
RUN python -m pip install --no-cache-dir pip==25.3 \
    && python -m pip install --no-cache-dir \
       torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 \
       --index-url https://download.pytorch.org/whl/cu128 \
    && python -m pip install --no-cache-dir \
       -c /tmp/deps/constraints-gpu.txt -r /tmp/deps/requirements-gpu.txt \
    && python -m pip check \
    && python -m pip freeze > /opt/meeting-build.freeze.txt

# Required by WhisperX sentence alignment; avoids downloading it during private audio work.
RUN python -c "import nltk; nltk.download('punkt_tab', download_dir='/opt/nltk_data', raise_on_error=True)" \
    && chmod -R a+rX /opt/nltk_data \
    && python -c "import torchcodec; from torchcodec.decoders import AudioDecoder; print('torchcodec native import passed')" \
    && python -c "import torch, torchaudio, whisperx; from pyannote.audio import Pipeline; print('import-only check passed')"

WORKDIR /app
COPY src/ /app/src/
COPY config/ /app/config/
COPY schemas/ /app/schemas/
COPY prompts/ /app/prompts/
COPY scripts/container-entrypoint.sh /usr/local/bin/meeting-entrypoint
RUN chmod +x /usr/local/bin/meeting-entrypoint
ENTRYPOINT ["/usr/local/bin/meeting-entrypoint"]
CMD ["doctor"]
