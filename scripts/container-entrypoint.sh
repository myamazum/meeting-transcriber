#!/usr/bin/env bash
set -euo pipefail
# Use the CUDA libraries distributed with the pinned torch wheel consistently.
CUDA_PIP_LIBS="$(python - <<'PY'
import glob, os, sysconfig
root = sysconfig.get_paths()['purelib']
paths = sorted(glob.glob(os.path.join(root, 'nvidia', '*', 'lib')))
paths.append(os.path.join(root, 'torch', 'lib'))
print(':'.join(paths))
PY
)"
export LD_LIBRARY_PATH="${CUDA_PIP_LIBS}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec python -m meeting_audio.worker "$@"
