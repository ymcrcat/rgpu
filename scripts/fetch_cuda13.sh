#!/usr/bin/env bash
# The runtime and compiler support headers now ship in separate CUDA 13 wheels.
set -euo pipefail
cd "$(dirname "$0")/.."
dest=third_party/cuda13
if [[ -f $dest/nvidia/cu13/include/crt/host_defines.h &&
      -f $dest/nvidia/cu13/include/cuda_runtime_api.h &&
      -f $dest/nvidia/cu13/lib/libcudart.so.13 ]]; then
  exit 0
fi
python3 -m pip install --only-binary=:all: --no-deps --target "$dest" \
  nvidia-cuda-runtime==13.2.86 nvidia-cuda-crt==13.2.86
