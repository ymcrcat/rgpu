#!/usr/bin/env bash
# Run a dynamically linked CUDA 13 application (including its child workers).
set -euo pipefail
if (( $# == 0 )); then
  echo "usage: $0 command [args...]" >&2
  exit 2
fi
root=$(cd "$(dirname "$0")/.." && pwd)
build=${RGPU_BUILD_DIR:-$root/build}
build=$(cd "$build" && pwd)
for lib in libcuda.so.1 libcudart.so.13; do
  if [[ ! -r "$build/$lib" ]]; then
    echo "Missing $build/$lib. Build with -DRGPU_CUDA13=ON first." >&2
    exit 1
  fi
done
export RGPU_SERVER=${RGPU_SERVER:-127.0.0.1:9713}
export LD_LIBRARY_PATH="$build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# The Muse wheel has its own runtime next to the native worker.
export LD_PRELOAD="$build/libcudart.so.13:$build/libcuda.so.1${LD_PRELOAD:+:$LD_PRELOAD}"
exec "$@"
