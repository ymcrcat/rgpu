"""Run with scripts/run_cuda13.sh python tests/muse_cuda13.py [--fake].

Requires the Muse CUDA wheel. No checkpoint is downloaded. Without --fake,
RGPU_SERVER should point at a tunnel to a matching GPU server.
"""
import argparse
import ctypes
import os
from pathlib import Path
import socket
import subprocess
import time
from contextlib import contextmanager

from muse_inference import download


@contextmanager
def server(fake):
    if not fake:
        yield
        return
    build = Path(os.getenv("RGPU_BUILD_DIR", Path(__file__).resolve().parents[1] / "build"))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        address = sock.getsockname()
    os.environ["RGPU_SERVER"] = f"127.0.0.1:{address[1]}"
    env = os.environ.copy()
    env.pop("LD_PRELOAD", None)
    with subprocess.Popen([build / "rgpu-server-fake", str(address[1])], env=env) as proc:
        try:
            for _ in range(50):
                if proc.poll() is not None:
                    raise RuntimeError("fake server exited")
                try:
                    with socket.create_connection(address, timeout=0.1):
                        break
                except OSError:
                    time.sleep(0.1)
            else:
                raise TimeoutError("fake server did not start")
            yield
        finally:
            proc.terminate()


def check(fake):
    native = Path(download.__file__).parent / "_native"
    runtime = ctypes.CDLL("libcudart.so.13")
    for name in ("cudaRuntimeGetVersion", "cudaDriverGetVersion", "cudaGetDeviceCount"):
        result = ctypes.c_int()
        status = getattr(runtime, name)(ctypes.byref(result))
        minimum = 1 if name == "cudaGetDeviceCount" else 13020
        if status or result.value < minimum:
            raise RuntimeError(f"{name} returned {status}, value {result.value}")
        print(name, result.value)
    sm = download.cuda_sm()
    export = download._model_source("glimmer_1_5").directory
    if sm is None or (fake and (sm != 89 or export != "cuda-int4-text")):
        raise RuntimeError(f"unexpected device or export: SM {sm}, {export}")
    for library in ("libextension_cuda.so", "libaoti_cuda_shims.so"):
        ctypes.CDLL(str(native / library))
    # Check relocations in the executable too, without starting generation.
    report = subprocess.check_output(
        ["ldd", "-r", native / "muse_glimmer_batching_worker"], text=True,
        stderr=subprocess.STDOUT,
    )
    if "undefined symbol" in report or "not found" in report:
        raise RuntimeError(report)
    print(f"Muse worker dependencies resolved, SM {sm}, {export}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fake", action="store_true")
    options = parser.parse_args()
    with server(options.fake):
        check(options.fake)
