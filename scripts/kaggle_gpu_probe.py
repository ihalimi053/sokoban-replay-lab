"""Remote-only diagnostics: distinguish CPU torch, missing device and driver failure."""

import ctypes
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


class ProbeDeadline(BaseException):
    """Escape inner library error handlers and preserve the deadline receipt."""


def run(out):
    started = time.monotonic()

    def timeout(signum, frame):
        raise ProbeDeadline("GPU probe120second budget")

    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(120)
    result = {
        "python": sys.version,
        "visible_device_nodes": [str(p) for p in Path("/dev").glob("nvidia*")],
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "NVIDIA_VISIBLE_DEVICES": os.environ.get("NVIDIA_VISIBLE_DEVICES"),
        "optimizer_updates": 0,
        "model_loaded": False,
    }
    path = out / "probe.json"

    def save():
        result["seconds"] = time.monotonic() - started
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")

    save()
    try:
        try:
            p = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=10)
            result["nvidia_smi"] = {
                "exit_code": p.returncode,
                "stdout": p.stdout,
                "stderr": p.stderr,
            }
        except (OSError, subprocess.TimeoutExpired) as error:
            result["nvidia_smi"] = {"error": repr(error)}
        try:
            ctypes.CDLL("libcuda.so.1")
            result["driver_library"] = "loaded"
        except OSError as error:
            result["driver_library"] = repr(error)
        save()
        import torch

        result.update(
            torch=torch.__version__,
            built_cuda=torch.version.cuda,
            built_hip=getattr(torch.version, "hip", None),
            cuda_available=torch.cuda.is_available(),
            device_count=torch.cuda.device_count(),
        )
        save()
        try:
            torch.cuda.init()
            result["cuda_init"] = "passed"
        except Exception as error:
            result["cuda_init"] = repr(error)
        result["cuda_available_after_init"] = torch.cuda.is_available()
        if result["cuda_available_after_init"]:
            result["devices"] = [
                torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
            ]
            x = torch.ones(4, device="cuda:0")
            values = (x + x).tolist()
            if values != [2.0, 2.0, 2.0, 2.0]:
                raise RuntimeError("Incorrect or nonfinite CUDA tensor result: " + repr(values))
            result["tensor_result"] = values
            torch.cuda.synchronize()
            result["status"] = "PASS"
            result["diagnosis"] = "CUDA allocation/computation/synchronization passed"
        else:
            result["status"] = "BLOCKED"
            if torch.version.cuda is None:
                result["diagnosis"] = "PyTorch reports no CUDA build support"
            elif result["driver_library"] != "loaded" or not result["visible_device_nodes"]:
                result["diagnosis"] = "GPU device/driver unavailable in container"
            elif result["cuda_init"] != "passed":
                result["diagnosis"] = "CUDA initialization failed; inspect captured exception"
            else:
                result["diagnosis"] = (
                    "CUDA unavailable despite initialization returning successfully"
                )
    except BaseException as error:
        result.update(status="BLOCKED", error=repr(error))
    finally:
        signal.alarm(0)
        save()
    return result


def main():
    if not Path("/kaggle/input").is_dir() or not Path("/kaggle/working").is_dir():
        raise SystemExit("REMOTE KAGGLE ONLY: local GPU execution prohibited")
    out = Path("/kaggle/working/gpu-probe")
    out.mkdir(exist_ok=False)
    result = run(out)
    receipt = {"probe.json": hashlib.sha256((out / "probe.json").read_bytes()).hexdigest()}
    (out / "output-manifest.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps(result), flush=True)
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
