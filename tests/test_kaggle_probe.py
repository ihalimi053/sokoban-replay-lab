import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def probe(monkeypatch):
    module = runpy.run_path("scripts/kaggle_gpu_probe.py")
    g = module["run"].__globals__
    original_glob = Path.glob
    monkeypatch.setattr(
        Path,
        "glob",
        lambda p, pattern: [Path("/dev/nvidia0")]
        if str(p) == "/dev"
        else original_glob(p, pattern),
    )
    monkeypatch.setattr(g["signal"], "signal", lambda *args: None)
    monkeypatch.setattr(g["signal"], "alarm", lambda seconds: None)
    monkeypatch.setattr(g["ctypes"], "CDLL", lambda name: object())
    monkeypatch.setattr(
        g["subprocess"],
        "run",
        lambda *a, **k: SimpleNamespace(returncode=0, stdout="T4", stderr=""),
    )
    cuda = SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 1,
        init=lambda: None,
        get_device_name=lambda i: "Tesla T4",
        synchronize=lambda: None,
    )

    class Tensor:
        def __add__(self, other):
            return SimpleNamespace(tolist=lambda: [2.0, 2.0, 2.0, 2.0])

    torch = SimpleNamespace(
        __version__="mock",
        version=SimpleNamespace(cuda="mock", hip=None),
        cuda=cuda,
        ones=lambda *a, **k: Tensor(),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    return module, torch


def test_probe_validates_actual_tensor_result(probe, tmp_path):
    module, torch = probe
    result = module["run"](tmp_path)
    assert result["status"] == "PASS" and result["tensor_result"] == [2.0] * 4


@pytest.mark.parametrize("values", [[3.0, 2.0, 2.0, 2.0], [float("nan"), 2.0, 2.0, 2.0]])
def test_wrong_or_nonfinite_probe_result_fails_with_saved_json(probe, tmp_path, values):
    module, torch = probe

    class Tensor:
        def __add__(self, other):
            return SimpleNamespace(tolist=lambda: values)

    torch.ones = lambda *a, **k: Tensor()
    result = module["run"](tmp_path)
    assert result["status"] == "BLOCKED" and "tensor_result" not in result
    assert json.loads((tmp_path / "probe.json").read_text())["status"] == "BLOCKED"


@pytest.mark.parametrize("stage", ["driver", "cuda_init"])
def test_deadline_cannot_be_swallowed_by_inner_error_handlers(probe, tmp_path, monkeypatch, stage):
    module, torch = probe

    def deadline(*args):
        raise module["ProbeDeadline"]("test deadline")

    if stage == "driver":
        monkeypatch.setattr(module["run"].__globals__["ctypes"], "CDLL", deadline)
    else:
        torch.cuda.init = deadline
    result = module["run"](tmp_path)
    assert result["status"] == "BLOCKED" and "ProbeDeadline" in result["error"]


def test_probe_distinguishes_no_cuda_build_and_successful_initialization(probe, tmp_path):
    module, torch = probe
    torch.cuda.is_available = lambda: False
    torch.version.cuda = None
    result = module["run"](tmp_path)
    assert result["diagnosis"] == "PyTorch reports no CUDA build support"
    torch.version.cuda = "mock"
    result = module["run"](tmp_path)
    assert result["cuda_init"] == "passed"
    assert result["diagnosis"] == "CUDA unavailable despite initialization returning successfully"
