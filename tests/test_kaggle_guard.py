import runpy
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "script", ["kaggle_smoke_job.py", "kaggle_gpu_probe.py", "colab_smoke_job.py"]
)
def test_smoke_refuses_local_execution_before_importing_training_stack(monkeypatch, script):
    namespace = runpy.run_path("scripts/" + script)
    monkeypatch.setattr(Path, "is_dir", lambda self: False)
    monkeypatch.setitem(
        namespace["main"].__globals__, "run", lambda _: pytest.fail("local GPU reached")
    )
    with pytest.raises(SystemExit, match="local GPU execution prohibited"):
        namespace["main"]()
