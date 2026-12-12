"""Guarded Colab entry for the reviewed CUDA probe and one-update SFT core."""

import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
import runpy
import traceback
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4194304), b""):
            h.update(block)
    return h.hexdigest()


def main():
    if not Path("/content").is_dir() or not (
        os.environ.get("COLAB_RELEASE_TAG") or importlib.util.find_spec("google.colab")
    ):
        raise SystemExit("REMOTE COLAB ONLY: local GPU execution prohibited")
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["probe", "smoke"], required=True)
    parser.add_argument("--input-manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    if not out.is_relative_to(Path("/content")) or out == Path("/content"):
        raise ValueError("Colab output must be a new directory under/content")
    out.mkdir(parents=True, exist_ok=False)
    failed = False
    here = Path(__file__).resolve().parent
    with (out / "job.log").open("w") as log, contextlib.redirect_stdout(log):
        try:
            if args.mode == "probe":
                probe = runpy.run_path(str(here / "kaggle_gpu_probe.py"))["run"](out)
                failed = probe["status"] != "PASS"
            else:
                if args.input_manifest is None:
                    raise ValueError("Explicit hash manifest required")
                probe_path = out.parent / "probe/probe.json"
                if (
                    not probe_path.exists()
                    or json.loads(probe_path.read_text())["status"] != "PASS"
                ):
                    raise RuntimeError("This run needs a passing CUDA probe before training")
                probe_manifest = json.loads(
                    (probe_path.parent / "output-manifest.json").read_text()
                )
                probe_record = json.loads(probe_path.read_text())
                if probe_manifest.get("probe.json") != sha(probe_path) or probe_record.get(
                    "tensor_result"
                ) != [2.0, 2.0, 2.0, 2.0]:
                    raise RuntimeError("Probe receipt/compute mismatch")
                core = runpy.run_path(str(here / "kaggle_smoke_job.py"))
                core["run"](out, args.input_manifest, out.parent / "work")
                metrics_path = out / "metrics.json"
                metrics = json.loads(metrics_path.read_text())
                if metrics["input_manifest_sha256"] != sha(args.input_manifest):
                    raise RuntimeError("Executed smoke input differs from expected input")
                metrics.update(platform="google_colab", gpu_probe_sha256=sha(probe_path))
                metrics_path.write_text(json.dumps(metrics, indent=2))
        except BaseException as error:
            failed = True
            (out / "failure.json").write_text(
                json.dumps({"status": "BLOCKED", "error": repr(error)})
            )
            traceback.print_exc(file=log)
    manifest = {str(p.relative_to(out)): sha(p) for p in out.rglob("*") if p.is_file()}
    (out / "output-manifest.json").write_text(json.dumps(manifest, indent=2))
    print(
        json.dumps(
            {"mode": args.mode, "status": "BLOCKED" if failed else "PARTIAL", "output": str(out)}
        ),
        flush=True,
    )
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
