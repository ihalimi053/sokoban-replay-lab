"""Seal one accepted baseline configuration before the only test evaluation."""

import hashlib
import importlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    baseline = importlib.import_module("sokoban.model_baseline")
    acceptance_path = Path("results/rollout-adapter/acceptance.json")
    acceptance = json.loads(acceptance_path.read_text())
    if acceptance["status"] != "VERIFIED":
        raise RuntimeError("Adapter must pass independent review and maintainer acceptance")
    sources = baseline.source_fingerprints()
    if sources != acceptance["source_sha256"]:
        raise RuntimeError("Accepted source has changed")
    config = Path("configs/baseline-v1.json")
    if digest(config) != acceptance["config_sha256"]:
        raise RuntimeError("Accepted config changed")
    reviewer = Path(acceptance["review_receipt"])
    if digest(reviewer) != acceptance["review_receipt_sha256"]:
        raise RuntimeError("Independent review evidence changed")
    # Read the recorded existing torch environment without importing GPU libraries.
    inventory = json.loads(Path("results/rollout-adapter/torch-packages-after.json").read_text())
    packages = {p["name"].replace("_", "-").lower(): p["version"] for p in inventory}
    record = {
        "version": 1,
        "utc": datetime.now(UTC).isoformat(),
        "source_sha256": sources,
        "config_sha256": digest(config),
        "corpus_sha256": digest(Path("data/generated/cpu-v1/levels.jsonl")),
        "review_receipt": str(acceptance_path),
        "review_receipt_sha256": digest(acceptance_path),
        "review_status": "accepted",
        "test_claim_path": "results/baseline-test-v1.claim.json",
        "test_output": "results/baseline-test-v1",
        "expected_test_count": 200,
        "inference_versions": {
            n: packages[n]
            for n in (
                "torch",
                "transformers",
                "tokenizers",
                "safetensors",
                "huggingface-hub",
                "regex",
            )
            if n in packages
        },
        "test_policy": "one complete evaluation; no tuning or silent rerun",
    }
    path = Path("configs/baseline-v1.freeze.json")
    with path.open("x") as stream:
        stream.write(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(f"Frozen {path}: {digest(path)}")


if __name__ == "__main__":
    main()
