"""Existing torch environment entry point for new SFT modules, without environment creation."""

import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
module = sys.argv.pop(1)
if module not in ("sft_data", "sft_train", "sft_eval"):
    raise ValueError("Unknown SFT stage")
importlib.import_module(f"sokoban.{module}").main()
