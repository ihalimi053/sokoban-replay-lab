"""Existing torch entry point for the reviewed collector experiment stages."""

import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
name = sys.argv.pop(1)
if name not in ("collector_grpo", "collector_eval"):
    raise ValueError("Unknown collector stage")
importlib.import_module(f"sokoban.{name}").main()
