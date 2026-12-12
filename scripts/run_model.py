"""Run local source in existing torch without installing/editing that environment."""

import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

if __name__ == "__main__":
    importlib.import_module("sokoban.model_baseline").main()
