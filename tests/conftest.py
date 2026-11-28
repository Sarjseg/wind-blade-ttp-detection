"""Make the modules in ``src/`` importable, as the scripts do when run directly."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
