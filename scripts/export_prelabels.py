"""CLI wrapper for ml_train.export_prelabels."""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from ml_train.export_prelabels import main

if __name__ == "__main__":
    main()
