#!/usr/bin/env python3
"""Launch the ZonePick research workbench with the selected Python interpreter."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

if __name__ == "__main__":
    from zonepick.application.launch import main

    raise SystemExit(main(ROOT))
