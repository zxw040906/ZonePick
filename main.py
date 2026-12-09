#!/usr/bin/env python3
"""使用当前 Python 解释器启动 ZonePick 科研工作台。"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

if __name__ == "__main__":
    from zonepick.application.launch import main

    raise SystemExit(main(ROOT))                                                                                                                 