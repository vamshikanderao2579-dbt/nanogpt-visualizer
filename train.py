"""Backward-compatible entry point. Real code lives in src/nanogpt/train.py.

    python train.py ...        # same as: python -m nanogpt.train ...
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from nanogpt.train import main

if __name__ == "__main__":
    main()
