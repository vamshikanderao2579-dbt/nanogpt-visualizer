"""Backward-compatible entry point. Real code lives in src/nanogpt/generate.py.

    python generate.py ...        # same as: python -m nanogpt.generate ...
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from nanogpt.generate import main

if __name__ == "__main__":
    main()
