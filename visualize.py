"""Backward-compatible entry point. Real code lives in src/nanogpt/visualize.py.

    python visualize.py ...        # same as: python -m nanogpt.visualize ...
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from nanogpt.visualize import main

if __name__ == "__main__":
    main()
