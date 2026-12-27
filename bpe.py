"""Backward-compatible entry point. Real code lives in src/nanogpt/tokenizer.py.

    python bpe.py ...        # same as: python -m nanogpt.tokenizer ...
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from nanogpt.tokenizer import BPETokenizer  # noqa: F401
from nanogpt.tokenizer import main

if __name__ == "__main__":
    main()
