"""Shim: python train.py [--more-data N] — see src/game2048/train.py."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from game2048.train import main

if __name__ == "__main__":
    main()
