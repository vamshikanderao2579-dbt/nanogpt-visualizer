"""Shim: python watch.py [--step] [--challenge20] — see src/game2048/watch.py."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from game2048.watch import main

if __name__ == "__main__":
    main()
