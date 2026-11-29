"""python scripts/train.py ... = python -m specprune train ... (aide : -h ; code dans specprune/cli/train.py)."""
import os
import sys

sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # racine du projet

from specprune.cli.train import main  # noqa: E402

if __name__ == "__main__":
    main()
