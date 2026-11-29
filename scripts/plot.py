"""python scripts/plot.py ... = python -m specprune plot ... (aide : -h ; code dans specprune/cli/plot.py)."""
import os
import sys

sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # racine du projet

from specprune.cli.plot import main  # noqa: E402

if __name__ == "__main__":
    main()
