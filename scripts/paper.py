"""python scripts/paper.py ... = python -m specprune paper ... (aide : -h ; code dans specprune/cli/paper.py)."""
import os
import sys

sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # racine du projet

from specprune.cli.paper import main  # noqa: E402

if __name__ == "__main__":
    main()
