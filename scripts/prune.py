"""python scripts/prune.py ... = python -m specprune prune ... (aide : -h ; code dans specprune/cli/prune.py)."""
import os
import sys

sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # racine du projet

from specprune.cli.prune import main  # noqa: E402

if __name__ == "__main__":
    main()
