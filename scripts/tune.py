"""python scripts/tune.py ... = python -m specprune tune ... (aide : -h ; code dans specprune/cli/tune.py)."""
import os
import sys

sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # racine du projet

from specprune.cli.tune import main  # noqa: E402

if __name__ == "__main__":
    main()
