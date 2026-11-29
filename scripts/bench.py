"""python scripts/bench.py ... = python -m specprune bench ... (aide : -h ; code dans specprune/cli/bench.py)."""
import os
import sys

sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # racine du projet

from specprune.cli.bench import main  # noqa: E402

if __name__ == "__main__":
    main()
