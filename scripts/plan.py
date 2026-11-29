"""python scripts/plan.py ... = python -m specprune plan ... (aide : -h ; code dans specprune/cli/plan.py)."""
import os
import sys

sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # racine du projet

from specprune.cli.plan import main  # noqa: E402

if __name__ == "__main__":
    main()
