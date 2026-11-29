"""python -m specprune <commande> [options] : voir specprune/cli/__init__.py (COMMANDS)."""
import sys

from .cli import COMMANDS, command


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv or argv[0] in ("-h", "--help"):
        width = max(map(len, COMMANDS))
        print("python -m specprune <commande> [options]   (aide d'une commande : <commande> -h)\n")
        print("\n".join(f"  {name:<{width}}  {doc}" for name, (_, doc) in COMMANDS.items()))
        return 0 if argv else 1
    sys.argv[0] = f"specprune {argv[0]}"
    return command(argv[0])(argv[1:])


if __name__ == "__main__":
    sys.exit(main())
