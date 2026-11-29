"""--shard k/n : répartir des tâches entre n processus."""
import sys


def parse_shard(text: str):
    """"k/n" -> (k, n), avec 0 <= k < n."""
    try:
        k, n = (int(x) for x in text.split("/"))
    except ValueError:
        sys.exit(f'--shard {text} : attendu "k/n", par exemple 0/4')
    if not 0 <= k < n:
        sys.exit(f"--shard {text} : il faut 0 <= k < n")
    return k, n
