"""
Commandes en ligne de commande, une par fichier (specprune/cli/<commande>.py). Chacune se lance au choix :
    python -m specprune <commande> ...      (depuis la racine du projet, ou après pip install -e .)
    python scripts/<commande>.py ...        (depuis n'importe où)
    specprune-<commande> ...                (après pip install -e .)
Toutes acceptent --config <fichier ou nom> (configs/<commande>/<nom>.yaml) : voir cli/common.py.
"""
import importlib

# Registre des commandes : nom -> (module, description). Ajouter une commande : écrire
# specprune/cli/<nom>.py avec une fonction main(argv=None), puis l'ajouter ici.
COMMANDS = {
    "train":  ("specprune.cli.train",  "entraîner un ou plusieurs runs (graines)"),
    "tune":   ("specprune.cli.tune",   "tuner les hyperparamètres d'un modèle (Optuna) -> train --model_tuner"),
    "prune":  ("specprune.cli.prune",  "pruning d'ordre p, pré et/ou post-training"),
    "plot":   ("specprune.cli.plot",   "figures : pruning, history, masks, layers, filters"),
    "paper":  ("specprune.cli.paper",  "figures et table de l'article"),
    "plan":   ("specprune.cli.plan",   "série d'expériences découpée en tâches (Slurm, local)"),
    "bench":  ("specprune.cli.bench",  "mémoire des couches spectrales"),
}


# commandes retirées -> message
REMOVED = {"search": "remplacée par tune (scripts/tune.py : recherche Optuna, reprise par train --model_tuner)"}


def command(name: str):
    """Fonction main de la commande `name`."""
    if name in REMOVED:
        raise SystemExit(f"Commande « {name} » {REMOVED[name]}")
    if name not in COMMANDS:
        raise SystemExit(f"Commande inconnue : '{name}'. Commandes : {', '.join(COMMANDS)}")
    return importlib.import_module(COMMANDS[name][0]).main
