"""
Recherche des hyperparamètres d'un modèle (dataset x architecture x configuration spectrale) :
chaque essai entraîne le modèle quelques epochs avec des valeurs tirées dans l'espace de recherche et
le note sur une validation prise sur le train (--val_split, jamais le test). Les meilleures valeurs
sont enregistrées, avec le reste de la recette, dans

    runs_tuning/<dataset>/<arch>_<config spectrale>[_<tuning_tag>]/tuned_params.yaml

et reprises par l'entraînement avec --model_tuner (sans ce fichier : valeurs par défaut) :
    python scripts/tune.py --dataset mnist --arch spectral_resnet20 --n_trials 30
    python scripts/train.py --dataset mnist --arch spectral_resnet20 --model_tuner --epochs 50

Options : toutes celles de la recette de scripts/train.py (données, modèle, couches spectrales,
optimisation ; --epochs = durée d'un essai) et celles de la recherche ci-dessous. L'espace de
recherche (search_space) est dans configs/tune/default.yaml (--config pour un autre fichier ;
syntaxe dans specprune/tuning/space.py) ; en ligne de commande : --search_space '{"lr": {...}}'
ou --search_space fichier.yaml.

Plusieurs workers sur la même étude (processus, GPU ou tâches Slurm), chacun avec sa graine et ses
--n_trials essais ; relancé, un worker ne fait que les essais qui lui manquent :
    python scripts/tune.py --config default --dataset cifar10 --worker 0 &
    python scripts/tune.py --config default --dataset cifar10 --worker 1 &
    wait; python scripts/tune.py --config default --dataset cifar10 --export_only

Optuna (pip install optuna) : sampler TPE et arrêt précoce des essais peu prometteurs (pruner
median). Sans Optuna (modules de Lyra) : recherche aléatoire intégrée (--backend random).
"""
import json
import os
import sys
from datetime import datetime

from ..tuning.paths import FILE, TUNING_DIR, spectral_stem, tuning_path
from ..tuning.space import validate_space
from ..tuning.study import PRUNERS, SAMPLERS, export_results, open_search
from ..utils.configio import find_config, load_config
from ..utils.log import get_logger
from . import train as train_cli
from .common import SPECTRAL_DIR, resolve_spectral_config

log = get_logger(__name__)

# recette de la recherche, comparée d'un worker à l'autre (un worker incompatible est refusé)
SHARED = ("dataset", "data_path", "modality", "augment", "image_size", "val_split", "train_subset",
          "arch", "spectral_config", "epochs", "seed", "metric", "search_space")


def build_parser():
    p = train_cli.build_parser(__doc__, "tune", runs=False)
    p.set_defaults(epochs=15, val_split=0.1)
    g = p.add_argument_group("recherche")
    g.add_argument("--search_space", default=None,
                   help="espace de recherche : dictionnaire (fichier --config), JSON, ou fichier YAML / JSON")
    g.add_argument("--n_trials", type=int, default=20, help="essais de ce worker")
    g.add_argument("--worker", type=int, default=0, help="numéro du worker (graine du sampler : study_seed + worker)")
    g.add_argument("--metric", choices=["val_accuracy", "val_loss"], default="val_accuracy",
                   help="note d'un essai : meilleure valeur sur ses epochs")
    g.add_argument("--backend", choices=["auto", "optuna", "random"], default="auto",
                   help="auto = Optuna s'il est installé, sinon recherche aléatoire intégrée")
    g.add_argument("--sampler", choices=SAMPLERS, default="tpe")
    g.add_argument("--pruner", choices=PRUNERS, default="median", help="arrêt précoce des essais (Optuna)")
    g.add_argument("--pruner_warmup_epochs", type=int, default=5,
                   help="epochs d'un essai avant qu'il puisse être arrêté")
    g.add_argument("--study_seed", type=int, default=0)
    g.add_argument("--tuning_dir", default=TUNING_DIR)
    g.add_argument("--tuning_tag", default="", help="suffixe du dossier (plusieurs recherches du même modèle)")
    g.add_argument("--export_only", action="store_true",
                   help="sans entraîner : réécrit trials.csv, best.json et tuned_params.yaml depuis l'étude")
    return p


def read_space(value):
    if value is None:
        sys.exit("Pas d'espace de recherche : --config default (configs/tune/default.yaml) ou --search_space")
    if isinstance(value, dict):
        return value
    text = str(value).strip()
    if text.startswith("{"):
        return json.loads(text)
    if os.path.exists(text):
        data = load_config(text)
        return data.get("search_space", data)
    sys.exit(f"--search_space {value} : ni dictionnaire JSON, ni fichier")


def parse_args(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    if not args.config and args.search_space is None:   # configs/tune/default.yaml par défaut
        args = ap.parse_args(["--config", "default"] + list(sys.argv[1:] if argv is None else argv))
    actions = {a.dest: a for a in train_cli.build_parser()._actions}
    try:
        args.search_space = validate_space(read_space(args.search_space), actions)
    except ValueError as e:
        sys.exit(f"Espace de recherche : {e}")
    args.spectral_config = resolve_spectral_config(args.spectral_config)
    return args


def _check_same(run_dir, args):
    """config.json de la recherche : écrit au premier worker, comparé pour les suivants."""
    path = os.path.join(run_dir, "config.json")
    mine = {k: getattr(args, k) for k in SHARED}
    # contenu de la configuration spectrale plutôt que son chemin (dossier déplacé, autre machine)
    mine["spectral_config"] = load_config(args.spectral_config) if args.spectral_config else None
    if os.path.exists(path):
        with open(path) as f:
            saved = json.load(f)
        diff = [k for k in SHARED if json.dumps(saved["shared"].get(k), sort_keys=True)
                != json.dumps(mine[k], sort_keys=True)]
        if diff:
            sys.exit(f"{run_dir} : recherche existante avec d'autres valeurs pour {', '.join(diff)}. "
                     "Reprendre les mêmes options, ou changer de --tuning_tag.")
        return
    tmp = f"{path}.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump({"shared": mine, "args": {k: v for k, v in vars(args).items() if k != "config"},
                   "command": " ".join([os.path.basename(sys.executable)] + sys.argv),
                   "created_at": datetime.now().isoformat(timespec="seconds")}, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def _spectral_name(path):
    """Nom court (default) si le fichier est dans configs/spectral/, sinon le chemin."""
    stem = spectral_stem(path)
    return stem if path and find_config(stem, SPECTRAL_DIR) == path else (path or '""')


def main(argv=None):
    args = parse_args(argv)
    run_dir = tuning_path(args.tuning_dir, args.dataset, args.arch, args.spectral_config, args.tuning_tag)
    os.makedirs(run_dir, exist_ok=True)
    direction = "maximize" if args.metric.endswith("accuracy") else "minimize"
    space = args.search_space
    if not args.export_only:
        _check_same(run_dir, args)
    search = open_search(args.backend, run_dir, space, direction, sampler=args.sampler, pruner=args.pruner,
                         seed=args.study_seed + args.worker, warmup_epochs=args.pruner_warmup_epochs,
                         max_epochs=args.epochs)
    header = {"modèle": f"{args.dataset} / {args.arch} / {os.path.basename(args.spectral_config or '-')}",
              "epochs par essai": args.epochs, "validation": f"{args.val_split:g} du train"}
    if not args.export_only:
        log.info(f"Recherche : {run_dir}  |  worker {args.worker}, {args.n_trials} essai(s), "
                 f"{args.metric} ({direction}), espace : {', '.join(space)}")
        from ..training import setup_device
        from ..tuning.objective import Objective
        setup_device(args.device, args.mixed_precision)
        objective = Objective(args, run_dir, args.metric, resolve_spectral_config)
        search.optimize(objective, args.n_trials, args.worker)
    # recette et espace de la recherche (config.json), pas ceux de cette commande (--export_only)
    recipe, metric, saved = vars(args), args.metric, os.path.join(run_dir, "config.json")
    if os.path.exists(saved):
        with open(saved) as f:
            recipe = json.load(f)["args"]
        space, metric = recipe["search_space"], recipe["metric"]
        direction = "maximize" if metric.endswith("accuracy") else "minimize"
        header["epochs par essai"], header["validation"] = recipe["epochs"], f"{recipe['val_split']:g} du train"
    elif args.export_only:
        sys.exit(f"{run_dir} : pas de recherche (config.json absent)")
    best = export_results(run_dir, search, space, recipe, metric, direction, header)
    if best is None:
        log.warning(f"{run_dir} : aucun essai terminé, pas de {FILE}")
        return
    log.info(f"Meilleur essai {best['number']} : {metric} = {best['value']:.4f} avec "
             + ", ".join(f"{k}={best['params'][k]}" for k in space if k in best["params"])
             + f"\n  -> {os.path.join(run_dir, FILE)}\n"
             f"Entraîner avec ces valeurs : python scripts/train.py --dataset {args.dataset} --arch {args.arch} "
             f"--spectral_config {_spectral_name(args.spectral_config)} --model_tuner"
             + (f" --tuning_dir {args.tuning_dir}" if args.tuning_dir != TUNING_DIR else "")
             + (f" --tuning_tag {args.tuning_tag}" if args.tuning_tag else ""))


if __name__ == "__main__":
    main()
