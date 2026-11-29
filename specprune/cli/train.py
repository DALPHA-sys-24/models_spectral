"""
Run d'expérience : entraîne un modèle du registre sur un dataset (images ou signaux) et
sauvegarde le run.

Datasets (--dataset) : cifar10, cifar100, mnist, fashion_mnist, tfds:<nom>, npz, folder, et pour
des signaux mnist1d, ucr:<Nom> (voir specprune/data.py). Exemple Fashion-MNIST :
    python scripts/train.py --dataset fashion_mnist --arch spectral_resnet20
Signaux : fichier .npz avec x en (N, T) ou (N, T, C) ; les mêmes modèles utilisent alors des
SpecCnn1D (--modality signal obligatoire pour (N, T, C), sinon lu comme des images (N, H, W)) :
    python scripts/train.py --dataset npz --data_path signaux.npz --modality signal --crop_pad 16
Signaux téléchargés automatiquement (MNIST-1D, archive UCR/UEA) :
    python scripts/train.py --dataset mnist1d --arch spectral_resnet20
    python scripts/train.py --dataset ucr:GunPoint --arch spectral_resnet20 --crop_pad 8

Recette par défaut (littérature ResNet CIFAR-10) : SGD momentum 0.9 Nesterov, lr 0.1,
batch 128, 200 epochs, cosine decay, weight decay 5e-4, augmentation pad 4 + crop +
flip horizontal (--augment auto : choisie selon le dataset, pas de flip pour MNIST),
normalisation par canal. Ordres de grandeur publiés sur CIFAR-10 : ResNet-20 ~91.3-92.5 %,
ResNet-32 ~92.5-93 %, ResNet-56 ~93-94 %.

Toutes les convolutions sont des SpecCnn2D (SpecCnn1D pour des signaux) ; le fichier
--spectral_config dit, couche par couche, quels poids elles entraînent (syntaxe dans
specprune/models/blocks.py, exemples dans configs/), de la même façon en 1D et en 2D.
Premier test : la première couche entraîne phi + lambda_in, les autres sont figées en Conv2D :
    python scripts/train.py --arch spectral_resnet20 --spectral_config configs/spectral/default.yaml
Référence classique (lambda_in = 1, lambda_out = 0, alpha = 1 figés partout), même recette :
    python scripts/train.py --arch spectral_resnet20 --spectral_config configs/spectral/classique.yaml

Rejouer un run à l'identique (les arguments donnés en plus remplacent ceux du run) :
    python scripts/train.py --from_config runs/<run>/config.json
    python scripts/train.py --from_config runs/<run>/config.json --seed 1

Hyperparamètres tunés : scripts/tune.py cherche la recette d'un modèle (dataset, architecture,
configuration spectrale) et l'enregistre dans runs_tuning/<dataset>/<arch>_<config>/tuned_params.yaml ;
--model_tuner la reprend (sans fichier : valeurs par défaut, avec un avertissement) :
    python scripts/tune.py --dataset mnist --arch spectral_resnet20 --n_trials 30
    python scripts/train.py --dataset mnist --arch spectral_resnet20 --model_tuner

Plusieurs runs identiques (graines 42 à 46), pour le pruning sur plusieurs graines :
    python scripts/train.py --dataset cifar10 --epochs 20 --n_runs 5 --run_name cifar10_5seeds
    -> runs/cifar10_5seeds/seed42/ ... seed46/ ; puis python scripts/prune.py runs/cifar10_5seeds/seed*

Répartir les graines d'un groupe entre plusieurs processus (cluster : une tâche Slurm par graine,
voir scripts/plan.py) : la tâche k sur n entraîne les graines d'indice k, k+n, k+2n...
    python scripts/train.py --dataset cifar10 --n_runs 5 --run_name cifar10_x5 --shard 0/5

Reprendre un entraînement interrompu (coupure, erreur mémoire...) à la dernière epoch terminée :
    python scripts/train.py --resume runs/<run>
    python scripts/train.py --resume runs/cifar10_5seeds        # les runs non terminés du groupe

Chaque run crée un dossier <out_dir>/<dataset>_<arch>_<date>_<heure>/ contenant :
    config.json          tous les arguments, le dataset (source, tailles, normalisation,
                         augmentation, classes), la configuration spectrale et le réglage de
                         chaque convolution, les paramètres, les versions, la commande
    command.sh           commande exacte du run
    spectral_config.json copie de la configuration spectrale utilisée
    history.csv          perte / précision par epoch
    metrics.json         précision finale et meilleure précision (test)
    spectral/            <couche>_lambda_in.npy : poids bruts lambda_in en fin d'entraînement,
                         (F, C/groups, Lh*Lw) en 2D, (F, C/groups, L) en 1D,
                         pour chaque couche où lambda_in est entraîné (aucun traitement)
    spectral/epoch_000/  les mêmes poids avant l'entraînement
    spectral/epoch_XXX/  instantanés toutes les N epochs (--spectral_every N)
    weights.weights.h5   poids finaux (sauf --no-save_weights)
    backup/              point de reprise (modèle et optimiseur, epoch par epoch), effacé à la fin
"""
import argparse
import json
import os
import sys

from ..data import available_datasets
from ..models import available_models
from ..training import resume, setup_device, train_runs
from .common import (DEFAULT_SPECTRAL_CONFIG, add_device, add_verbose, parser, resolve_spectral_config)
from ..utils.log import get_logger
from ..tuning.paths import TUNING_DIR, find_tuned_params, read_tuned_params, spectral_stem, tuning_path

log = get_logger(__name__)


def build_parser(doc=__doc__, config_dir="train", runs=True):
    """
    Options de l'entraînement. runs=False : seulement la recette (données, modèle, couches
    spectrales, optimisation, exécution), sans les options propres aux runs (--from_config,
    --resume, --n_runs, --out_dir, --model_tuner...) ; sert au tuner (cli/tune.py).
    """
    p = parser(doc, config_dir, dataset_config=True)
    if runs:
        p.add_argument("--from_config", default="",
                       help="config.json d'un run précédent : reprend tous ses arguments")
        p.add_argument("--resume", default="",
                       help="run (ou groupe de --n_runs) interrompu à reprendre à la dernière epoch terminée")

    g = p.add_argument_group("données")
    g.add_argument("--dataset", default="cifar10",
                   help=f"un parmi {available_datasets()}")
    g.add_argument("--data_path", default="", help="fichier .npz ou dossier (npz, folder)")
    g.add_argument("--dataset_config", default="auto",
                   help="réglages propres au dataset, appliqués avant --config : auto = "
                        "configs/datasets/<dataset>.yaml s'il existe ; none ; ou un nom / fichier")
    g.add_argument("--modality", choices=["auto", "image", "signal"], default="auto",
                   help="auto = signal si x est (N, T), image sinon ; signal pour un npz (N, T, C)")
    g.add_argument("--augment", choices=["auto", "none", "crop", "crop_flip"], default="auto",
                   help="auto = défaut du dataset (crop_flip ; crop pour mnist et les signaux)")
    g.add_argument("--crop_pad", type=int, default=4,
                   help="padding avant le crop aléatoire (pixels, ou pas de temps pour un signal)")
    g.add_argument("--stream", action="store_true",
                   help="folder : images lues depuis le disque pendant l'entraînement, au lieu d'être "
                        "toutes chargées en mémoire (grands datasets)")
    g.add_argument("--image_size", type=int, default=0,
                   help="redimensionne les images en NxN (0 = taille d'origine)")
    g.add_argument("--val_split", type=float, default=0.0,
                   help="part du train gardée pour la validation (0 = valider sur le test)")
    g.add_argument("--train_subset", type=int, default=0, help="n premiers exemples (0 = tous)")
    g.add_argument("--test_subset", type=int, default=0)

    g = p.add_argument_group("modèle")
    g.add_argument("--arch", default="spectral_resnet20", choices=available_models())
    g.add_argument("--width", type=float, default=1.0, help="multiplicateur de filtres")
    g.add_argument("--dropout", type=float, default=0.0)

    g = p.add_argument_group("couches spectrales")
    g.add_argument("--spectral_config", default=DEFAULT_SPECTRAL_CONFIG,
                   help="fichier JSON : quelles couches sont spectrales et quels poids elles "
                        "entraînent ; configs/spectral/classique.yaml = modèle classique ; \"\" = défauts des couches")
    g.add_argument("--spectral_every", type=int, default=0,
                   help="instantané de lambda_in toutes les N epochs (0 = fin seulement)")

    g = p.add_argument_group("optimisation")
    g.add_argument("--epochs", type=int, default=200)
    g.add_argument("--batch_size", type=int, default=128)
    g.add_argument("--optimizer", choices=["sgd", "adamw"], default="sgd")
    g.add_argument("--lr", type=float, default=0.1)
    g.add_argument("--momentum", type=float, default=0.9)
    g.add_argument("--nesterov", action=argparse.BooleanOptionalAction, default=True)
    g.add_argument("--weight_decay", type=float, default=5e-4,
                   help="appliqué aux noyaux, BN et Dense ; jamais aux poids spectraux")
    g.add_argument("--schedule", choices=["cosine", "step", "constant"], default="cosine")
    g.add_argument("--step_epochs", type=int, nargs="+", default=[100, 150],
                   help="epochs où lr est multiplié par 0.1 (--schedule step)")
    g.add_argument("--warmup_epochs", type=int, default=0)
    g.add_argument("--label_smoothing", type=float, default=0.0)

    g = p.add_argument_group("exécution")
    add_device(g)
    g.add_argument("--mixed_precision", action=argparse.BooleanOptionalAction, default=False)
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=False,
                   help="opérations déterministes (résultats identiques d'un run à l'autre, plus lent)")
    add_verbose(g)
    if not runs:
        return p

    g = p.add_argument_group("hyperparamètres tunés (voir scripts/tune.py)")
    g.add_argument("--model_tuner", action=argparse.BooleanOptionalAction, default=False,
                   help="reprend les hyperparamètres trouvés par scripts/tune.py pour ce dataset, cette "
                        "architecture et cette configuration spectrale (<tuning_dir>/<dataset>/<arch>_"
                        "<config spectrale>[_<tuning_tag>]/tuned_params.yaml) ; s'il n'y en a pas, "
                        "valeurs par défaut. Une option donnée en ligne de commande l'emporte toujours")
    g.add_argument("--tuning_dir", default=TUNING_DIR, help="dossier des recherches (scripts/tune.py)")
    g.add_argument("--tuning_tag", default="", help="étiquette de la recherche (--tuning_tag de tune.py)")
    g.add_argument("--tuned_params", default="",
                   help="fichier tuned_params.yaml à utiliser directement (implique --model_tuner)")

    g = p.add_argument_group("runs")
    g.add_argument("--n_runs", type=int, default=1,
                   help="nombre de runs identiques (graines seed, seed+1, ...), rangés dans "
                        "<out_dir>/<run_name ou dataset_arch_date_xN>/seed<k>/")
    g.add_argument("--shard", default="",
                   help='"k/n" : avec --n_runs, n\'entraîner que les graines d\'indice k, k+n... '
                        "(un processus ou une tâche Slurm par part)")
    g.add_argument("--out_dir", default="runs")
    g.add_argument("--run_name", default="", help="nom du dossier (défaut : <dataset>_<arch>_<date>)")
    g.add_argument("--save_weights", action=argparse.BooleanOptionalAction, default=True)
    return p


def parse_args(argv=None):
    """Arguments de la ligne de commande ; avec --from_config, ceux du run indiqué par défaut."""
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.from_config:
        with open(args.from_config) as f:
            saved = json.load(f)
        # les valeurs tunées d'un run rejoué sont déjà dans ses arguments : pas de nouvelle recherche
        defaults = {k: v for k, v in saved["args"].items()
                    if k not in ("from_config", "run_name", "n_runs", "resume", "shard", "config",
                                 "model_tuner", "tuned_params", "tuned_info", "dataset_config")}
        # La configuration spectrale est relue depuis la copie faite dans le dossier du run.
        copy_path = os.path.join(os.path.dirname(os.path.abspath(args.from_config)),
                                 "spectral_config.json")
        if os.path.exists(copy_path):
            defaults["spectral_config"] = copy_path
        ap.set_defaults(**defaults)
        ap.dataset_config = False   # les réglages du dataset sont déjà dans les arguments du run
        args = ap.parse_args(argv)
    args.tuned_info = None
    if (args.model_tuner or args.tuned_params) and not args.resume:
        apply_tuned(ap, args, argv)
    return args


def apply_tuned(ap, args, argv=None):
    """
    --model_tuner : remplace les valeurs de la recette par celles de tuned_params.yaml (scripts/tune.py),
    sauf les options données explicitement en ligne de commande. Ordre de priorité : défauts <
    --from_config < --config < valeurs tunées < ligne de commande. Pas de fichier : valeurs par défaut.
    """
    path = args.tuned_params or find_tuned_params(args.tuning_dir, args.dataset, args.arch,
                                                  args.spectral_config, args.tuning_tag)
    if not path or not os.path.exists(path):
        where = args.tuned_params or tuning_path(args.tuning_dir, args.dataset, args.arch,
                                                 args.spectral_config, args.tuning_tag)
        if args.tuned_params:
            sys.exit(f"--tuned_params {args.tuned_params} : fichier introuvable")
        log.warning(f"--model_tuner : pas de paramètres tunés pour {args.dataset} / {args.arch} / "
                    f"{spectral_stem(args.spectral_config)} ({where}/tuned_params.yaml absent) : "
                    "valeurs par défaut utilisées. Lancer d'abord scripts/tune.py.")
        args.tuned_params = ""
        return
    tuned = read_tuned_params(path)
    explicit = explicit_options(ap, argv)
    actions = {a.dest: a for a in ap._actions}
    applied, kept = {}, []
    for key, value in tuned.items():
        if key not in actions:
            log.warning(f"{path} : option inconnue « {key} » ignorée")
            continue
        if key in explicit:
            kept.append(key)
            continue
        value = ap._convert(actions[key], value, path)
        setattr(args, key, value)
        applied[key] = value
    args.tuned_params = os.path.abspath(path)
    args.tuned_info = {"file": args.tuned_params, "applied": applied, "kept_from_command_line": kept}
    log.info(f"Hyperparamètres tunés ({path}) : "
             + ", ".join(f"{k}={v}" for k, v in applied.items())
             + (f" ; gardés de la ligne de commande : {', '.join(kept)}" if kept else ""))


def explicit_options(ap, argv=None):
    """Options écrites en ligne de commande (hors --config) : noms des destinations."""
    sentinel = object()
    ns = argparse.Namespace(**{a.dest: sentinel for a in ap._actions
                               if a.dest not in ("help", "config")})
    ns, _ = argparse.ArgumentParser.parse_known_args(ap, sys.argv[1:] if argv is None else list(argv), ns)
    return {k for k, v in vars(ns).items() if v is not sentinel and k != "config"}


def main(argv=None):
    args = parse_args(argv)
    if args.resume:
        return resume(args)
    if args.n_runs < 1:
        sys.exit("--n_runs doit valoir au moins 1")
    args.spectral_config = resolve_spectral_config(args.spectral_config)
    gpus = setup_device(args.device, args.mixed_precision)
    train_runs(args, gpus)


if __name__ == "__main__":
    main()
