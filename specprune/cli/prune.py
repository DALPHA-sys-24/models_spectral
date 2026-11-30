"""
Pruning d'ordre p des poids spectraux d'un ou plusieurs runs de scripts/train.py.

Pour chaque run et chaque ordre p (fraction de poids retirés, de 0 à 1) :
    pre   pruning des lambda_in du modèle entraîné, puis prédiction directe sur le test
    post  pruning des lambda_in, valeurs spectrales figées (lambda_in, lambda_out, alpha),
          réentraînement des seuls filtres phi, puis prédiction sur le test
    both  les deux, avec les mêmes masques (comparaison directe)
Chaque p repart du modèle entraîné du run (weights.weights.h5) ; les données sont celles du run
(même dataset, mêmes sous-ensembles, même normalisation).

Exemples :
    # pré-training : précision selon p, sans réentraînement
    python scripts/prune.py runs/cifar10_spectral_resnet20_20261030_101500

    # post-training : 50 epochs de réentraînement des phi pour chaque p
    python scripts/prune.py runs/cifar10_spectral_resnet20_20261030_101500 --mode post --epochs 50

    # les deux, sur plusieurs runs (graines) : médiane et bande 5 %-95 % par p
    python scripts/prune.py runs/mnist1d_spectral_resnet20_* --mode both --p 0 0.25 0.5 0.75 0.9

    # pixels retirés pour tous les filtres (mixte), ou poids par poids dans chaque filtre (gradient)
    python scripts/prune.py runs/<run> --method mixte

    # toutes les couches où lambda_in est entraîné, un seul seuil pour toutes (pruning global)
    python scripts/prune.py runs/<run> --layers trained --scope global

    # alpha (ou lambda_out) des couches 1 à 5, même si ces poids n'ont pas été entraînés
    python scripts/prune.py runs/<run> --param alpha --layers 1-5

    # contrôle : même méthode, même nombre de pixels retirés, mais choisis au hasard
    python scripts/prune.py runs/cifar10_5seeds/seed* --method mixte --random_baseline

    # reprendre un pruning interrompu (les lignes déjà faites sont sautées)
    python scripts/prune.py --resume runs_pruning/cifar10_spectral_resnet20_both_20261030_120000

    # répartir le travail (runs x p) sur deux GPU : un processus par GPU, résultats réunis à la fin
    python scripts/prune.py runs/cifar10_5seeds/seed* --mode post --gpus 0 1

Réglages du pruning (voir specprune/prune.py) :
    --param        poids élagué : lambda_in (défaut), lambda_out ou alpha
    --layers       trained (couches où ce poids est entraîné, défaut), "*", "0", "1-5", "0,3"
    --method       gradient  par filtre, percentile sur tous les |w| du filtre, poids par poids
                   element   par filtre, score d'un pixel = somme des |w| sur les canaux (défaut)
                   mixte     comme element, mais score sommé sur tous les filtres
    --criterion    percentile (défaut : |w| < percentile d'ordre p mis à zéro) ou rank (round(p*n))
    --scope        layer (défaut : chaque couche perd p) ou global (un seuil pour toutes les couches)
    --random_baseline  masque de contrôle : scores aléatoires classés à la place des |w|
Chaque couche est traitée séparément (sauf --scope global) ; les positions de padding de lambda_in sont exclues
(--include_padding pour les compter). Les runs donnés ensemble doivent être comparables (même
dataset, architecture et configuration spectrale) : sinon le script s'arrête (--allow_mixed pour
passer outre).

Post-training : --train phi (défaut, seuls les phi bougent ; gamma/beta des BatchNorm et tête
figés, les BatchNorm normalisant avec les statistiques du batch) ou
non_spectral (phi + BatchNorm + tête). Recette : celle du run (optimiseur, batch, weight decay,
schedule, augmentation), avec --epochs 50 et le même lr que le run par défaut ; tout se change en option.

Sorties dans <out_dir>/<dataset>_<arch>_<mode>_<date>/ (données seulement ; les figures se font
avec scripts/plot.py, qui les range dans <dossier>/figures/) :
    config.json       arguments, runs traités, commande, versions
    results.csv       une ligne par (run, mode, p, répétition) : poids retirés, précision, perte...
                      (avec --gpus : results_part<k>.csv, un par processus, lus ensemble)
    summary.csv       par (mode, p) : n, moyenne, médiane, quantiles 5 % et 95 %, écart-type
    results_all.csv   (tâches Slurm, --gpus) toutes les parts réunies, écrit par --finish
    <run>/masks/p0.50.npz          masques gardés (True = conservé) de chaque couche élaguée
    <run>/post/p0.50_r0/history.csv  réentraînement (+ weights.weights.h5 avec --save_weights)
"""
import argparse
import csv
import gc
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import tensorflow as tf

from .. import FORMAT_VERSION, PROJECT_ROOT
from ..prune import DEFAULT_P, PruneConfig
from ..checks import check_format, runs_differences, spectral_warnings
from ..data import make_tf_datasets
from ..layers import set_fast_path
from ..prune import (CRITERIA, PARAMS, SCOPES, apply_masks, evaluate_pruned, freeze_spectral,
                     get_spectral_values, masks_for, method_names, save_weights, select_layers)
from ..runs import (WEIGHTS_FILE, environment_info, layer_geometry, load_run, load_run_data,
                    read_config, spectral_layers, test_dataset)
from ..training import compile_agent, onehot_datasets, recipe_from_run, setup_device
from .common import add_verbose, dataset_tag, parse_shard, parser
from ..utils.log import get_logger

log = get_logger(__name__)

RESULT_FIELDS = ["run", "mode", "p", "repeat", "seed", "pruned", "total", "fraction_pruned",
                 "test_accuracy", "test_loss", "final_train_accuracy", "epochs", "lr",
                 "train_time_s", "pruned_per_layer"]


def parse_args(argv=None):
    p = parser(__doc__, "prune")
    p.add_argument("run_dirs", nargs="*", help="dossiers de run (scripts/train.py)")
    p.add_argument("--resume", default="", help="dossier d'un pruning à reprendre")

    g = p.add_argument_group("pruning")
    g.add_argument("--mode", choices=["pre", "post", "both"], default="pre")
    g.add_argument("--p", type=float, nargs="+", default=DEFAULT_P,
                   help="ordres p : fractions de poids retirés, de 0 à 1")
    g.add_argument("--param", choices=PARAMS, default="lambda_in")
    g.add_argument("--layers", default="trained",
                   help='"trained", "*", "0", "1-5", "0,3,5-7" (indices de convolution)')
    g.add_argument("--method", choices=method_names(), default="element",
                   help="gradient (poids par poids dans chaque filtre), element (pixels de chaque "
                        "filtre, tous canaux), mixte (pixels pour tous les filtres)")
    g.add_argument("--criterion", choices=CRITERIA, default="percentile")
    g.add_argument("--scope", choices=SCOPES, default="layer",
                   help="layer : chaque couche perd une fraction p ; global : un seul seuil pour "
                        "toutes les couches visées (--layers)")
    g.add_argument("--allow_frozen", action="store_true",
                   help="--scope global : accepter des couches où --param n'est pas entraîné "
                        "(refusé par défaut : le seuil commun viderait les couches entraînées)")
    g.add_argument("--include_padding", action="store_true",
                   help="classer aussi les positions de padding de lambda_in")
    g.add_argument("--random_baseline", action=argparse.BooleanOptionalAction, default=False,
                   help="masque de contrôle : même méthode et même nombre de poids ou de pixels retirés, "
                        "mais classés sur des scores aléatoires au lieu de |lambda_in|")
    g.add_argument("--random_seed", type=int, default=None,
                   help="graine des scores aléatoires (défaut : graine du run, différente pour chaque run)")

    g = p.add_argument_group("post-training (réentraînement des phi)")
    g.add_argument("--train", choices=["phi", "non_spectral"], default="phi",
                   help="phi = seuls les filtres ; non_spectral = phi + BatchNorm + tête")
    g.add_argument("--epochs", type=int, default=50)
    g.add_argument("--lr", type=float, default=None, help="défaut : lr du run")
    g.add_argument("--batch_size", type=int, default=None, help="défaut : celui du run")
    g.add_argument("--optimizer", choices=["sgd", "adamw"], default=None, help="défaut : celui du run")
    g.add_argument("--weight_decay", type=float, default=None, help="défaut : celui du run")
    g.add_argument("--schedule", choices=["cosine", "step", "constant"], default=None,
                   help="défaut : celui du run")
    g.add_argument("--warmup_epochs", type=int, default=0)
    g.add_argument("--repeats", type=int, default=1,
                   help="réentraînements par p (graines seed, seed+1...)")
    g.add_argument("--seed", type=int, default=None, help="défaut : graine du run")
    g.add_argument("--save_weights", action="store_true",
                   help="enregistrer les poids de chaque modèle réentraîné (volumineux)")

    g = p.add_argument_group("exécution")
    g.add_argument("--device", default=None,
                   help='"/GPU:0" (défaut), "/CPU:0"... ; avec --resume : celui du pruning repris')
    g.add_argument("--gpus", type=int, nargs="+", default=None,
                   help="répartir le travail sur ces GPU (ex. --gpus 0 1) : un processus par GPU")
    g.add_argument("--shard", default="",
                   help='"k/n" (avec --resume) : ne faire que la part k sur n du travail. Unité : '
                        "un run en pré-training, un (run, p, répétition) en post-training. "
                        "Posé par --gpus, ou une tâche Slurm par part (scripts/plan.py)")
    g.add_argument("--finish", action="store_true",
                   help="avec --resume : seulement réunir les résultats des parts (summary.csv), sans GPU")
    g.add_argument("--prepare", action="store_true",
                   help="créer le dossier et sa configuration sans rien calculer (avant des --shard)")
    g.add_argument("--allow_mixed", action="store_true",
                   help="accepter des runs non comparables (dataset, architecture, configuration)")
    g.add_argument("--out_dir", default="runs_pruning")
    g.add_argument("--name", default="", help="nom du dossier (défaut : <dataset>_<arch>_<mode>_<date>)")
    add_verbose(g, default=0)
    args = p.parse_args(argv)
    if not args.resume and not args.run_dirs:
        p.error("donner au moins un dossier de run, ou --resume")
    if any(not 0.0 <= x <= 1.0 for x in args.p):
        p.error("--p : fractions entre 0 et 1")
    return args


# --- Résultats ------------------------------------------------------------------------

def row_key(row):
    return (row["run"], row["mode"], f"{float(row['p']):.4f}", int(row["repeat"]))


def read_results(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def results_path(out_dir, shard):
    """Fichier de résultats de ce processus : results.csv, ou results_part<k>.csv avec --gpus."""
    return os.path.join(out_dir, f"results_part{shard[0]}.csv" if shard else "results.csv")


def read_all_results(out_dir):
    """Toutes les lignes du dossier (results.csv et les parties des processus --gpus), sans doublon."""
    rows = {}
    for path in [os.path.join(out_dir, "results.csv")] + sorted(glob.glob(os.path.join(out_dir, "results_part*.csv"))):
        for r in read_results(path):
            rows[row_key(r)] = r
    return list(rows.values())


def write_results(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RESULT_FIELDS)
        w.writeheader()
        w.writerows(rows)


def summarize(rows, out_dir):
    """summary.csv : statistiques de la précision test par (mode, p), tous runs et répétitions."""
    groups = {}
    for r in rows:
        groups.setdefault((r["mode"], float(r["p"])), []).append(float(r["test_accuracy"]))
    summary = []
    for (mode, p), accs in sorted(groups.items()):
        a = np.array(accs)
        summary.append({"mode": mode, "p": p, "n": len(a), "mean": a.mean(), "median": np.median(a),
                        "q05": np.quantile(a, 0.05), "q95": np.quantile(a, 0.95), "std": a.std()})
    with open(os.path.join(out_dir, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in s.items()}
                    for s in summary)
    return summary


# --- Pruning d'un run -------------------------------------------------------------------

def memory_used() -> str:
    """Mémoire GPU utilisée (ou rien sans GPU), pour suivre une éventuelle accumulation."""
    try:
        info = tf.config.experimental.get_memory_info("GPU:0")
        return f"GPU {info['current'] / 2**30:.2f} Gio (pic {info['peak'] / 2**30:.2f} Gio)"
    except (ValueError, RuntimeError):
        return ""


def optimizer_reset(agent):
    """
    Crée les variables de l'optimiseur et renvoie une fonction qui les remet à leur état
    initial (moments, compteur d'itérations donc schedule), sans recompiler le modèle.
    """
    opt = agent.optimizer
    opt.build(agent.trainable_variables)
    initial = [v.numpy().copy() for v in opt.variables]

    def reset():
        for var, value in zip(opt.variables, initial):
            var.assign(value)
    return reset


def train_args(cfg, run_args):
    """Recette du post-training : celle du run, avec les options données en plus (même lr que le run par défaut)."""
    return recipe_from_run(run_args, epochs=cfg.epochs,
                           lr=cfg.lr if cfg.lr is not None else run_args["lr"],
                           batch_size=cfg.batch_size, optimizer=cfg.optimizer,
                           weight_decay=cfg.weight_decay, schedule=cfg.schedule,
                           warmup_epochs=cfg.warmup_epochs)


def evaluate(agent, test_ds):
    loss, acc = agent.evaluate(test_ds, verbose=0)
    return float(acc), float(loss)


class Results:
    """Lignes de ce processus (fichier `path`) et clés déjà faites (tous les processus)."""

    def __init__(self, out_dir, shard):
        self.path = results_path(out_dir, shard)
        self.rows = read_results(self.path)
        self.done = {row_key(r) for r in read_all_results(out_dir)}

    def has(self, run, mode, p, repeat=0) -> bool:
        return (run, mode, f"{p:.4f}", repeat) in self.done

    def record(self, row) -> None:
        self.rows.append(row)
        self.done.add(row_key(row))
        write_results(self.path, self.rows)


@dataclass
class RunJob:
    """Un run à élaguer : configuration, part de ce processus, masques calculés une fois."""
    cfg: PruneConfig
    shard: tuple
    index: int
    run_dir: str
    out_dir: str
    results: Results
    name: str = ""
    run_args: dict = None
    reports: dict = None
    original: dict = None

    def mine(self, p_index, r=0, mode="post") -> bool:
        """
        Tâche de ce processus ? Avec --shard k/n : en pré-training l'unité est le run (évaluer
        tous ses p coûte peu, recharger le run coûte plus) ; en post-training, chaque
        (run, p, répétition) est une unité, réentraînée à part.
        """
        if not self.shard:
            return True
        k, n = self.shard
        if mode == "pre":
            return self.index % n == k
        return ((self.index * len(self.cfg.p) + p_index) * self.cfg.repeats + r) % n == k

    def todo(self, mode):
        """(indice de p, p, répétition) restant à faire pour ce mode."""
        reps = self.cfg.repeats if mode == "post" else 1
        return [(i, p, r) for i, p in enumerate(self.cfg.p) for r in range(reps)
                if not self.results.has(self.name, mode, p, r) and self.mine(i, r, mode)]

    @property
    def run_out(self):
        return os.path.join(self.out_dir, self.name)

    def row(self, mode, p, repeat, **values):
        rep = self.reports[p]
        return {"run": self.name, "mode": mode, "p": f"{p:.4f}", "repeat": repeat, "seed": "",
                "pruned": rep.pruned, "total": rep.total, "fraction_pruned": f"{rep.fraction:.4f}",
                "final_train_accuracy": "", "epochs": 0, "lr": "", "train_time_s": "",
                "pruned_per_layer": ";".join(f"{k}:{v:.4f}" for k, v in rep.per_layer().items()),
                **values}


def _write_once(target, write):
    """Écrit un fichier d'un coup (fichier temporaire puis renommage), s'il n'existe pas déjà :
    identique dans tous les processus --shard."""
    if os.path.exists(target):
        return
    root, ext = os.path.splitext(target)
    tmp = f"{root}.{os.getpid()}.tmp{ext}"
    write(tmp)
    os.replace(tmp, target)


def compute_run_masks(job, agent):
    """Masques de tous les p sur les valeurs entraînées, écrits dans <run>/masks/."""
    cfg = job.cfg
    targets = select_layers(agent, cfg.layers, cfg.param)
    random_seed = None
    if cfg.random_baseline:
        random_seed = (cfg.random_seed + job.index if cfg.random_seed is not None
                       else job.run_args.get("seed", 42))   # une graine par run
        log.info(f"  Masque de contrôle : scores aléatoires (graine {random_seed}) au lieu de |{cfg.param}|")
    job.original, job.reports = masks_for(agent, cfg.p, [l.name for l in targets], cfg.param, cfg.method,
                                          cfg.criterion, cfg.include_padding, random_seed,
                                          cfg.scope, cfg.allow_frozen)
    if all(np.ptp(v) == 0 for v in job.original.values()):
        log.warning(f"  Attention : toutes les valeurs de {cfg.param} sont égales (poids non entraîné) : "
                    "le classement par magnitude est arbitraire.")
    masks_dir = os.path.join(job.run_out, "masks")
    os.makedirs(masks_dir, exist_ok=True)
    # géométrie des couches élaguées (figures : remettre les masques en image, toute couche)
    all_layers = spectral_layers(agent)
    geometry = {"param": cfg.param, "scope": cfg.scope,
                "layers": [layer_geometry(l, all_layers.index(l)) for l in targets]}

    def dump(path):
        with open(path, "w") as f:
            json.dump(geometry, f, indent=2)
    _write_once(os.path.join(masks_dir, "layers.json"), dump)
    for p, rep in job.reports.items():
        _write_once(os.path.join(masks_dir, f"p{p:.2f}.npz"), lambda path: np.savez_compressed(path, **rep.masks))
    return targets


def run_pre(job, agent, config, test_ds, targs):
    """Pré-training : prédiction directe du modèle élagué, pour chaque p."""
    compile_agent(agent, targs, 1)
    for _, p, _ in job.todo("pre"):
        acc, loss = evaluate_pruned(agent, job.reports[p], job.original, test_ds)
        job.results.record(job.row("pre", p, 0, test_accuracy=f"{acc:.4f}", test_loss=f"{loss:.4f}"))
        log.info(f"  pre   p={p:.2f}  retirés {job.reports[p].fraction:6.1%}  précision {acc:.4f}")
        if p == 0.0 and abs(acc - config.get("test_accuracy", acc)) > 2e-3:
            log.warning(f"  Attention : précision à p=0 ({acc:.4f}) différente de celle du run "
                        f"({config['test_accuracy']:.4f}) ; vérifier les données et les poids.")


def run_post(job, data, targs):
    """Post-training : valeurs spectrales figées, réentraînement des phi, pour chaque (p, répétition)."""
    cfg = job.cfg
    train, val, test, info = data
    seed = cfg.seed if cfg.seed is not None else job.run_args.get("seed", 42)
    train_ds, val_ds, test_ds = make_tf_datasets(train, val, test, info, targs.batch_size,
                                                 job.run_args.get("crop_pad", 4), seed)
    if targs.label_smoothing:
        train_ds, val_ds, test_ds = onehot_datasets([train_ds, val_ds, test_ds], info.num_classes)
    steps = len(train[0]) // targs.batch_size
    # Un seul modèle pour tous les p : on recharge ses poids entraînés à chaque p (créer un
    # modèle par p fait grossir la mémoire du GPU jusqu'à l'erreur « Out of memory »).
    agent, _ = load_run(job.run_dir)
    # valeurs entraînées gardées en mémoire, remises à chaque p (par variable : ne dépend pas
    # de l'ordre des poids, que freeze_spectral change sous Keras 2)
    trained = [(v, v.numpy()) for v in agent.weights]
    counts = freeze_spectral(agent, cfg.train)
    compile_agent(agent, targs, steps)
    reset_optimizer = optimizer_reset(agent)
    for _, p, r in job.todo("post"):
        rep = job.reports[p]
        tf.keras.utils.set_random_seed(seed + r)
        for var, value in trained:                # modèle entraîné du run
            var.assign(value)
        apply_masks(agent, rep.masks, cfg.param)
        reset_optimizer()                         # momentum et schedule repartent de zéro
        folder = os.path.join(job.run_out, "post", f"p{p:.2f}_r{r}")
        os.makedirs(folder, exist_ok=True)
        t0 = time.time()
        history = agent.fit(train_ds, validation_data=val_ds, epochs=targs.epochs,
                            callbacks=[tf.keras.callbacks.CSVLogger(os.path.join(folder, "history.csv")),
                                       tf.keras.callbacks.TerminateOnNaN()],
                            verbose=cfg.verbose)
        elapsed = time.time() - t0
        if not np.isfinite(history.history["loss"][-1]):
            log.warning(f"  Attention : réentraînement divergé (perte nan) à p={p:.2f} : "
                        "réduire --lr (ex. --lr 0.01).")
        acc, loss = evaluate(agent, test_ds)
        # contrôle : les valeurs élaguées sont restées à zéro
        pruned_values = get_spectral_values(agent, cfg.param, list(rep.masks))
        assert all(np.all(v[~rep.masks[k]] == 0) for k, v in pruned_values.items())
        if cfg.save_weights:
            save_weights(agent, os.path.join(folder, WEIGHTS_FILE))  # ordre d'origine (Keras 2)
        job.results.record(job.row("post", p, r, seed=seed + r, test_accuracy=f"{acc:.4f}",
                                   test_loss=f"{loss:.4f}",
                                   final_train_accuracy=f"{history.history['accuracy'][-1]:.4f}",
                                   epochs=targs.epochs, lr=targs.lr, train_time_s=round(elapsed, 1)))
        log.info(f"  post  p={p:.2f}  r={r}  retirés {rep.fraction:6.1%}  précision {acc:.4f}"
                 f"  ({counts['trainable']} paramètres réentraînés, {elapsed:.0f} s)")
        del history, pruned_values
        gc.collect()
        mem = memory_used()
        if mem:
            log.info(f"    mémoire {mem}")
    del agent
    tf.keras.backend.clear_session()


def prune_run(job: RunJob):
    """Pré et/ou post-training pour toutes les valeurs de p d'un run ; ajoute les lignes aux résultats."""
    cfg = job.cfg
    job.name = read_config(job.run_dir)["run_name"]
    if not any(job.todo(m) for m in cfg.modes):
        log.info(f"\n=== {job.name} : déjà fait")
        return
    agent, config = load_run(job.run_dir)
    job.run_args = config["args"]
    data = load_run_data(config)
    if job.index == 0 or not job.shard:
        for warning in spectral_warnings(agent):
            log.warning(f"  Attention : {warning}")
    targets = select_layers(agent, cfg.layers, cfg.param)
    log.info(f"\n=== {job.name} : {data[3].name} {data[3].input_shape}, {job.run_args['arch']} ; "
             f"{cfg.param} de {[l.name for l in targets]}")
    compute_run_masks(job, agent)
    targs = train_args(cfg, job.run_args)
    if "pre" in cfg.modes:
        run_pre(job, agent, config, test_dataset(data[2], data[3], job.run_args), targs)
    del agent
    tf.keras.backend.clear_session()
    if "post" in cfg.modes:
        run_post(job, data, targs)


def launch_shards(gpus, verbose, out_dir):
    """--gpus : un processus par GPU sur le même dossier, chacun avec sa part des tâches."""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [PROJECT_ROOT, os.environ.get("PYTHONPATH")]))}
    procs = []
    for k, gpu in enumerate(gpus):
        cmd = [sys.executable, "-m", "specprune.cli.prune", "--resume", out_dir,
               "--shard", f"{k}/{len(gpus)}", "--device", f"/GPU:{gpu}", "--verbose", str(verbose)]
        journal = open(os.path.join(out_dir, f"log_gpu{gpu}.txt"), "w")
        log.info(f"GPU {gpu} : {' '.join(cmd)}  (journal : {journal.name})")
        procs.append((gpu, subprocess.Popen(cmd, env=env, stdout=journal, stderr=subprocess.STDOUT), journal))
    failed = []
    for gpu, proc, journal in procs:
        if proc.wait() != 0:
            failed.append(gpu)
        journal.close()
    if failed:
        log.error(f"Échec sur les GPU {failed} : voir log_gpu<k>.txt ; relancer avec --resume {out_dir}")


def new_pruning(args):
    """Nouveau dossier de pruning : runs vérifiés comparables, nom par défaut."""
    try:
        configs = [read_config(d) for d in args.run_dirs]
    except (ValueError, FileNotFoundError) as e:
        sys.exit(f"Erreur : {e}")
    diffs = runs_differences(configs, [os.path.basename(os.path.normpath(d)) for d in args.run_dirs])
    if diffs and not args.allow_mixed:
        sys.exit("Runs non comparables (leurs résultats seraient agrégés) :\n  " + "\n  ".join(diffs)
                 + "\nLancer un pruning par groupe de runs, ou --allow_mixed pour passer outre.")
    cfg = PruneConfig.from_args(args).replace(run_dirs=[os.path.abspath(d) for d in args.run_dirs])
    first = configs[0]
    tag = "_random" if cfg.random_baseline else ""
    name = cfg.name or f"{dataset_tag(first['dataset']['name'])}_{first['args']['arch']}_{cfg.mode}{tag}_{datetime.now():%Y%m%d_%H%M%S}"
    out_dir = os.path.join(cfg.out_dir, name)
    saved_path = os.path.join(out_dir, "config.json")
    if args.prepare and os.path.exists(saved_path):
        # plan relancé : dossier déjà préparé avec les mêmes réglages -> rien à faire (les tâches prune
        # reprennent là où elles en sont) ; d'autres réglages -> refus, pour ne pas mélanger les résultats
        with open(saved_path) as f:
            saved = json.load(f)["args"]
        new = cfg.to_dict()
        diff = [k for k in new if k not in ("device", "verbose")
                and json.dumps(saved.get(k), sort_keys=True) != json.dumps(new[k], sort_keys=True)]
        if diff:
            sys.exit(f"{out_dir} existe déjà avec d'autres réglages ({', '.join(diff)}) : changer --name, "
                     "ou supprimer ce dossier")
        log.info(f"{out_dir} : déjà préparé avec les mêmes réglages")
        return None, out_dir
    os.makedirs(out_dir)
    return cfg, out_dir


def resumed_pruning(args):
    """--resume : configuration enregistrée ; seules --device et --verbose de la commande la remplacent."""
    out_dir = args.resume
    with open(os.path.join(out_dir, "config.json")) as f:
        saved = json.load(f)
    check_format(saved, out_dir)
    if "method" not in saved["args"]:
        sys.exit(f"{out_dir} vient de l'ancienne version (granularity/scope) : relancer le pruning.")
    cfg = PruneConfig.from_dict(saved["args"])
    cli = {k: getattr(args, k) for k in ("device", "verbose") if getattr(args, k) is not None}
    return cfg.replace(**cli), out_dir, saved


def write_config(cfg, out_dir, saved=None):
    now = datetime.now().isoformat(timespec="seconds")
    config = {"format_version": FORMAT_VERSION, "args": cfg.to_dict(), "runs": list(cfg.run_dirs),
              "command": " ".join([os.path.basename(sys.executable)] + sys.argv),
              "environment": environment_info(tf.config.list_physical_devices("GPU")),
              "started_at": now}
    if saved:
        config["started_at"] = saved.get("started_at", now)
        config["command"] = saved.get("command", config["command"])
        config["resumed_at"] = saved.get("resumed_at", []) + [now]
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)


def main(argv=None):
    args = parse_args(argv)
    shard = parse_shard(args.shard) if args.shard else ()
    if shard and not args.resume:
        sys.exit("--shard s'utilise avec --resume <dossier> (créé avant par --prepare)")
    if args.finish:
        if not args.resume:
            sys.exit("--finish s'utilise avec --resume <dossier>")
        return finish(args.resume, expected=True)
    try:
        cfg, out_dir, saved = resumed_pruning(args) if args.resume else (*new_pruning(args), None)
    except ValueError as e:     # configuration invalide (PruneConfig)
        sys.exit(f"Erreur : {e}")
    if cfg is None:     # --prepare d'un dossier déjà préparé
        return
    cfg = cfg.replace(device=cfg.device or "/GPU:0")

    if not shard:  # le processus principal écrit la configuration ; les parties --gpus la relisent
        write_config(cfg, out_dir, saved)
        if args.prepare:
            log.info(f"Préparé : {out_dir}")
            return
        if args.gpus:
            launch_shards(args.gpus, cfg.verbose, out_dir)
            return finish(out_dir)

    setup_device(cfg.device)
    if cfg.layers != "trained":
        set_fast_path(False)  # des couches aux lambda figés peuvent être élaguées (layers/fast.py)
    results = Results(out_dir, shard)
    log.info(f"Pruning : {out_dir}{f'  (part {shard[0] + 1}/{shard[1]})' if shard else ''}\n"
             f"mode={cfg.mode}  param={cfg.param}  layers={cfg.layers}  "
             f"method={cfg.method}{' (contrôle aléatoire)' if cfg.random_baseline else ''}  "
             f"criterion={cfg.criterion}  scope={cfg.scope}  p={cfg.p}"
             + (f"  ({len(results.done)} lignes déjà faites)" if results.done else ""))

    try:
        with tf.device(cfg.device):
            for i, run_dir in enumerate(cfg.run_dirs):
                prune_run(RunJob(cfg, shard, i, run_dir, out_dir, results))
    except (ValueError, FileNotFoundError) as e:
        if not results.done and not args.resume:
            shutil.rmtree(out_dir, ignore_errors=True)  # pas de dossier vide
        sys.exit(f"Erreur : {e}")
    if not shard:
        finish(out_dir)


def finish(out_dir, expected=False):
    rows = read_all_results(out_dir)
    if expected:  # toutes les parts ont-elles fini ?
        with open(os.path.join(out_dir, "config.json")) as f:
            n = PruneConfig.from_dict(json.load(f)["args"]).n_rows()
        if len(rows) < n:
            log.warning(f"Attention : {len(rows)} lignes sur {n} attendues dans {out_dir} ; relancer les "
                        f"parts manquantes (même commande, elles reprennent), puis --finish.")
    if not rows:
        return
    if glob.glob(os.path.join(out_dir, "results_part*.csv")):
        # toutes les parts réunies dans un seul fichier, trié (archive, tableur) ; non relu par les scripts
        order = {"pre": 0, "post": 1}
        rows_sorted = sorted(rows, key=lambda r: (r["run"], order.get(r["mode"], 2), float(r["p"]), int(r["repeat"])))
        write_results(os.path.join(out_dir, "results_all.csv"), rows_sorted)
    summary = summarize(rows, out_dir)
    log.info(f"\n{'mode':>5} {'p':>5} {'n':>3} {'médiane':>8} {'q05':>7} {'q95':>7}")
    for s in summary:
        log.info(f"{s['mode']:>5} {s['p']:>5.2f} {s['n']:>3} {s['median']:>8.4f} {s['q05']:>7.4f} {s['q95']:>7.4f}")
    extra = ", results_all.csv (toutes les parts)" if os.path.exists(os.path.join(out_dir, "results_all.csv")) else ""
    log.info(f"\nRésultats : {out_dir}/results*.csv, summary.csv{extra}")
    log.info(f"Figures   : python scripts/plot.py pruning {out_dir}")


if __name__ == "__main__":
    main()
