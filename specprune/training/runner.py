"""
Un run d'entraînement : données, modèle, entraînement, sauvegardes (format décrit dans
specprune/cli/train.py) ; groupes de graines (--n_runs) et reprise d'un run interrompu (--resume).
Utilisé par scripts/train.py ; sans parser : args est un argparse.Namespace des options de train.

    from specprune.training import run, setup_device
    run(args, setup_device(args.device))
"""
import argparse
import csv
import json
import os
import shutil
import sys
import time
from datetime import datetime

import numpy as np
import tensorflow as tf

from .. import FORMAT_VERSION
from ..checks import check_format, spectral_warnings
from ..data import load_dataset, make_tf_datasets
from ..models import AgentNetwork, configure_spectral, get_spectral_config, spectral_plan
from ..runs import (WEIGHTS_FILE, LambdaInSnapshot, append_summary, environment_info,
                    lambda_in_file, lambda_in_layers, save_lambda_in, spectral_layers)
from ..utils.configio import dump_json, load_config
from ..utils.log import get_logger
from ..utils.names import dataset_tag
from ..utils.shard import parse_shard
from .device import setup_device
from .optimizers import compile_agent, onehot_datasets

log = get_logger(__name__)

BACKUP_DIR = "backup"
GROUP_FILE = "group.json"


def build_agent(args, info):
    """Modèle de la recette (args) pour le dataset décrit par info, construit et compilé."""
    agent = AgentNetwork(arch=args.arch, num_classes=info.num_classes, dropout_rate=args.dropout,
                         width=args.width, name="agent")
    agent(tf.zeros([1] + info.input_shape))  # construit le backbone et la tête
    return agent


def train_runs(args, gpus):
    """Un run (--n_runs 1), ou un groupe de graines seed, seed+1... dans <out_dir>/<groupe>/seed<k>/."""
    if args.n_runs == 1:
        run(args, gpus)
        return
    # Plusieurs runs : même recette, graines seed, seed+1, ... dans un dossier commun
    group = args.run_name or f"{dataset_tag(args.dataset)}_{args.arch}_{datetime.now():%Y%m%d_%H%M%S}_x{args.n_runs}"
    group_dir = os.path.join(args.out_dir, group)
    seeds = [args.seed + k for k in range(args.n_runs)]
    os.makedirs(group_dir, exist_ok=True)
    # pour --resume du groupe ; écrit par chaque part (--shard) avec le même contenu, d'un coup
    tmp = os.path.join(group_dir, f".{GROUP_FILE}.{os.getpid()}")
    with open(tmp, "w") as f:
        json.dump({"format_version": FORMAT_VERSION, "seeds": seeds,
                   "args": {**{k: v for k, v in vars(args).items() if k != "shard"}, "n_runs": 1}},
                  f, indent=2, ensure_ascii=False)
    os.replace(tmp, os.path.join(group_dir, GROUP_FILE))
    mine = seeds
    if args.shard:
        k, n = parse_shard(args.shard)
        mine = seeds[k::n]
    log.info(f"{args.n_runs} runs dans {group_dir} (graines {seeds})"
             + (f" ; cette part ({args.shard}) : {mine}" if args.shard else ""))
    run_group(args, group_dir, seeds, gpus, done=[f"seed{s}" for s in seeds if s not in mine])


def run_group(args, group_dir, seeds, gpus, done=()):
    for k, seed in enumerate(seeds):
        name = f"seed{seed}"
        if name in done:
            continue
        log.info(f"\n=== run {k + 1}/{len(seeds)} : graine {seed}")
        run_dir = os.path.join(group_dir, name)
        # relance d'une tâche (cluster) : run terminé sauté, run commencé repris, dossier vide refait
        if finished(run_dir):
            log.info(f"{run_dir} est déjà terminé.")
            continue
        if os.path.isdir(os.path.join(run_dir, BACKUP_DIR)):
            resume_run(run_dir, args, gpus)
            tf.keras.backend.clear_session()
            continue
        if os.path.isdir(run_dir):
            shutil.rmtree(run_dir)  # interrompu avant la fin de la première epoch
        one = argparse.Namespace(**{**vars(args), "seed": seed, "n_runs": 1, "resume": "", "shard": "",
                                    "out_dir": group_dir, "run_name": name})
        run(one, gpus)
        tf.keras.backend.clear_session()
    log.info(f"\nPruning des {len(seeds)} runs : python scripts/prune.py {group_dir}/seed*")


def finished(run_dir: str) -> bool:
    path = os.path.join(run_dir, "config.json")
    if not os.path.exists(path):
        return False
    with open(path) as f:
        return "finished_at" in json.load(f)


def resume(cli):
    """Reprend un run interrompu (ou les runs non terminés d'un groupe --n_runs)."""
    target = cli.resume.rstrip("/\\")
    group_file = os.path.join(target, GROUP_FILE)
    if os.path.exists(group_file):
        with open(group_file) as f:
            group = json.load(f)
        args = argparse.Namespace(**group["args"])
        args.device, args.verbose = cli.device, cli.verbose
        done = [f"seed{s}" for s in group["seeds"] if finished(os.path.join(target, f"seed{s}"))]
        log.info(f"Groupe {target} : {len(done)}/{len(group['seeds'])} runs terminés")
        gpus = setup_device(args.device, args.mixed_precision)
        for s in group["seeds"]:  # runs commencés mais pas terminés : reprise de leur backup
            if f"seed{s}" not in done and os.path.exists(os.path.join(target, f"seed{s}", "config.json")):
                resume_run(os.path.join(target, f"seed{s}"), cli, gpus)
                done.append(f"seed{s}")
                tf.keras.backend.clear_session()
        run_group(args, target, group["seeds"], gpus, done)
        return
    gpus = setup_device(cli.device, cli.mixed_precision)
    resume_run(target, cli, gpus)


def resume_run(run_dir, cli, gpus):
    path = os.path.join(run_dir, "config.json")
    if not os.path.exists(path):
        sys.exit(f"{run_dir} : pas de config.json, ce n'est pas un dossier de run.")
    with open(path) as f:
        config = json.load(f)
    check_format(config, run_dir)
    if "finished_at" in config:
        log.info(f"{run_dir} est déjà terminé.")
        return
    if not os.path.isdir(os.path.join(run_dir, BACKUP_DIR)):
        sys.exit(f"{run_dir} n'a pas de point de reprise (backup/) : run lancé avec une version "
                 "antérieure, ou interrompu avant la fin de la première epoch. Le relancer.")
    args = argparse.Namespace(**config["args"])
    args.device, args.verbose, args.resume = cli.device, cli.verbose, run_dir
    copy_path = os.path.join(run_dir, "spectral_config.json")
    args.spectral_config = copy_path if os.path.exists(copy_path) else args.spectral_config
    log.info(f"Reprise de {run_dir}")
    run(args, gpus, existing=config)


def read_history(path):
    """history.csv sans doublons d'epoch (une reprise peut réécrire la dernière epoch)."""
    rows = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            rows[int(r["epoch"])] = r
    return [rows[e] for e in sorted(rows)]


def run(args, gpus, existing=None):
    """Entraîne et enregistre un run (existing : config.json d'un run interrompu à reprendre)."""
    tf.keras.utils.set_random_seed(args.seed)
    if args.deterministic:
        tf.config.experimental.enable_op_determinism()

    # Données (avant de créer le dossier : pas de run vide si le chargement échoue)
    train, val, test, info = load_dataset(
        args.dataset, args.data_path or None, args.augment, args.train_subset,
        args.test_subset, args.val_split, args.image_size, args.seed, args.modality, args.stream)
    train_ds, val_ds, test_ds = make_tf_datasets(train, val, test, info, args.batch_size,
                                                 args.crop_pad, args.seed)
    steps_per_epoch = len(train[0]) // args.batch_size

    if existing:
        run_name, run_dir = existing["run_name"], args.resume
    else:
        run_name = args.run_name or f"{dataset_tag(info.name)}_{args.arch}_{datetime.now():%Y%m%d_%H%M%S}"
        run_dir = os.path.join(args.out_dir, run_name)
        os.makedirs(run_dir, exist_ok=False)
    log.info(f"Run : {run_dir}  |  appareil : {args.device}  |  GPU visibles : {[d.name for d in gpus]}")
    log.info(f"Données : {info.name} ({info.modality}) {info.input_shape}, {info.num_classes} classes, "
             f"train={info.n_train} val={info.n_val} test={info.n_test}, augmentation={info.augment}")

    configure_spectral(args.spectral_config or None)
    if args.spectral_config and not existing:
        # copie en JSON (relue par load_run), que la configuration soit en YAML ou en JSON
        dump_json(load_config(args.spectral_config), os.path.join(run_dir, "spectral_config.json"))

    with tf.device(args.device):
        agent = build_agent(args, info)
        compile_agent(agent, args, steps_per_epoch)
        if args.label_smoothing:
            train_ds, val_ds, test_ds = onehot_datasets([train_ds, val_ds, test_ds], info.num_classes)
        for warning in spectral_warnings(agent):
            log.warning(f"Attention : {warning}")

        n_spec = len(spectral_layers(agent))
        saved_layers = lambda_in_layers(agent)
        if existing:
            config = existing
            config.setdefault("resumed_at", []).append(datetime.now().isoformat(timespec="seconds"))
        else:
            config = {
                "format_version": FORMAT_VERSION,
                "run_name": run_name,
                "run_dir": os.path.abspath(run_dir),
                "command": " ".join([os.path.basename(sys.executable)] + sys.argv),
                "replayed_from": os.path.abspath(args.from_config) if args.from_config else None,
                "args": {k: v for k, v in vars(args).items() if k not in ("resume", "tuned_info")},
                "tuned_params": getattr(args, "tuned_info", None),
                "dataset": info.to_dict(),
                "validation_on": "val" if val_ds is not None else "test",
                "model": {
                    "arch": args.arch,
                    "params_total": int(agent.count_params()),
                    "params_trainable": int(sum(np.prod(v.shape) for v in agent.trainable_variables)),
                    "spectral_layers": [l.name for l in spectral_layers(agent)],
                },
                # Fichiers lambda_in enregistrés : couche, indice de convolution (voir spectral_plan),
                # forme (F, C/groups, Lh*Lw) en 2D ou (F, C/groups, L) en 1D, grille avec padding
                # ([Lh, Lw] ou [L]), padding ([Ph, Pw] ou [P]) et taille d'entrée ([H, W] ou [T])
                "lambda_in_files": [lambda_in_file(l, spectral_layers(agent).index(l))
                                    for l in saved_layers],
                "spectral_config_file": args.spectral_config,
                "spectral_config": get_spectral_config(),
                "spectral_plan": spectral_plan(),
                "environment": environment_info(gpus),
                "started_at": datetime.now().isoformat(timespec="seconds"),
            }

        def write_config():
            with open(os.path.join(run_dir, "config.json"), "w") as f:
                json.dump(config, f, indent=2, ensure_ascii=False)

        write_config()
        if not existing:
            with open(os.path.join(run_dir, "command.sh"), "w") as f:
                f.write(config["command"] + "\n")
                f.write(f"# rejouer : python scripts/train.py --from_config {run_dir}/config.json\n")
                f.write(f"# reprendre après une interruption : python scripts/train.py --resume {run_dir}\n")
        log.info(f"{args.arch} : {config['model']['params_total'] / 1e6:.2f} M paramètres "
                 f"({config['model']['params_trainable'] / 1e6:.3f} M entraînables), "
                 f"{n_spec} couche(s) spectrale(s)")

        spectral_dir = os.path.join(run_dir, "spectral")
        if saved_layers and not existing:
            save_lambda_in(agent, os.path.join(spectral_dir, "epoch_000"))
        history_path = os.path.join(run_dir, "history.csv")
        callbacks = [
            # point de reprise à chaque epoch (modèle, optimiseur, epoch), effacé en fin de run
            tf.keras.callbacks.BackupAndRestore(os.path.join(run_dir, BACKUP_DIR)),
            tf.keras.callbacks.CSVLogger(history_path, append=bool(existing)),
        ]
        if saved_layers and args.spectral_every:
            callbacks.append(LambdaInSnapshot(agent, spectral_dir, args.spectral_every))

        t0 = time.time()
        agent.fit(train_ds, validation_data=val_ds if val_ds is not None else test_ds,
                  epochs=args.epochs, callbacks=callbacks, verbose=args.verbose)
        train_time = time.time() - t0 + (existing or {}).get("train_time_s", 0.0)
        test_loss, test_acc = agent.evaluate(test_ds, verbose=0)
    # Keras 3 efface le point de reprise en fin d'entraînement ; Keras 2 (TensorFlow 2.15, voir compat.py) vide le
    # dossier sans le supprimer : on le retire, pour qu'un run terminé n'ait plus de backup/
    shutil.rmtree(os.path.join(run_dir, BACKUP_DIR), ignore_errors=True)

    # --- Sauvegardes de fin de run (historique relu : il couvre aussi les epochs d'avant une reprise) ---
    history = read_history(history_path)
    val_acc = [float(r["val_accuracy"]) for r in history if r.get("val_accuracy") not in (None, "", "NA")]
    val_acc = val_acc or [float(test_acc)]
    metrics = {
        "dataset": info.name,
        "test_accuracy": float(test_acc),
        "test_loss": float(test_loss),
        f"best_{config['validation_on']}_accuracy": float(max(val_acc)),
        "best_epoch": int(np.argmax(val_acc) + 1),
        "final_train_accuracy": float(history[-1]["accuracy"]),
        "train_time_s": round(train_time, 1),
        "epochs": args.epochs,
    }
    if saved_layers:
        save_lambda_in(agent, spectral_dir)
    if args.save_weights:
        agent.save_weights(os.path.join(run_dir, WEIGHTS_FILE))
    with open(os.path.join(run_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    config["finished_at"] = datetime.now().isoformat(timespec="seconds")
    config["test_accuracy"] = metrics["test_accuracy"]
    config["train_time_s"] = metrics["train_time_s"]
    write_config()

    # Tableau récapitulatif de tous les runs du dossier
    append_summary(os.path.join(os.path.dirname(os.path.abspath(run_dir)), "runs_summary.csv"), {
        "run": run_name, "dataset": info.name, "arch": args.arch,
        "spectral_config": os.path.basename(config.get("spectral_config_file") or "") or "defauts_couches",
        "params_trainable": config["model"]["params_trainable"],
        "epochs": args.epochs, "lr": args.lr, "batch": args.batch_size,
        "weight_decay": args.weight_decay, "seed": args.seed,
        "test_accuracy": f"{test_acc:.4f}",
        "best_val_accuracy": f"{max(val_acc):.4f}", "validation_on": config["validation_on"],
        "train_time_s": metrics["train_time_s"],
    })

    log.info(f"Précision test : {test_acc:.4f} (meilleure en validation [{config['validation_on']}] : "
             f"{max(val_acc):.4f} à l'epoch {metrics['best_epoch']})  ->  {run_dir}")

