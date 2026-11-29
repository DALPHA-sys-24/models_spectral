"""
Un essai = un modèle entraîné avec la recette de base modifiée par les valeurs de l'essai, pendant
args.epochs epochs, évalué sur la validation (prise sur le train : jamais le test). Les données sont
chargées une fois par worker ; seuls les tf.data (batch, crop) sont refaits à chaque essai.
"""
import argparse
import math
import os
import time

import tensorflow as tf

from ..data import load_dataset, make_tf_datasets
from ..models import configure_spectral
from ..training import build_agent, compile_agent, onehot_datasets
from ..utils.log import get_logger
from .early_stop import TrialEarlyStop
from .study import TrialStopped

log = get_logger(__name__)


class Objective:
    """objective(params, number, trial) -> (valeur, infos) ; lève TrialStopped si le pruner arrête l'essai."""

    def __init__(self, args: argparse.Namespace, run_dir: str, metric: str = "val_accuracy",
                 resolve_spectral=lambda p: p):
        if not args.val_split > 0:
            raise SystemExit("--val_split doit être > 0 : les essais sont évalués sur une validation prise "
                             "sur le train, jamais sur le test")
        self.args, self.metric, self.resolve_spectral = args, metric, resolve_spectral
        self.trials_dir = os.path.join(run_dir, "trials")
        os.makedirs(self.trials_dir, exist_ok=True)
        self.data = load_dataset(args.dataset, args.data_path or None, args.augment, args.train_subset,
                                 args.test_subset, args.val_split, args.image_size, args.seed,
                                 args.modality, args.stream)
        info = self.data[3]
        log.info(f"Données : {info.name} ({info.modality}) {info.input_shape}, {info.num_classes} classes, "
                 f"train={info.n_train} val={info.n_val} (test non utilisé)")

    def __call__(self, params, number, trial=None):
        a = argparse.Namespace(**{**vars(self.args), **params})
        train, val, test, info = self.data
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(a.seed)
        train_ds, val_ds, _ = make_tf_datasets(train, val, test, info, a.batch_size, a.crop_pad, a.seed)
        steps = max(1, len(train[0]) // a.batch_size)
        configure_spectral(self.resolve_spectral(a.spectral_config) or None)
        log.info(f"essai {number} : " + ", ".join(f"{k}={_fmt(v)}" for k, v in params.items()))
        t0 = time.time()
        with tf.device(a.device):
            agent = build_agent(a, info)
            compile_agent(agent, a, steps)
            if a.label_smoothing:
                train_ds, val_ds = onehot_datasets([train_ds, val_ds], info.num_classes)
            stop = TrialEarlyStop(trial, self.metric)
            agent.fit(train_ds, validation_data=val_ds, epochs=a.epochs, verbose=a.verbose,
                      callbacks=[stop, tf.keras.callbacks.CSVLogger(
                          os.path.join(self.trials_dir, f"trial_{number}.csv"))])
        values = [v for v in stop.values if math.isfinite(v)]
        maximize = self.metric.endswith("accuracy")
        best = (max if maximize else min)(values) if values else float("nan")
        info = {"epochs_run": len(stop.values), "duration_s": round(time.time() - t0, 1),
                "best_epoch": (stop.values.index(best) + 1) if values else None}
        log.info(f"essai {number} : {self.metric} = {best:.4f}"
                 + (" (arrêté tôt)" if stop.stopped and values else ""))
        if stop.stopped and trial is not None and values and len(stop.values) < a.epochs:
            raise TrialStopped({**info, "value_at_stop": best})
        return best, info


def _fmt(v):
    return f"{v:.4g}" if isinstance(v, float) else v
