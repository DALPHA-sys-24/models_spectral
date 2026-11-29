"""Arrêt précoce d'un essai (pruner d'Optuna) ; nommé ainsi pour ne pas le confondre avec le pruning de lambda_in."""
import math

import tensorflow as tf


class TrialEarlyStop(tf.keras.callbacks.Callback):
    """
    Donne à l'essai Optuna la métrique de validation à chaque epoch ; si le pruner juge l'essai
    moins bon que les autres au même stade, arrête l'entraînement (stopped = True, l'objectif lève
    ensuite optuna.TrialPruned). trial = None : ne fait que suivre la métrique.
    """

    def __init__(self, trial, metric: str = "val_accuracy"):
        super().__init__()
        self.trial, self.metric = trial, metric
        self.values, self.stopped = [], False

    def on_epoch_end(self, epoch, logs=None):
        value = (logs or {}).get(self.metric)
        if value is None:
            return
        value = float(value)
        self.values.append(value)
        if not math.isfinite(value):   # divergence : inutile de continuer
            self.stopped = True
            self.model.stop_training = True
            return
        if self.trial is not None:
            self.trial.report(value, epoch)
            if self.trial.should_prune():
                self.stopped = True
                self.model.stop_training = True
