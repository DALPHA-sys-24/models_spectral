"""
Entraînement, commun à scripts/train.py, scripts/prune.py et scripts/tune.py :

    training.device      setup_device : GPU demandé, croissance mémoire, précision mixte
    training.optimizers  make_optimizer (schedules, warmup), compile_agent, recipe_from_run
    training.runner      run : un run complet (données, modèle, fit, sauvegardes) ; groupes de
                         graines (run_group) et reprise (resume, resume_run)
"""
from .device import setup_device
from .optimizers import (SPECTRAL_WEIGHTS, WarmupSchedule, compile_agent, make_optimizer, onehot_datasets,
                         recipe_from_run)
from .runner import (BACKUP_DIR, GROUP_FILE, build_agent, finished, read_history, resume, resume_run, run,
                     run_group, train_runs)

__all__ = ["setup_device", "SPECTRAL_WEIGHTS", "WarmupSchedule", "compile_agent", "make_optimizer",
           "onehot_datasets", "recipe_from_run", "BACKUP_DIR", "GROUP_FILE", "build_agent", "finished",
           "read_history", "resume", "resume_run", "run", "run_group", "train_runs"]
