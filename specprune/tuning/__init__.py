"""
Recherche d'hyperparamètres d'un modèle (dataset, architecture, configuration spectrale), sur le
modèle de collaborative_learning/tuning du projet MultiAgentsAI :

    tuning.space       espace de recherche (types float, int, categorical), tirage des valeurs
    tuning.study       étude Optuna partagée par plusieurs workers (fichier journal), ou recherche
                       aléatoire intégrée si Optuna n'est pas installé ; export des résultats
    tuning.early_stop  arrêt précoce des essais peu prometteurs (pruner d'Optuna)
    tuning.objective   un essai = un modèle entraîné quelques epochs, évalué sur la validation
    tuning.paths       où sont rangés les résultats ; lecture / écriture de tuned_params.yaml

Commande : scripts/tune.py (specprune/cli/tune.py) ; scripts/train.py --model_tuner reprend les
valeurs trouvées. Les essais ne voient jamais le test : validation prise sur le train (--val_split).
"""
from .paths import (TRANSFERRED, TUNING_DIR, find_tuned_params, read_tuned_params, spectral_stem,
                    tuning_path, write_tuned_params)
from .space import FORBIDDEN, decode_params, sample_random, suggest, validate_space

__all__ = ["TRANSFERRED", "TUNING_DIR", "FORBIDDEN", "find_tuned_params", "read_tuned_params",
           "spectral_stem", "tuning_path", "write_tuned_params", "decode_params", "sample_random",
           "suggest", "validate_space"]
