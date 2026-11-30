"""
Rangement des recherches et fichier tuned_params.yaml (sans TensorFlow : lu par scripts/train.py).

    <tuning_dir>/<dataset>/<arch>_<config spectrale>[_<tag>]/
        config.json         options de la recherche (recette, espace, sampler...)
        study.journal       étude Optuna partagée par les workers (ou trials.jsonl sans Optuna)
        trials.csv          un essai par ligne : état, valeur, hyperparamètres
        best.json           meilleur essai, importance des hyperparamètres
        tuned_params.yaml   recette à reprendre : scripts/train.py --model_tuner
        complete.json       recherche finie (tous les workers, ou --export_only)
        trials/             historique (CSV) de chaque essai
"""
import math
import os
from datetime import datetime
from typing import Any, Dict, Optional

from ..utils.configio import load_config
from ..utils.names import dataset_tag

TUNING_DIR = "runs_tuning"
# Options de la recette reprises dans tuned_params.yaml en plus des hyperparamètres cherchés : les
# valeurs trouvées ne valent qu'avec le reste de la recette utilisée pendant la recherche. epochs n'en
# fait pas partie (les essais sont plus courts qu'un vrai entraînement), ni step_epochs (qui en dépend).
TRANSFERRED = ("optimizer", "lr", "momentum", "nesterov", "weight_decay", "schedule", "warmup_epochs",
               "label_smoothing", "batch_size", "dropout", "width", "crop_pad")
FILE = "tuned_params.yaml"
COMPLETE = "complete.json"   # recherche finie : plus de recherche pour ce modèle (sauf tune.py --retune)


def spectral_stem(path: Optional[str]) -> str:
    """Nom court de la configuration spectrale : configs/spectral/default.yaml -> default."""
    if not path:
        return "defauts_couches"
    stem = os.path.splitext(os.path.basename(path))[0]
    return "default" if stem == "spectral_config" else stem


def tuning_path(tuning_dir: str, dataset: str, arch: str, spectral_config: Optional[str],
                tag: str = "") -> str:
    """Dossier de la recherche d'un modèle."""
    name = f"{arch}_{spectral_stem(spectral_config)}" + (f"_{tag}" if tag else "")
    return os.path.join(tuning_dir, dataset_tag(dataset), name)


def find_tuned_params(tuning_dir, dataset, arch, spectral_config, tag="") -> Optional[str]:
    path = os.path.join(tuning_path(tuning_dir, dataset, arch, spectral_config, tag), FILE)
    return path if os.path.exists(path) else None


def read_tuned_params(path: str) -> Dict[str, Any]:
    values = load_config(path)
    if not isinstance(values, dict):
        raise SystemExit(f"{path} : un dictionnaire d'options est attendu")
    return values


def _yaml_scalar(v: Any) -> str:
    """Valeur YAML lisible par PyYAML comme par le lecteur intégré (1.0e-05, pas 1e-05)."""
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if not math.isfinite(v):
            raise ValueError(f"valeur non finie : {v}")
        s = repr(v)
        mantissa, _, exp = s.partition("e")
        if "." not in mantissa:
            mantissa += ".0"
        return mantissa + (f"e{exp}" if exp else "")
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_yaml_scalar(x) for x in v) + "]"
    s = str(v)
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def write_tuned_params(path: str, params: Dict[str, Any], header: Dict[str, Any]) -> None:
    """Écrit tuned_params.yaml d'un coup (fichier temporaire puis renommage : plusieurs workers)."""
    lines = ["# Hyperparamètres trouvés par scripts/tune.py ; repris par scripts/train.py --model_tuner",
             f"# écrit le {datetime.now():%Y-%m-%d %H:%M:%S}"]
    lines += [f"# {k} : {v}" for k, v in header.items()]
    lines += [f"{k}: {_yaml_scalar(v)}" for k, v in params.items()]
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    os.replace(tmp, path)
