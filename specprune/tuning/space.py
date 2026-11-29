"""
Espace de recherche : un dictionnaire option -> description, en YAML (configs/tune/default.yaml) :

    search_space:
      lr:           {type: float, low: 1.0e-3, high: 0.3, log: true}
      weight_decay: {type: float, low: 1.0e-5, high: 1.0e-3, log: true}
      batch_size:   {type: categorical, choices: [64, 128, 256]}
      dropout:      {type: float, low: 0.0, high: 0.3, step: 0.05}
      warmup_epochs: {type: int, low: 0, high: 5}

Les clés sont des options de scripts/train.py (vérifiées, avec leurs choix possibles). Types :
float (low, high, log ou step), int (low, high, log ou step), categorical (choices ; un choix peut
être une liste, encodée en JSON pour Optuna). Les options qui changent les données chargées, le
dataset, le modèle cherché ou la durée d'un essai sont interdites (FORBIDDEN).
"""
import json
import math
from typing import Any, Dict

# dataset et modèle (qui définissent la recherche), données chargées une fois par worker, durée
# des essais, sorties et exécution
FORBIDDEN = {"dataset", "data_path", "modality", "arch", "augment", "stream", "image_size", "val_split",
             "train_subset", "test_subset", "epochs", "seed", "device", "mixed_precision",
             "deterministic", "verbose", "spectral_every", "config"}
TYPES = ("float", "int", "categorical")


def validate_space(space: Dict[str, Dict], actions: Dict[str, Any]) -> Dict[str, Dict]:
    """Vérifie l'espace (actions : dest -> action argparse de scripts/train.py) ; renvoie une copie."""
    if not isinstance(space, dict) or not space:
        raise ValueError("espace de recherche vide : search_space attendu (voir configs/tune/default.yaml)")
    out = {}
    for key, spec in space.items():
        where = f"search_space.{key}"
        if key in FORBIDDEN:
            raise ValueError(f"{where} : option non cherchable ({', '.join(sorted(FORBIDDEN))})")
        if key not in actions:
            raise ValueError(f"{where} : option inconnue de scripts/train.py")
        if not isinstance(spec, dict) or spec.get("type") not in TYPES:
            raise ValueError(f"{where} : type attendu parmi {TYPES}")
        spec = dict(spec)
        action = actions[key]
        if spec["type"] == "categorical":
            choices = spec.get("choices")
            if not isinstance(choices, list) or not choices:
                raise ValueError(f"{where} : liste choices attendue")
            if action.choices is not None:
                bad = [c for c in choices if c not in action.choices]
                if bad:
                    raise ValueError(f"{where} : {bad} hors de {list(action.choices)}")
        else:
            if "low" not in spec or "high" not in spec:
                raise ValueError(f"{where} : low et high attendus")
            cast = float if spec["type"] == "float" else int
            spec["low"], spec["high"] = cast(spec["low"]), cast(spec["high"])
            if spec["low"] > spec["high"]:
                raise ValueError(f"{where} : low > high")
            if spec.get("log") and spec["low"] <= 0:
                raise ValueError(f"{where} : log demande low > 0")
            if spec.get("log") and spec.get("step"):
                raise ValueError(f"{where} : log et step sont incompatibles")
            if action.choices is not None:
                raise ValueError(f"{where} : option à choix, utiliser type: categorical")
        out[key] = spec
    return out


def _encode(choice):
    return json.dumps(choice) if isinstance(choice, (list, dict)) else choice


def decode_params(params: Dict[str, Any], space: Dict[str, Dict]) -> Dict[str, Any]:
    """Valeurs d'un essai Optuna -> valeurs des options (choix en JSON décodés)."""
    out = {}
    for key, value in params.items():
        spec = space.get(key, {})
        if spec.get("type") == "categorical" and isinstance(value, str) and \
                any(isinstance(c, (list, dict)) for c in spec["choices"]):
            value = json.loads(value)
        out[key] = value
    return out


def suggest(trial, space: Dict[str, Dict]) -> Dict[str, Any]:
    """Valeurs proposées par un essai Optuna."""
    params = {}
    for key, spec in space.items():
        if spec["type"] == "categorical":
            params[key] = trial.suggest_categorical(key, [_encode(c) for c in spec["choices"]])
        elif spec["type"] == "float":
            params[key] = trial.suggest_float(key, spec["low"], spec["high"], log=bool(spec.get("log")),
                                              step=spec.get("step"))
        else:
            params[key] = trial.suggest_int(key, spec["low"], spec["high"], log=bool(spec.get("log")),
                                            step=spec.get("step") or 1)
    return decode_params(params, space)


def sample_random(rng, space: Dict[str, Dict]) -> Dict[str, Any]:
    """Tirage uniforme (log-uniforme avec log: true) ; rng : numpy.random.Generator."""
    params = {}
    for key, spec in space.items():
        if spec["type"] == "categorical":
            params[key] = spec["choices"][int(rng.integers(len(spec["choices"])))]
            continue
        low, high, step = spec["low"], spec["high"], spec.get("step")
        if spec.get("log"):
            v = math.exp(rng.uniform(math.log(low), math.log(high)))
        elif step:
            v = low + step * int(rng.integers(int(round((high - low) / step)) + 1))
        else:
            v = rng.uniform(low, high)
        params[key] = int(round(v)) if spec["type"] == "int" else float(min(max(v, low), high))
    return params
