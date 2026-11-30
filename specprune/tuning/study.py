"""
Étude partagée par plusieurs workers (même dossier, en même temps ou l'un après l'autre) et export.

Optuna (pip install optuna) : sampler tpe, random ou cmaes ; pruner median, hyperband ou none ; étude
dans un fichier journal (study.journal), sur lequel plusieurs processus ou tâches Slurm écrivent
ensemble. Sans Optuna (modules de Lyra) : recherche aléatoire intégrée, essais dans trials.jsonl,
sans arrêt précoce. Chaque worker a sa graine (study_seed + worker) et reprend ses essais manquants
s'il est relancé.
"""
import csv
import json
import math
import os
import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from ..utils.log import get_logger
from .paths import FILE, TRANSFERRED, write_tuned_params
from .space import decode_params, sample_random, suggest

log = get_logger(__name__)

JOURNAL = "study.journal"
RANDOM_LOG = "trials.jsonl"
SAMPLERS = ("tpe", "random", "cmaes")
PRUNERS = ("median", "hyperband", "none")


def have_optuna() -> bool:
    try:
        import optuna  # noqa: F401
    except ImportError:
        return False
    return True


class TrialStopped(Exception):
    """Essai arrêté tôt par le pruner."""


# --- Optuna ----------------------------------------------------------------------------------

def make_sampler(name: str, seed: int):
    import optuna
    if name == "tpe":
        return optuna.samplers.TPESampler(seed=seed)
    if name == "random":
        return optuna.samplers.RandomSampler(seed=seed)
    if name == "cmaes":
        return optuna.samplers.CmaEsSampler(seed=seed)
    raise ValueError(f"sampler {name} inconnu ({SAMPLERS})")


def make_pruner(name: str, warmup_epochs: int, max_epochs: int):
    import optuna
    if name == "median":
        return optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=warmup_epochs)
    if name == "hyperband":
        return optuna.pruners.HyperbandPruner(min_resource=max(1, warmup_epochs), max_resource=max_epochs)
    if name == "none":
        return optuna.pruners.NopPruner()
    raise ValueError(f"pruner {name} inconnu ({PRUNERS})")


def journal_storage(path: str):
    import optuna
    try:                                  # Optuna >= 4
        from optuna.storages.journal import JournalFileBackend
        return optuna.storages.JournalStorage(JournalFileBackend(path))
    except ImportError:                   # Optuna 3
        return optuna.storages.JournalStorage(optuna.storages.JournalFileStorage(path))


class OptunaSearch:
    def __init__(self, run_dir, space, direction, sampler="tpe", pruner="median", seed=0,
                 warmup_epochs=5, max_epochs=10, name="tuning"):
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        self.optuna, self.space = optuna, space
        self.study = optuna.create_study(
            study_name=name, storage=journal_storage(os.path.join(run_dir, JOURNAL)),
            direction=direction, sampler=make_sampler(sampler, seed),
            pruner=make_pruner(pruner, warmup_epochs, max_epochs), load_if_exists=True)

    def optimize(self, objective: Callable, n_trials: int, worker: int) -> None:
        from optuna.trial import TrialState
        mine = [t for t in self.study.get_trials(deepcopy=False) if t.user_attrs.get("worker") == worker]
        for t in mine:   # essais laissés en cours par un worker interrompu : comptés comme échoués
            if t.state == TrialState.RUNNING:
                try:
                    self.study._storage.set_trial_state_values(t._trial_id, state=TrialState.FAIL)
                except Exception:   # API interne : sans conséquence si elle change
                    pass
        done = sum(t.state in (TrialState.COMPLETE, TrialState.PRUNED) for t in mine)
        todo = max(0, n_trials - done)
        if done:
            log.info(f"worker {worker} : {done} essai(s) déjà faits, {todo} à faire")

        def run(trial):
            trial.set_user_attr("worker", worker)
            params = suggest(trial, self.space)
            try:
                value, info = objective(params, trial.number, trial)
            except TrialStopped as e:
                for k, v in e.args[0].items():
                    trial.set_user_attr(k, v)
                raise self.optuna.TrialPruned()
            for k, v in info.items():
                trial.set_user_attr(k, v)
            return value

        if todo:
            self.study.optimize(run, n_trials=todo, catch=(ValueError, ArithmeticError))

    def records(self) -> List[Dict[str, Any]]:
        out = []
        for t in self.study.get_trials(deepcopy=False):
            out.append({"number": t.number, "worker": t.user_attrs.get("worker", ""), "state": t.state.name,
                        "value": t.value, "params": decode_params(dict(t.params), self.space),
                        **{k: v for k, v in t.user_attrs.items() if k != "worker"}})
        return out

    def importances(self) -> Dict[str, float]:
        try:
            imp = self.optuna.importance.get_param_importances(self.study)
        except Exception:   # trop peu d'essais terminés, ou un seul hyperparamètre
            return {}
        return {k: round(float(v), 4) for k, v in imp.items()}


# --- Recherche aléatoire intégrée (sans Optuna) ----------------------------------------------

class RandomSearch:
    def __init__(self, run_dir, space, direction, seed=0, **_):
        self.path, self.space, self.seed = os.path.join(run_dir, RANDOM_LOG), space, seed

    def optimize(self, objective: Callable, n_trials: int, worker: int) -> None:
        rng = np.random.default_rng(self.seed)
        draws = [sample_random(rng, self.space) for _ in range(n_trials)]   # mêmes tirages si relancé
        done = {r["number"] for r in self.records() if r["worker"] == worker}
        for k, params in enumerate(draws):
            number = f"w{worker}_{k}"
            if number in done:
                continue
            try:
                value, info = objective(params, number, None)
                state = "COMPLETE" if value is not None and math.isfinite(value) else "FAIL"
            except (ValueError, ArithmeticError) as e:
                log.warning(f"essai {number} échoué : {e}")
                value, info, state = None, {}, "FAIL"
            rec = {"number": number, "worker": worker, "state": state, "value": value,
                   "params": params, **info}
            with open(self.path, "a", encoding="utf-8") as f:   # une ligne d'un coup : plusieurs workers
                f.write(json.dumps(rec) + "\n")

    def records(self) -> List[Dict[str, Any]]:
        if not os.path.exists(self.path):
            return []
        out = []
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        out.append(json.loads(line))
                    except json.JSONDecodeError:   # ligne coupée par un arrêt brutal
                        pass
        return out

    def importances(self) -> Dict[str, float]:
        return {}


def open_search(backend: str, run_dir: str, space, direction: str, **kw):
    """backend : auto (Optuna s'il est installé), optuna ou random."""
    if backend == "auto":
        backend = "optuna" if have_optuna() else "random"
        if backend == "random":
            log.warning("Optuna n'est pas installé (Lyra : ml Optuna/3.5.0-foss-2023a ; ailleurs : pip install optuna) : recherche aléatoire intégrée, "
                        "sans arrêt précoce des essais")
    if backend == "optuna":
        if not have_optuna():
            raise SystemExit("--backend optuna : Optuna n'est pas installé (pip install optuna)")
        if os.path.exists(os.path.join(run_dir, RANDOM_LOG)):
            raise SystemExit(f"{run_dir} contient une recherche aléatoire (sans Optuna) : continuer avec "
                             "--backend random, ou changer de --tuning_tag")
        return OptunaSearch(run_dir, space, direction, **kw)
    if os.path.exists(os.path.join(run_dir, JOURNAL)):
        raise SystemExit(f"{run_dir} contient une étude Optuna : installer Optuna, ou changer de --tuning_tag")
    return RandomSearch(run_dir, space, direction, **kw)


# --- Export ----------------------------------------------------------------------------------

def best_record(records, direction: str) -> Optional[Dict[str, Any]]:
    ok = [r for r in records if r["state"] == "COMPLETE" and r.get("value") is not None
          and math.isfinite(r["value"])]
    if not ok:
        return None
    return (max if direction == "maximize" else min)(ok, key=lambda r: r["value"])


def export_results(run_dir: str, search, space: Dict, recipe: Dict[str, Any], metric: str,
                   direction: str, header: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """trials.csv, best.json et tuned_params.yaml (recette + meilleures valeurs) ; renvoie le meilleur essai."""
    records = search.records()
    keys = list(space)
    cols = ["number", "worker", "state", "value", "best_epoch", "epochs_run", "duration_s"] + keys
    rows = [{**{c: r.get(c, "") for c in cols[:7]}, **{k: json.dumps(v) if isinstance(v, list) else v
                                                         for k, v in r["params"].items()}} for r in records]
    tmp = os.path.join(run_dir, f".trials.csv.{os.getpid()}")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, os.path.join(run_dir, "trials.csv"))

    states: Dict[str, int] = {}
    for r in records:
        states[r["state"]] = states.get(r["state"], 0) + 1
    best = best_record(records, direction)
    summary = {"metric": metric, "direction": direction, "n_trials": len(records), "states": states,
               "best": None, "importances": search.importances(),
               "written_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    if best:
        params = {k: best["params"][k] for k in keys if k in best["params"]}
        # 4 chiffres significatifs dans le fichier (best.json garde les valeurs exactes)
        tuned = {**{k: recipe[k] for k in TRANSFERRED if k in recipe and k not in params},
                 **{k: float(f"{v:.4g}") if isinstance(v, float) else v for k, v in params.items()}}
        summary["best"] = {"number": best["number"], "worker": best["worker"], "value": best["value"],
                           "best_epoch": best.get("best_epoch"), "params": params}
        summary["tuned_params"] = tuned
        write_tuned_params(os.path.join(run_dir, FILE), tuned, {
            **(header or {}), "meilleur essai": best["number"], f"{metric} (validation)": round(best["value"], 4),
            "essais": f"{len(records)} ({', '.join(f'{k} {v}' for k, v in sorted(states.items()))})",
            "cherchés": ", ".join(keys)})
    tmp = os.path.join(run_dir, f".best.json.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    os.replace(tmp, os.path.join(run_dir, "best.json"))
    return best
