"""
Recherche d'hyperparamètres (scripts/tune.py) et reprise par scripts/train.py --model_tuner, sur des
données synthétiques : espace de recherche, Optuna et recherche aléatoire intégrée, plusieurs workers,
priorité des valeurs, plan avec une étape tune.

    pytest tests/test_tuning.py
"""
import csv
import json

import numpy as np
import pytest

from specprune.cli import plan, train, tune
from specprune.tuning import paths, space, study
from specprune.utils.configio import parse_yaml

from test_pipeline import make_npz

SPACE = {"lr": {"type": "float", "low": 1e-3, "high": 0.1, "log": True},
         "batch_size": {"type": "categorical", "choices": [16, 32]},
         "step_epochs": {"type": "categorical", "choices": [[1], [1, 2]]}}


def tune_argv(data, tuning_dir, *extra):
    return ["--dataset", "npz", "--data_path", data, "--modality", "image", "--arch", "spectral_resnet20",
            "--epochs", "2", "--augment", "none", "--crop_pad", "0", "--device", "/CPU:0", "--verbose", "0",
            "--search_space", json.dumps(SPACE), "--n_trials", "2", "--pruner_warmup_epochs", "1",
            "--tuning_dir", tuning_dir, "--optimizer", "adamw", *extra]


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    return make_npz(tmp_path_factory.mktemp("tune") / "data.npz", (16, 16, 3), n_train=80)


def test_space_validation():
    actions = {a.dest: a for a in train.build_parser()._actions}
    assert set(space.validate_space(SPACE, actions)) == set(SPACE)
    for bad in ({"epochs": {"type": "int", "low": 1, "high": 3}},          # durée d'un essai
                {"nope": {"type": "float", "low": 0, "high": 1}},           # option inconnue
                {"optimizer": {"type": "categorical", "choices": ["sgd", "lion"]}},
                {"lr": {"type": "float", "low": 0.0, "high": 1, "log": True}},
                {"optimizer": {"type": "float", "low": 0, "high": 1}}):
        with pytest.raises(ValueError):
            space.validate_space(bad, actions)
    rng = np.random.default_rng(0)
    for _ in range(20):
        p = space.sample_random(rng, SPACE)
        assert 1e-3 <= p["lr"] <= 0.1 and p["batch_size"] in (16, 32) and p["step_epochs"] in ([1], [1, 2])


def test_tuned_params_yaml(tmp_path):
    path = tmp_path / paths.FILE
    values = {"lr": 1e-05, "big": 1e16, "nesterov": False, "optimizer": "adamw", "steps": [10, 20], "w": 0.5}
    paths.write_tuned_params(str(path), values, {"note": "test"})
    assert parse_yaml(path.read_text()) == values
    yaml = pytest.importorskip("yaml")
    assert yaml.safe_load(path.read_text()) == values


@pytest.mark.parametrize("backend", ["optuna", "random"])
def test_tune_then_train(data, tmp_path, backend, caplog):
    if backend == "optuna":
        pytest.importorskip("optuna")
    tdir = str(tmp_path / "tuning")
    for worker in (0, 1):                       # deux workers sur la même étude
        tune.main(tune_argv(data, tdir, "--backend", backend, "--worker", str(worker), "--n_workers", "2"))
        assert (tmp_path / "tuning" / "npz" / "spectral_resnet20_default" / paths.COMPLETE).exists() == (worker == 1)
    folder = tmp_path / "tuning" / "npz" / "spectral_resnet20_default"
    rows = list(csv.DictReader(open(folder / "trials.csv")))
    assert len(rows) == 4 and {r["worker"] for r in rows} == {"0", "1"}
    best = json.load(open(folder / "best.json"))
    tuned = parse_yaml((folder / paths.FILE).read_text())
    assert set(SPACE) <= set(tuned) and tuned["optimizer"] == "adamw" and "epochs" not in tuned
    assert tuned["step_epochs"] in ([1], [1, 2]) and best["best"]["params"]["batch_size"] == tuned["batch_size"]

    # déjà tuné : plus de recherche, même avec d'autres options ; --retune la complète, avec la même
    # recette seulement
    tune.main(tune_argv(data, tdir, "--backend", backend, "--worker", "5", "--epochs", "3"))
    assert len(list(csv.DictReader(open(folder / "trials.csv")))) == 4
    assert "déjà tuné" in caplog.text
    tune.main(tune_argv(data, tdir, "--backend", backend, "--worker", "0", "--retune"))   # ses 2 essais sont faits
    assert len(list(csv.DictReader(open(folder / "trials.csv")))) == 4
    with pytest.raises(SystemExit):
        tune.main(tune_argv(data, tdir, "--backend", backend, "--epochs", "3", "--retune"))

    # --model_tuner : valeurs tunées, sauf celles données en ligne de commande
    base = ["--dataset", "npz", "--data_path", data, "--modality", "image", "--epochs", "1",
            "--device", "/CPU:0", "--verbose", "0", "--tuning_dir", tdir, "--out_dir", str(tmp_path / "runs")]
    args = train.parse_args(base + ["--model_tuner", "--lr", "0.05"])
    assert args.lr == 0.05 and args.batch_size == tuned["batch_size"] and args.optimizer == "adamw"
    assert args.tuned_info["kept_from_command_line"] == ["lr"]
    train.main(base + ["--model_tuner", "--run_name", "r"])
    config = json.load(open(tmp_path / "runs" / "r" / "config.json"))
    assert config["args"]["lr"] == tuned["lr"] and config["tuned_params"]["file"].endswith(paths.FILE)
    # rejoué : mêmes valeurs, sans nouvelle recherche
    again = train.parse_args(["--from_config", str(tmp_path / "runs" / "r" / "config.json")])
    assert again.lr == tuned["lr"] and not again.model_tuner
    # sans --model_tuner, ou sans fichier : valeurs par défaut
    assert train.parse_args(base).lr == 0.1
    args = train.parse_args(base + ["--model_tuner", "--arch", "spectral_resnet32"])
    assert args.lr == 0.1 and args.tuned_info is None
    assert "valeurs par défaut" in caplog.text


def test_export_only_and_best(tmp_path):
    recs = [{"number": 0, "worker": 0, "state": "COMPLETE", "value": 0.5, "params": {"lr": 0.1}},
            {"number": 1, "worker": 0, "state": "PRUNED", "value": 0.9, "params": {"lr": 0.2}},
            {"number": 2, "worker": 1, "state": "COMPLETE", "value": 0.7, "params": {"lr": 0.3}}]
    assert study.best_record(recs, "maximize")["number"] == 2
    assert study.best_record(recs, "minimize")["number"] == 0
    assert study.best_record([], "maximize") is None


def test_plan_with_tune(tmp_path):
    spec = {"name": "s", "datasets": ["mnist", "cifar10"], "n_runs": 2,
            "train": {"epochs": 30, "lr": 0.1, "batch_size": 128, "arch": "spectral_resnet20"},
            "tune": {"n_workers": 3, "n_trials": 5, "epochs": 4}, "p": [0, 0.5]}
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(spec))
    plan.main([str(path), "--jobs_dir", str(tmp_path / "jobs")])
    here = tmp_path / "jobs" / "s"
    lines = {s: (here / f"{s}.tasks").read_text().splitlines() for s in plan.stages(spec)}
    assert plan.stages(spec)[:3] == ["tune", "tune_export", "train"]
    assert len(lines["tune"]) == 2 * 3 and lines["tune"][2].endswith("--worker 2")
    assert "--epochs 4" in lines["tune"][0] and "--export_only" in lines["tune_export"][0]
    t = lines["train"][0]
    assert "--model_tuner" in t and "--epochs 30" in t and "--lr" not in t and "--batch_size" not in t
    assert "from=${1:-tune}" in (here / "soumission.sh").read_text()
    assert "--tuning_tag" not in t and "--tuning_tag" not in lines["tune"][0]   # dossier partagé avec tune.py
    assert "--gres=gpu" in (here / "slurm_tune.sh").read_text()
