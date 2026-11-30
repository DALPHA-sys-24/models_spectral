"""
Chaîne complète sur des données synthétiques (sur CPU, quelques secondes par étape) :
entraînement (plusieurs graines) -> reprise d'un run interrompu -> pruning pré et post
(y compris réparti en parties, comme avec --gpus) -> figures -> mesure mémoire.

    pytest tests/test_pipeline.py
"""
import csv
import json
import os

import numpy as np
import pytest
import tensorflow as tf

from specprune import training
from specprune.cli import bench, plan, plot, prune, train

ARCH = "spectral_resnet20"
# lambda_in entraîné dans les deux premières couches seulement, lambda_out figé
SPECTRAL = {"default": {"trainable_lambda_in": False, "trainable_lambda_out": False,
                        "trainable_alpha": False},
            "layers": {"0-1": {"trainable_lambda_in": True}}}


def make_npz(path, shape, n_train=64, n_test=32, classes=3, seed=0):
    """Classes séparables : chaque classe a sa propre moyenne."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 1, (classes,) + shape).astype("float32")

    def draw(n):
        y = rng.integers(0, classes, n)
        return (centers[y] + 0.3 * rng.normal(0, 1, (n,) + shape)).astype("float32"), y

    (x_tr, y_tr), (x_te, y_te) = draw(n_train), draw(n_test)
    np.savez(path, x_train=x_tr, y_train=y_tr, x_test=x_te, y_test=y_te)
    return str(path)


def train_argv(data, config, out, *extra):
    modality = "image" if np.load(data)["x_train"].ndim == 4 else "signal"
    return ["--dataset", "npz", "--data_path", data, "--modality", modality, "--arch", ARCH, "--spectral_config", config,
            "--epochs", "2", "--batch_size", "16", "--lr", "0.05", "--crop_pad", "0",
            "--augment", "none", "--device", "/CPU:0", "--verbose", "0", "--out_dir", out, *extra]


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope="module", params=[(16, 16, 3), (32, 2)], ids=["image", "signal"])
def workspace(request, tmp_path_factory):
    """Données, configuration spectrale et 2 runs (graines 1 et 2), partagés par les tests du module."""
    root = tmp_path_factory.mktemp("ws")
    data = make_npz(root / "data.npz", request.param)
    config = root / "spectral.json"
    config.write_text(json.dumps(SPECTRAL))
    train.main(train_argv(data, str(config), str(root / "runs"), "--n_runs", "2", "--seed", "1",
                          "--run_name", "grp"))
    tf.keras.backend.clear_session()
    return {"root": root, "data": data, "config": str(config), "group": root / "runs" / "grp"}


def test_train_group(workspace):
    group = workspace["group"]
    assert json.loads((group / "group.json").read_text())["seeds"] == [1, 2]
    for seed in (1, 2):
        run = group / f"seed{seed}"
        config = json.loads((run / "config.json").read_text())
        assert config["format_version"] == 2 and "finished_at" in config
        assert (run / "weights.weights.h5").exists()
        assert not (run / "backup").exists()            # point de reprise effacé en fin de run
        assert len(read_csv(run / "history.csv")) == 2
    assert len(read_csv(group / "runs_summary.csv")) == 2
    # tout est déjà fait : la reprise du groupe ne relance rien
    train.main(["--resume", str(group), "--device", "/CPU:0", "--verbose", "0"])


class Interrupt(tf.keras.callbacks.CSVLogger):
    """CSVLogger qui coupe l'entraînement après la première epoch (point de reprise déjà écrit)."""

    def on_epoch_end(self, epoch, logs=None):
        super().on_epoch_end(epoch, logs)
        if epoch == 0:
            raise KeyboardInterrupt


def test_resume_interrupted_run(workspace, monkeypatch):
    out = str(workspace["root"] / "runs_resume")
    argv = train_argv(workspace["data"], workspace["config"], out, "--epochs", "3", "--run_name", "cut")
    monkeypatch.setattr(tf.keras.callbacks, "CSVLogger", Interrupt)
    with pytest.raises(KeyboardInterrupt):
        train.main(argv)
    monkeypatch.undo()
    run = os.path.join(out, "cut")
    assert os.path.isdir(os.path.join(run, "backup"))
    assert "finished_at" not in json.load(open(os.path.join(run, "config.json")))

    tf.keras.backend.clear_session()
    train.main(["--resume", run, "--device", "/CPU:0", "--verbose", "0"])
    config = json.load(open(os.path.join(run, "config.json")))
    assert "finished_at" in config and len(config["resumed_at"]) == 1
    assert [int(r["epoch"]) for r in training.read_history(os.path.join(run, "history.csv"))] == [0, 1, 2]
    assert not os.path.exists(os.path.join(run, "backup"))


def prune_argv(workspace, name, *extra):
    runs = [str(workspace["group"] / "seed1"), str(workspace["group"] / "seed2")]
    return [*runs, "--p", "0", "0.5", "1", "--epochs", "1", "--device", "/CPU:0",
            "--out_dir", str(workspace["root"] / "pruning"), "--name", name, *extra]


def test_prune_pre_post(workspace):
    prune.main(prune_argv(workspace, "both", "--mode", "both"))
    out = workspace["root"] / "pruning" / "both"
    rows = read_csv(out / "results.csv")
    assert len(rows) == 2 * 3 * 2                       # 2 runs x 3 p x (pre, post)
    pre = {(r["run"], float(r["p"])): r for r in rows if r["mode"] == "pre"}
    for run in ("seed1", "seed2"):
        # p = 0 : précision du run ; p = 1 : tous les lambda_in entraînés retirés
        run_acc = json.load(open(workspace["group"] / run / "config.json"))["test_accuracy"]
        assert abs(float(pre[(run, 0.0)]["test_accuracy"]) - run_acc) < 2e-3
        assert float(pre[(run, 1.0)]["fraction_pruned"]) == 1.0
        assert (out / run / "masks" / "p0.50.npz").exists()
        assert (out / run / "post" / "p0.50_r0" / "history.csv").exists()
    summary = read_csv(out / "summary.csv")
    assert {(s["mode"], float(s["p"])) for s in summary} == {(m, p) for m in ("pre", "post") for p in (0, 0.5, 1)}
    assert all(int(s["n"]) == 2 for s in summary)


def test_prune_shards_match(workspace):
    """Deux parties (ce que fait --gpus, un processus par GPU) = le même travail qu'un seul processus."""
    prune.main(prune_argv(workspace, "sharded", "--mode", "pre"))
    out = workspace["root"] / "pruning" / "sharded"
    whole = {(r["run"], r["p"]): r["test_accuracy"] for r in read_csv(out / "results.csv")}
    os.remove(out / "results.csv")
    for k in range(2):
        prune.main(["--resume", str(out), "--shard", f"{k}/2", "--device", "/CPU:0"])
    parts = [read_csv(out / f"results_part{k}.csv") for k in range(2)]
    assert parts[0] and parts[1]
    assert {(r["run"], r["p"]) for r in parts[0]}.isdisjoint({(r["run"], r["p"]) for r in parts[1]})
    merged = {(r["run"], r["p"]): r["test_accuracy"] for r in parts[0] + parts[1]}
    assert merged == whole
    prune.finish(str(out))
    assert len(read_csv(out / "summary.csv")) == 3


def test_prune_refuses_mixed_runs(workspace):
    other = workspace["root"] / "other"
    data = make_npz(workspace["root"] / "other.npz", (8, 8, 1), classes=4)
    train.main(train_argv(data, workspace["config"], str(other), "--epochs", "1", "--run_name", "r"))
    argv = [str(workspace["group"] / "seed1"), str(other / "r"), "--device", "/CPU:0",
            "--out_dir", str(workspace["root"] / "pruning"), "--p", "0"]
    with pytest.raises(SystemExit, match="non comparables"):
        prune.main(argv)
    prune.main(argv + ["--allow_mixed", "--name", "mixed"])


def test_plots(workspace):
    out = workspace["root"] / "pruning" / "both"
    plot.main(["pruning", str(out), "--formats", "png"])
    assert (out / "figures" / "accuracy_vs_p.png").exists()
    plot.main(["history", str(workspace["group"] / "seed1"), str(workspace["group"] / "seed2"),
               "--formats", "png"])
    assert (workspace["group"] / "figures" / "history.png").exists()
    plot.main(["masks", str(out), "--p", "0.5", "--formats", "png"])
    assert (out / "figures" / "masks.png").exists()


def test_bench(workspace, capsys):
    shape = [int(s) for s in json.load(open(workspace["group"] / "seed1" / "config.json"))["dataset"]["input_shape"]]
    bench.main(["--input_shape", *map(str, shape), "--num_classes", "3", "--batch_size", "16",
                "--device", "/CPU:0", "--spectral_config", workspace["config"]])
    assert "X_win" in capsys.readouterr().out


def test_train_shard(workspace):
    """--shard k/n : chaque part n'entraîne que ses graines, dans le même groupe."""
    out = str(workspace["root"] / "runs_shard")
    argv = train_argv(workspace["data"], workspace["config"], out, "--epochs", "1", "--n_runs", "3",
                      "--run_name", "g")
    train.main(argv + ["--shard", "1/2"])                # graine 43 seulement
    group = workspace["root"] / "runs_shard" / "g"
    assert sorted(p.name for p in group.glob("seed*")) == ["seed43"]
    train.main(argv + ["--shard", "0/2"])                # graines 42 et 44
    assert sorted(p.name for p in group.glob("seed*")) == ["seed42", "seed43", "seed44"]
    train.main(argv + ["--shard", "0/2"])                # relance : rien à refaire
    assert len(read_csv(group / "runs_summary.csv")) == 3


def test_prune_prepare_shards_finish(workspace):
    """--prepare puis une part par (run, p) en post-training, puis --finish : ce que fait le plan Slurm."""
    out = workspace["root"] / "pruning" / "planned"
    prune.main(prune_argv(workspace, "planned", "--mode", "post", "--prepare"))
    assert (out / "config.json").exists() and not list(out.glob("results*.csv"))
    n = 2 * 3
    for k in range(n):
        prune.main(["--resume", str(out), "--shard", f"{k}/{n}"])   # périphérique repris du dossier
    assert len(read_csv(out / f"results_part{n - 1}.csv")) == 1
    prune.main(["--resume", str(out), "--finish"])
    assert all(int(s["n"]) == 2 for s in read_csv(out / "summary.csv"))
    for run in ("seed1", "seed2"):
        assert len(list((out / run / "masks").glob("p*.npz"))) == 3
    # plan relancé : --prepare du même dossier ne change rien ; avec d'autres réglages, refusé
    prune.main(prune_argv(workspace, "planned", "--mode", "post", "--prepare"))
    assert all(int(s["n"]) == 2 for s in read_csv(out / "summary.csv"))
    with pytest.raises(SystemExit):
        prune.main(prune_argv(workspace, "planned", "--mode", "pre", "--prepare"))


def test_plan(tmp_path):
    spec = {"name": "s", "datasets": ["mnist", "ucr:GunPoint"], "n_runs": 3,
            "train": {"epochs": 2, "nesterov": False},
            "pruning": [{"mode": "pre"}, {"mode": "post", "method": "mixte", "repeats": 2}],
            "p": [0, 0.5], "slurm": {"per_gpu": 2}}
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(spec))
    plan.main([str(path), "--jobs_dir", str(tmp_path / "jobs")])
    here = tmp_path / "jobs" / "s"
    lines = {s: (here / f"{s}.tasks").read_text().splitlines() for s in plan.STAGES}
    assert len(lines["train"]) == 2 * 3 and "--no-nesterov" in lines["train"][0]
    assert lines["train"][1].endswith("--shard 1/3")
    assert len(lines["prepare"]) == 2 * 2
    assert len(lines["prune"]) == 2 * (3 + 3 * 2 * 2)       # pré : un par run ; post : run x p x répétition
    assert len(lines["finish"]) == 2
    assert "#SBATCH --array=0-14" in (here / "slurm_prune.sh").read_text()   # 30 tâches, 2 par GPU
    assert "--gres=gpu:1" in (here / "slurm_train.sh").read_text()
    assert "--gres=gpu" not in (here / "slurm_finish.sh").read_text()


@pytest.mark.parametrize("method", ["gradient", "mixte"])
def test_prune_random_baseline(workspace, method):
    """Masque de contrôle : même nombre de poids retirés que la méthode, mais d'autres poids."""
    real, rand = f"real_{method}", f"random_{method}"
    prune.main(prune_argv(workspace, real, "--mode", "pre", "--method", method))
    prune.main(prune_argv(workspace, rand, "--mode", "pre", "--method", method, "--random_baseline"))
    out = workspace["root"] / "pruning"
    assert json.load(open(out / rand / "config.json"))["args"]["random_baseline"] is True
    a, b = (np.load(out / name / "seed1" / "masks" / "p0.50.npz") for name in (real, rand))
    for layer in a.files:
        assert a[layer].sum() == b[layer].sum()          # même nombre de poids gardés
        assert (a[layer] != b[layer]).any()              # mais pas les mêmes
        if method == "mixte":                            # même structure : pixels communs à tous les filtres
            assert (b[layer] == b[layer][:1, :1]).all()
    rows = {(r["run"], r["p"]): r for r in read_csv(out / rand / "results.csv")}
    assert rows[("seed1", "0.0000")]["test_accuracy"] == read_csv(out / real / "results.csv")[0]["test_accuracy"]


def test_prune_global_and_other_params(workspace):
    """scripts/prune.py --scope global sur les deux couches entraînées, et --param alpha / lambda_out."""
    out = workspace["root"] / "pruning"
    prune.main(prune_argv(workspace, "global", "--mode", "pre", "--scope", "global"))
    rows = read_csv(out / "global" / "results.csv")
    half = [r for r in rows if r["p"] == "0.5000"][0]
    per_layer = dict(x.split(":") for x in half["pruned_per_layer"].split(";"))
    assert len(per_layer) == 2                                   # deux couches, un seuil commun
    assert json.load(open(out / "global" / "config.json"))["args"]["scope"] == "global"
    for param in ("alpha", "lambda_out"):                        # non entraînés : couches données
        prune.main(prune_argv(workspace, param, "--mode", "both", "--param", param, "--layers", "0-1"))
        rows = read_csv(out / param / "results.csv")
        assert {r["mode"] for r in rows} == {"pre", "post"}
        one = [r for r in rows if r["p"] == "1.0000" and r["mode"] == "pre"][0]
        assert float(one["fraction_pruned"]) == 1.0


def test_plots_any_layer(workspace):
    """Figures masks (toute couche, un filtre, alpha), layers (pruning global) et filters."""
    out = workspace["root"] / "pruning"
    geo = json.load(open(out / "global" / "seed1" / "masks" / "layers.json"))
    assert geo["scope"] == "global" and [m["conv_index"] for m in geo["layers"]] == [0, 1]
    figs = out / "global" / "figures"
    plot.main(["masks", str(out / "global"), "--layer", "1", "--filters", "0", "3", "--p", "0.5",
               "--formats", "png", "--out", str(figs / "m1")])
    plot.main(["masks", str(out / "alpha"), "--layer", "1", "--p", "0.5", "--formats", "png",
               "--out", str(figs / "alpha")])
    plot.main(["layers", str(out / "global"), "--formats", "png", "--out", str(figs / "layers")])
    for layer in ("0", "1"):
        plot.main(["filters", str(out / "global"), "--layer", layer, "--filters", "0", "1",
                   "--p", "0.5", "--example", "2", "--formats", "png", "--out", str(figs / f"f{layer}")])
    for name in ("m1", "alpha", "layers", "f0", "f1"):
        assert (figs / f"{name}.png").exists(), name
    with pytest.raises(SystemExit, match="lambda_in seulement"):
        plot.main(["filters", str(out / "alpha"), "--formats", "png", "--out", str(figs / "x")])
