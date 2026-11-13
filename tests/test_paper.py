"""
paper_results.py (specprune.cli.paper) sur des dossiers construits à la main : les nombres de
pixels de la table (N_used, N_filter) sont comparés à des valeurs calculées à la main, et les
précisions à la médiane des results.csv. Rapide : aucun modèle n'est construit.

    pytest tests/test_paper.py
"""
import csv
import json
import os

import numpy as np
import pytest

from specprune.cli import paper

GRID, PAD, SIZE = [6, 6], [1, 1], [4, 4]      # image 4 x 4, une position de padding de chaque côté


def on_grid(values_4x4, pad_value=100.0):
    """(..., 16) valeurs des pixels de l'image -> (..., 36) sur la grille avec padding."""
    out = np.full(values_4x4.shape[:-1] + (6, 6), pad_value)
    out[..., 1:5, 1:5] = values_4x4.reshape(values_4x4.shape[:-1] + (4, 4))
    return out.reshape(values_4x4.shape[:-1] + (36,))


def toy_lambdas():
    i = np.arange(16, dtype=float)
    # toy1 : 2 filtres, 1 canal. Filtre 0 croît avec le pixel, filtre 1 décroît (deux fois moins fort).
    toy1 = on_grid(np.stack([i, 0.5 * (15 - i)])[:, None, :])                 # (F=2, C=1, 36)
    # toy2 : 1 filtre, 2 canaux. Canal 0 croît, canal 1 décroît : somme constante sur les canaux.
    toy2 = on_grid(np.stack([i, 15 - i])[None, :, :])                          # (F=1, C=2, 36)
    return {"toy1": toy1, "toy2": toy2}


# Valeurs attendues à p = 0.5, en % des 16 pixels : (utilisés par au moins un filtre, moyenne par filtre)
#   toy1, gradient = element (C = 1) : le filtre 0 garde les pixels 8-15, le filtre 1 les pixels 0-7
#   toy1, mixte : score 7.5 + 0.5 i, les pixels 8-15 sont gardés pour les deux filtres
#   toy2, gradient : chaque pixel garde un de ses deux canaux -> tous les pixels sont encore vus
#   toy2, element / mixte : scores tous égaux (ex aequo au seuil) -> rien n'est retiré
EXPECTED = {("toy1", "gradient"): (100, 50), ("toy1", "element"): (100, 50), ("toy1", "mixte"): (50, 50),
            ("toy2", "gradient"): (100, 100), ("toy2", "element"): (100, 100), ("toy2", "mixte"): (100, 100)}
PRE = {"gradient": [0.90, 0.80], "element": [0.70, 0.60], "mixte": [0.50, 0.30]}   # précisions à p = 0.5 (2 runs)


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f)


def write_results(folder, mode, accs, runs):
    with open(os.path.join(folder, "results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["run", "mode", "p", "repeat", "test_accuracy"])
        w.writeheader()
        for run, acc in zip(runs, accs):
            for p, a in ((0.0, 0.95), (0.5, acc), (1.0, 0.1)):
                w.writerow({"run": run, "mode": mode, "p": f"{p:.4f}", "repeat": 0, "test_accuracy": a})


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    root = tmp_path_factory.mktemp("paper")
    for ds, lam in toy_lambdas().items():
        run_dirs = []
        for seed in (1, 2):
            run = root / "runs" / f"grp_{ds}" / f"seed{seed}"
            os.makedirs(run / "spectral")
            np.save(run / "spectral" / "conv0_lambda_in.npy", lam)
            meta = {"layer": "conv0", "conv_index": 0, "dim": 2, "file": "conv0_lambda_in.npy",
                    "shape": list(lam.shape), "padded_grid": GRID, "padding": PAD, "input_hw": SIZE, "groups": 1}
            write_json(str(run / "config.json"),
                       {"finished_at": "2026-11-12T00:00:00", "lambda_in_files": [meta], "test_accuracy": 0.95,
                        "dataset": {"num_classes": 10}, "run_name": f"seed{seed}",
                        "args": {"dataset": "npz", "data_path": f"/data/{ds}.npz", "arch": "spectral_resnet20"}})
            run_dirs.append(str(run))
        runs = [os.path.basename(r) for r in run_dirs]
        folders = [(f"pre_{m}", "pre", m, False, PRE[m]) for m in PRE]
        folders += [("post_mixte", "post", "mixte", False, [0.85, 0.75]),
                    ("pre_mixte_random", "pre", "mixte", True, [0.20, 0.10])]
        for name, mode, method, random, accs in folders:
            folder = str(root / "runs_pruning" / f"{ds}_{name}")
            write_json(os.path.join(folder, "config.json"),
                       {"runs": run_dirs, "args": {"mode": mode, "method": method, "param": "lambda_in",
                                                   "criterion": "percentile", "include_padding": False,
                                                   "random_baseline": random, "run_dirs": run_dirs,
                                                   "p": [0.0, 0.5, 1.0], "repeats": 1}})
            write_results(folder, mode, accs, runs)
    out = root / "out"
    paper.main(["--runs_dir", str(root / "runs"), "--pruning_dir", str(root / "runs_pruning"),
                "--out", str(out), "--datasets", "toy1", "toy2", "--only", "importance", "masks",
                "accuracy", "table", "--table_p", "0.5", "--p_show", "0", "0.5", "--formats", "png",
                "--dpi", "50", "--random", "--table_random"])
    with open(out / "table.csv") as f:
        rows = {(r["dataset"], r["method"]): r for r in csv.DictReader(f)}
    return {"out": out, "rows": rows}


@pytest.mark.parametrize("key", list(EXPECTED))
def test_pixels_kept(workspace, key):
    ds, method = key
    row = workspace["rows"][(ds, paper.METHOD_LABELS[method])]
    used, per_filter = EXPECTED[key]
    assert int(row["pixels_total"]) == 16                       # padding exclu
    assert float(row["pixels_used_fraction"]) * 100 == pytest.approx(used)
    assert float(row["pixels_per_filter_fraction"]) * 100 == pytest.approx(per_filter)


def test_accuracies(workspace):
    for m, accs in PRE.items():
        row = workspace["rows"][("toy1", paper.METHOD_LABELS[m])]
        assert float(row["pre_median"]) == pytest.approx(np.median(accs))
        assert float(row["unpruned_median"]) == pytest.approx(0.95)
    mixed = workspace["rows"][("toy1", "Mixed")]
    assert float(mixed["post_median"]) == pytest.approx(0.80)
    assert float(mixed["random_median"]) == pytest.approx(0.15)   # masque de contrôle
    assert workspace["rows"][("toy1", "Gradient")]["post_median"] == "nan"


def test_outputs(workspace):
    out = workspace["out"]
    for name in ("importance_toy1", "importance_all", "masks_toy1", "accuracy_toy1", "accuracy_all"):
        assert (out / f"{name}.png").exists(), name
    tex = (out / "table.tex").read_text()
    assert "Random" in tex and tex.count("\\\\") == 2 + 6     # 2 lignes d'en-tête + 6 lignes de résultats
    assert json.loads((out / "settings.json").read_text())["datasets"]["toy1"]["include_padding"] is False
