"""
Fichiers de configuration (configs/) et option --config : lecteur YAML intégré (sans PyYAML),
fichiers livrés lisibles par leur commande, priorité ligne de commande > fichier, erreurs,
noms de configurations spectrales, registres (datasets, commandes), python -m specprune.

    pytest tests/test_configs.py
"""
import glob
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from specprune import CONFIGS_DIR, PROJECT_ROOT
from specprune.cli import COMMANDS, command, common
from specprune.utils.configio import find_config, load_config, load_options, parse_yaml

ALL_YAML = sorted(glob.glob(os.path.join(CONFIGS_DIR, "**", "*.yaml"), recursive=True))


@pytest.mark.parametrize("path", ALL_YAML, ids=lambda p: os.path.relpath(p, CONFIGS_DIR))
def test_builtin_yaml_matches_pyyaml(path):
    """Le lecteur intégré (Lyra, sans PyYAML) lit chaque fichier livré comme PyYAML."""
    yaml = pytest.importorskip("yaml")
    text = open(path, encoding="utf-8").read()
    assert parse_yaml(text, path) == yaml.safe_load(text)


def test_builtin_yaml_cases():
    text = """
# commentaire
a: 1
b: 1.0e-2          # nombre
c: 1e-2            # chaîne (comme PyYAML)
d: [1, 2.5, "x, y", true, null]
e:
  - mode: pre
    method: element
  - mode: post
    p: [0, 0.5]
f:
  "0":
    g: false
h: {}
i: 'texte # pas un commentaire'
j:
  - un
  - deux
"""
    expected = {"a": 1, "b": 0.01, "c": "1e-2", "d": [1, 2.5, "x, y", True, None],
                "e": [{"mode": "pre", "method": "element"}, {"mode": "post", "p": [0, 0.5]}],
                "f": {"0": {"g": False}}, "h": {}, "i": "texte # pas un commentaire", "j": ["un", "deux"]}
    assert parse_yaml(text) == expected
    yaml = pytest.importorskip("yaml")
    assert yaml.safe_load(text) == expected
    with pytest.raises(ValueError):
        parse_yaml("a: 1\n   b: 2\n")


def test_load_config_without_pyyaml(monkeypatch, tmp_path):
    """Sans PyYAML, les .yaml passent par le lecteur intégré."""
    monkeypatch.setitem(sys.modules, "yaml", None)
    path = tmp_path / "c.yaml"
    path.write_text("x: [1, 2]\n")
    assert load_config(str(path)) == {"x": [1, 2]}
    (tmp_path / "c.json").write_text(json.dumps({"x": 3}))
    assert load_config(str(tmp_path / "c.json")) == {"x": 3}


def test_spectral_configs_resolve():
    """Noms de configs/spectral/, anciens noms (configs/*.json) et fichiers YAML lus par les modèles."""
    from specprune.models import configure_spectral, get_spectral_config
    assert common.resolve_spectral_config("default").endswith("spectral/default.yaml")
    assert common.resolve_spectral_config("configs/spectral_config.json").endswith("spectral/default.yaml")
    assert common.resolve_spectral_config("classique.json").endswith("spectral/classique.yaml")
    configure_spectral(common.resolve_spectral_config("default"))
    assert get_spectral_config()["layers"]["0"]["trainable_lambda_in"] is True
    configure_spectral()


SECTIONS = {"train": "train", "tune": "tune", "prune": "prune", "paper": "paper"}


@pytest.mark.parametrize("cmd", sorted(SECTIONS))
def test_shipped_configs_parse(cmd):
    """Chaque fichier de configs/<commande>/ est accepté par sa commande (clés et valeurs valides)."""
    module = __import__(COMMANDS[cmd][0], fromlist=["parse_args"])
    files = glob.glob(os.path.join(CONFIGS_DIR, SECTIONS[cmd], "*.yaml"))
    assert files
    for path in files:
        argv = ["--config", os.path.splitext(os.path.basename(path))[0]]
        if cmd == "prune":
            argv = ["runs/x"] + argv
        args = module.parse_args(argv)
        for key, value in load_options(path, (os.path.dirname(path),)).items():
            got = getattr(args, key)
            if key == "spectral_config":     # tune résout le nom en chemin
                got = os.path.splitext(os.path.basename(got))[0] if os.path.isabs(got) else got
            assert got == value or (isinstance(value, list) and list(got) == value), (path, key, got, value)


def test_plot_and_plan_configs(tmp_path):
    from specprune.cli import plan, plot
    args = plot.parse_args(["pruning", "d", "--config", "nature_single"])
    assert args.width_mm == 89 and args.formats == ["pdf", "png"]
    plan.main(["serie1", "--jobs_dir", str(tmp_path)])
    tasks = (tmp_path / "serie1" / "train.tasks").read_text().splitlines()
    assert len(tasks) == 3 * 5 and tasks[0].startswith("python scripts/train.py")
    assert "--spectral_config default" in tasks[0]
    assert "--model_tuner" in tasks[0] and "--lr" not in tasks[0]             # serie1 : tuning d'abord
    tune = (tmp_path / "serie1" / "tune.tasks").read_text().splitlines()
    assert len(tune) == 3 * 2                                                 # dataset x worker
    prune = (tmp_path / "serie1" / "prepare.tasks").read_text()
    assert "--epochs 50" in prune                                             # post : 50 epochs


def test_config_priority_and_errors(tmp_path):
    from specprune.cli import prune
    a, b = tmp_path / "a.yaml", tmp_path / "b.yaml"
    a.write_text("method: mixte\nepochs: '7'\np: 0.5\nscope: global\n")
    b.write_text("method: gradient\n")
    args = prune.parse_args(["r", "--config", str(a)])
    assert (args.method, args.epochs, args.p, args.scope) == ("mixte", 7, [0.5], "global")
    args = prune.parse_args(["r", "--config", str(a), "--config", str(b), "--epochs", "3"])
    assert (args.method, args.epochs) == ("gradient", 3)          # dernier fichier, puis ligne de commande
    assert args.config == [str(a), str(b)]
    for text in ("methode: mixte\n", "method: inconnue\n", "epochs: abc\n"):
        a.write_text(text)
        with pytest.raises(SystemExit):
            prune.parse_args(["r", "--config", str(a)])
    with pytest.raises(SystemExit):
        prune.parse_args(["r", "--config", "absent"])


def test_find_config(tmp_path):
    (tmp_path / "x.yaml").write_text("a: 1\n")
    assert find_config("x", str(tmp_path)) == str(tmp_path / "x.yaml")
    assert find_config("x.json", str(tmp_path)) == str(tmp_path / "x.yaml")
    assert find_config("y", str(tmp_path)) == ""


def test_dataset_registry():
    from specprune.data import Loaded, available_datasets, load_dataset, register_dataset
    from specprune.data import registry
    rng = np.random.default_rng(0)

    def load(arg, path, stream):
        x, y = rng.random((20, 8, 8, 1)).astype("float32"), np.arange(20) % 2
        return Loaded((x[:14], y[:14], x[14:], y[14:]), "test", ["a", "b"])

    try:
        register_dataset("essai", load, default_augment="crop")
        assert "essai" in available_datasets()
        (x, y), _, (xt, yt), info = load_dataset("essai")
        assert info.input_shape == [8, 8, 1] and info.augment == "crop" and info.class_names == ["a", "b"]
    finally:
        registry._SOURCES.pop("essai", None)
    with pytest.raises(SystemExit):
        load_dataset("inconnu")


def test_command_registry():
    assert set(COMMANDS) == {"train", "tune", "prune", "plot", "paper", "plan", "bench"}
    for name in COMMANDS:
        assert callable(command(name))
        assert os.path.exists(os.path.join(PROJECT_ROOT, "scripts", f"{name}.py"))
    out = subprocess.run([sys.executable, "-m", "specprune"], cwd=PROJECT_ROOT, capture_output=True, text=True)
    assert "prune" in out.stdout
    out = subprocess.run([sys.executable, os.path.join(PROJECT_ROOT, "scripts", "plan.py"), "-h"],
                         cwd="/", capture_output=True, text=True)
    assert out.returncode == 0 and "--config" in out.stdout


def test_no_python_file_at_root():
    """Racine du projet : aucun .py (scripts/ et specprune/ seulement)."""
    assert not glob.glob(os.path.join(PROJECT_ROOT, "*.py"))


def test_config_inheritance(tmp_path):
    (tmp_path / "base.yaml").write_text("epochs: 7\nlr: 0.05\nslurm: {mem: 8G, gpus: 1}\n")
    (tmp_path / "mid.yaml").write_text("defaults: base\nlr: 0.2\n")
    (tmp_path / "top.yaml").write_text("defaults: [mid]\nslurm: {mem: 16G}\n")
    assert load_options(str(tmp_path / "top.yaml")) == {"epochs": 7, "lr": 0.2, "slurm": {"mem": "16G", "gpus": 1}}
    (tmp_path / "loop.yaml").write_text("defaults: loop\n")
    with pytest.raises(ValueError):
        load_options(str(tmp_path / "loop.yaml"))
    from specprune.cli import train
    (tmp_path / "b2.yaml").write_text("epochs: 7\nlr: 0.05\n")
    (tmp_path / "t2.yaml").write_text("defaults: b2\nlr: 0.2\n")
    args = train.parse_args(["--config", str(tmp_path / "t2.yaml")])
    assert (args.epochs, args.lr) == (7, 0.2)


def test_dataset_configs():
    """configs/datasets/<dataset>.yaml : sous --config et la ligne de commande, ignoré avec none."""
    from specprune.cli import train, tune
    assert train.parse_args(["--dataset", "mnist"]).epochs == 50
    assert train.parse_args(["--dataset", "mnist1d"]).epochs == 100
    args = train.parse_args(["--dataset", "fashion_mnist"])                 # hérite de mnist.yaml
    assert (args.epochs, args.augment) == (50, "crop_flip") and args.dataset_config.endswith("fashion_mnist.yaml")
    assert train.parse_args(["--config", "cifar10_resnet20"]).epochs == 50   # --config l'emporte
    assert train.parse_args(["--dataset", "mnist", "--epochs", "3"]).epochs == 3
    args = train.parse_args(["--dataset", "mnist", "--dataset_config", "none"])
    assert (args.epochs, args.dataset_config) == (200, "none")
    assert train.parse_args(["--dataset", "npz"]).epochs == 200              # pas de fichier
    assert tune.parse_args(["--dataset", "mnist"]).epochs == 15              # tune : durée d'un essai (configs/tune)
    assert common.dataset_info("cifar100")["chance"] == 0.01
    for path in glob.glob(os.path.join(CONFIGS_DIR, "datasets", "*.yaml")):
        name = os.path.splitext(os.path.basename(path))[0]
        train.parse_args(["--dataset", name])                              # clés valides


def test_removed_command():
    with pytest.raises(SystemExit, match="tune"):
        command("search")
