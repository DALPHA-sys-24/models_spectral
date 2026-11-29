"""
Lecture en flux d'un dossier d'images (--stream) : mêmes données que le chargement en mémoire,
et chaîne entraînement -> pruning sur un run en flux.

    pytest tests/test_data.py
"""
import json

import numpy as np
import pytest
import tensorflow as tf

from specprune.data import ImageFiles, load_dataset, make_tf_datasets
from specprune import runs


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    """train/<classe>/*.png et test/<classe>/*.png, 3 classes, images 12x12 RGB."""
    root = tmp_path_factory.mktemp("folder")
    rng = np.random.default_rng(0)
    for split, n in (("train", 10), ("test", 4)):
        for k in range(3):
            d = root / split / f"c{k}"
            d.mkdir(parents=True)
            for i in range(n):
                img = np.clip(rng.normal(60 + 60 * k, 30, (12, 12, 3)), 0, 255).astype(np.uint8)
                (d / f"{i:03d}.png").write_bytes(tf.io.encode_png(img).numpy())
    return str(root)


@pytest.mark.parametrize("extra", [{}, {"val_split": 0.2}, {"image_size": 8}, {"train_subset": 12}])
def test_stream_matches_memory(folder, extra):
    mem = load_dataset("folder", folder, seed=3, **extra)
    st = load_dataset("folder", folder, seed=3, stream=True, **extra)
    (xm, ym), vm, (tm, tym), im = mem
    (xs, ys), vs, (ts, tys), i_s = st
    assert isinstance(xs, ImageFiles) and isinstance(ts, ImageFiles)
    assert i_s.input_shape == im.input_shape and (i_s.n_train, i_s.n_val, i_s.n_test) == (im.n_train, im.n_val, im.n_test)
    assert i_s.class_names == im.class_names
    np.testing.assert_allclose(i_s.mean, im.mean, atol=1e-5)
    np.testing.assert_allclose(i_s.std, im.std, atol=1e-5)
    np.testing.assert_array_equal(ys, ym)
    np.testing.assert_array_equal(tys, tym)
    np.testing.assert_allclose(ts[0], tm[0], atol=1e-4)           # une image, décodée à la demande
    np.testing.assert_allclose(np.asarray(xs), xm, atol=1e-4)     # tout le train
    if vm:
        np.testing.assert_array_equal(vs[1], vm[1])
        np.testing.assert_allclose(np.asarray(vs[0]), vm[0], atol=1e-4)
    # flux tf.data : test dans l'ordre, train mélangé mais même contenu
    _, _, test_m = make_tf_datasets(mem[0], vm, mem[2], im, 4, 0)
    train_s, _, test_s = make_tf_datasets(st[0], vs, st[2], i_s, 4, 0)
    for (a, la), (b, lb) in zip(test_m, test_s):
        np.testing.assert_allclose(a.numpy(), b.numpy(), atol=1e-4)
        np.testing.assert_array_equal(la.numpy(), lb.numpy())
    assert sum(int(x.shape[0]) for x, _ in train_s) == (len(xs) // 4) * 4


def test_stream_stats_sample(folder):
    """Au-delà de max_samples : statistiques sur un échantillon fixé par la graine (reproductibles)."""
    (x, _), _, _, _ = load_dataset("folder", folder, stream=True)
    raw = x._like(mean=None, std=None)
    a, b = raw.channel_stats(max_samples=7, seed=1), raw.channel_stats(max_samples=7, seed=1)
    np.testing.assert_array_equal(a[0], b[0])
    assert np.all(np.abs(a[0] - raw.channel_stats()[0]) < 0.2)


def test_stream_refused_elsewhere(tmp_path):
    with pytest.raises(SystemExit):
        load_dataset("mnist", stream=True)


def test_stream_pipeline(folder, tmp_path):
    """Entraînement en flux, rechargement du run (même normalisation), pruning pré-training."""
    from specprune.cli import prune, train
    config = tmp_path / "spectral.json"
    config.write_text(json.dumps({"default": {"trainable_lambda_in": False, "trainable_lambda_out": False,
                                              "trainable_alpha": False},
                                  "layers": {"0": {"trainable_lambda_in": True}}}))
    train.main(["--dataset", "folder", "--data_path", folder, "--stream", "--arch", "spectral_resnet20",
                "--spectral_config", str(config), "--epochs", "1", "--batch_size", "8", "--lr", "0.05",
                "--crop_pad", "2", "--device", "/CPU:0", "--verbose", "0",
                "--out_dir", str(tmp_path / "runs"), "--run_name", "st"])
    tf.keras.backend.clear_session()
    run_dir = tmp_path / "runs" / "st"
    cfg = runs.read_config(str(run_dir))
    assert cfg["args"]["stream"] is True
    train_, _, test, info = runs.load_run_data(cfg)
    assert isinstance(test[0], ImageFiles)
    assert sum(int(x.shape[0]) for x, _ in runs.test_dataset(test, info, cfg["args"])) == len(test[0])
    prune.main([str(run_dir), "--mode", "pre", "--p", "0", "0.5", "--device", "/CPU:0",
                "--out_dir", str(tmp_path / "pr"), "--name", "st_pre"])
    rows = list(open(tmp_path / "pr" / "st_pre" / "results.csv"))
    assert len(rows) == 3
