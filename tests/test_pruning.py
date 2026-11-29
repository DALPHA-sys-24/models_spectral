"""
Pruning (specprune/prune.py) : méthodes gradient / element / mixte, critères percentile et rank,
padding exclu, gel des lambda pour le post-training (seuls les phi bougent, les zéros restent à
zéro), réassignation de valeurs.

    pytest tests/test_pruning.py
"""
import json

import numpy as np
import pytest
import tensorflow as tf

from specprune.models import AgentNetwork, configure_spectral
from specprune.prune import (apply_masks, assign_spectral_weights, compute_masks, freeze_spectral,
                             get_spectral_values, prune_spectral, save_weights, select_layers)
from specprune.runs import spectral_layers, valid_positions

SHAPES = [(16, 16, 3), (64, 2)]   # image (SpecCnn2D) et signal (SpecCnn1D)


def build(shape):
    # lambda_in entraîné dans les couches 0 et 1, valeurs aléatoires pour un classement net
    configure_spectral({"default": {"trainable_lambda_in": False, "trainable_lambda_out": False,
                                    "trainable_alpha": False},
                        "layers": {"0-1": {"trainable_lambda_in": True, "lambda_in_l1": 0.0,
                                           "lambda_in_initializer": "random_normal"}}})
    agent = AgentNetwork(arch="spectral_resnet20", num_classes=3)
    agent(tf.zeros((1,) + shape))
    return agent


def setup(shape):
    agent = build(shape)
    l0, l1 = select_layers(agent)
    assert [l.name for l in (l0, l1)] == [l.name for l in spectral_layers(agent)[:2]]
    original = get_spectral_values(agent, "lambda_in", "0-1")
    w0, v0 = np.abs(original[l0.name]), valid_positions(l0)
    pix = v0[0, 0]                    # positions hors padding
    n_pix = int(pix.sum())
    return agent, l0, l1, original, w0, v0, pix, n_pix


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("crit", ["percentile", "rank"])
def test_methods(shape, crit):
    agent, l0, l1, original, w0, v0, pix, n_pix = setup(shape)
    for p in (0.0, 1.0):          # p = 0 : rien ; p = 1 : tout
        for method in ("gradient", "element", "mixte"):
            rep = compute_masks(agent, p, method=method, criterion=crit, values=original)
            assert rep.pruned == (0 if p == 0 else rep.total), (crit, p, method)
            for layer in (l0, l1):  # positions de padding toujours gardées
                assert rep.masks[layer.name][~valid_positions(layer)].all()

    p = 0.4
    k = round(p * n_pix)
    # gradient : dans chaque filtre, la fraction p des |w| (tous canaux) est retirée
    m = compute_masks(agent, p, method="gradient", criterion=crit, values=original).masks[l0.name]
    for f in range(m.shape[0]):
        vals = w0[f][v0[f]]
        gone, kept = vals[~m[f][v0[f]]], vals[m[f][v0[f]]]
        assert abs(gone.size - p * vals.size) <= 1 and gone.max() <= kept.min()
    assert not (m == m[:, :1]).all()   # un pixel peut garder une partie de ses canaux

    # element : par filtre, pixel retiré pour tous les canaux, selon la somme des |w| sur C
    m = compute_masks(agent, p, method="element", criterion=crit, values=original).masks[l0.name]
    assert (m == m[:, :1]).all()
    for f in range(m.shape[0]):
        score, keep = w0[f].sum(axis=0)[pix], m[f, 0][pix]
        assert abs((~keep).sum() - k) <= 1 and score[~keep].max() <= score[keep].min()
    assert not (m == m[:1]).all()      # les filtres ne retirent pas les mêmes pixels

    # mixte : mêmes pixels retirés pour tous les filtres, score sommé sur F et C
    m = compute_masks(agent, p, method="mixte", criterion=crit, values=original).masks[l0.name]
    assert (m == m[:1, :1]).all()
    score, keep = w0.sum(axis=(0, 1))[pix], m[0, 0][pix]
    assert abs((~keep).sum() - k) <= 1 and score[~keep].max() <= score[keep].min()


@pytest.mark.parametrize("shape", SHAPES)
def test_freeze_and_assign(shape):
    agent, l0, l1, original, w0, v0, pix, n_pix = setup(shape)
    # pruning en place : poids hors masque à zéro
    rep = prune_spectral(agent, 0.3, layers="0")
    assert (l0.lambda_in.numpy()[~rep.masks[l0.name]] == 0).all()

    # post-training : seuls les phi sont entraînés, les zéros restent à zéro
    apply_masks(agent, rep.masks, values=original)
    counts = freeze_spectral(agent, "phi")
    # Keras 3 : "phi_weights" ; Keras 2 : "spec_cnn2d/phi_weights:0"
    assert all(v.name.split("/")[-1].split(":")[0] == "phi_weights" for v in agent.trainable_variables)
    phi_before = l0.phi_weights.numpy().copy()
    agent.compile(optimizer=tf.keras.optimizers.SGD(0.1), loss="sparse_categorical_crossentropy")
    x = np.random.randn(16, *shape).astype("float32")
    agent.fit(x, np.random.randint(0, 3, 16), epochs=1, verbose=0)
    assert np.allclose(l0.lambda_in.numpy(), np.where(rep.masks[l0.name], original[l0.name], 0))
    assert not np.allclose(l0.phi_weights.numpy(), phi_before)

    # réassignation (ex. médiane de plusieurs runs)
    assert assign_spectral_weights(agent, original, verbose=False) == 2
    assert np.allclose(l0.lambda_in.numpy(), original[l0.name])
    assert counts["trainable"] > 0


@pytest.mark.parametrize("shape", SHAPES)
def test_save_after_freeze(shape, tmp_path):
    """Poids enregistrés après freeze_spectral : relus tels quels par un modèle neuf (Keras 2 et 3)."""
    agent = build(shape)
    order = list(agent.weights)            # ordre d'origine (Keras 2 : freeze_spectral le change)
    freeze_spectral(agent, "phi")
    for v in agent.weights:
        v.assign(np.random.randn(*v.shape).astype("float32"))
    path = str(tmp_path / "w.weights.h5")
    save_weights(agent, path)
    other = build(shape)
    other.load_weights(path)
    for a, b in zip(order, other.weights):
        assert np.array_equal(a.numpy(), b.numpy()), a.name


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("method", ["gradient", "element", "mixte"])
def test_global_scope(shape, method):
    """Un seul seuil pour les deux couches : p de l'ensemble retiré, mais pas p de chaque couche."""
    agent, l0, l1, original, *_ = setup(shape)
    vals = dict(original)
    vals[l1.name] = vals[l1.name] * 10.0          # couche 1 bien plus forte : elle doit moins perdre
    rep = compute_masks(agent, 0.5, method=method, values=vals, scope="global")
    frac = rep.per_layer()
    assert frac[l0.name] > 0.5 > frac[l1.name]
    # gradient : chaque poids est un score, donc p de tous les poids est retiré
    # (element / mixte : p des (filtre, position) ou des positions, pas des poids)
    if method == "gradient":
        assert abs(rep.fraction - 0.5) < 0.01
    # mêmes structures que par couche
    m = rep.masks[l0.name]
    if method == "element":
        assert (m == m[:, :1]).all()
    if method == "mixte":
        assert (m == m[:1, :1]).all()
    for layer in (l0, l1):
        assert rep.masks[layer.name][~valid_positions(layer)].all()   # padding gardé
    # par couche (défaut) : chaque couche perd p
    per_layer = compute_masks(agent, 0.5, method=method, values=vals).per_layer()
    assert all(abs(v - 0.5) < 0.05 for v in per_layer.values())


@pytest.mark.parametrize("param", ["lambda_out", "alpha"])
def test_prune_output_weights(param):
    """lambda_out et alpha : positions de sortie, toutes classées ; couches choisies par indice."""
    configure_spectral({"default": {"trainable_lambda_in": False, "trainable_lambda_out": False,
                                    "trainable_alpha": False},
                        "layers": {"0-1": {f"trainable_{param}": True,
                                           f"{param}_initializer": "random_normal"}}})
    from specprune.layers import set_fast_path
    agent = AgentNetwork(arch="spectral_resnet20", num_classes=3)
    agent(tf.zeros((1, 16, 16, 3)))
    layers = select_layers(agent, "trained", param)
    assert len(layers) == 2
    for method in ("gradient", "element", "mixte"):
        rep = prune_spectral(agent, 0.3, param=param, method=method)
        for layer in layers:
            w, m = getattr(layer, param).numpy(), rep.masks[layer.name]
            assert m.shape == w.shape and abs((~m).mean() - 0.3) < 0.05
            assert (w[~m] == 0).all()
        if method == "mixte":
            assert (m == m[:1, :1]).all()
    set_fast_path(True)


def test_global_refuses_frozen_layers():
    """Pruning global entre une couche entraînée et une couche figée : refusé sauf allow_frozen."""
    from specprune.layers import set_fast_path
    set_fast_path(False)                       # couches figées modifiables (comme scripts/prune.py --layers)
    try:
        agent = build((16, 16, 3))             # lambda_in entraîné dans les couches 0 et 1 seulement
        with pytest.raises(ValueError, match=r"couches \[2\]"):
            compute_masks(agent, 0.5, layers="0-2", scope="global")
        rep = compute_masks(agent, 0.5, layers="0-2", scope="global", allow_frozen=True)
        names = [l.name for l in spectral_layers(agent)[:3]]
        assert rep.per_layer()[names[2]] == 0.0    # la couche figée (valeurs 1) ne perd rien
        compute_masks(agent, 0.5, layers="0-2")    # par couche : accepté
        compute_masks(agent, 0.5, scope="global")  # couches entraînées seulement : accepté
    finally:
        set_fast_path(True)


def test_method_registry():
    """Méthode ajoutée au registre : utilisable par layer_mask et global_masks comme les autres."""
    from specprune import prune as pr
    from specprune.prune import methods as registry
    rng = np.random.default_rng(0)
    w, valid = rng.normal(size=(4, 3, 20)), np.ones((4, 3, 20), bool)
    try:
        pr.register_method("canal", (0,), False, "canal-position commun aux filtres")
        assert "canal" in pr.method_names()
        keep = pr.layer_mask(w, valid, 0.5, "canal", "rank")
        assert (keep == keep[:1]).all()                      # même masque pour tous les filtres
        assert keep[0].sum() == 30                            # 60 (canal, position), moitié gardée
        g = pr.global_masks([(w, valid)], 0.5, "canal", "rank")[0]
        assert (g == keep).all()                              # une couche : même classement
    finally:
        registry._METHODS.pop("canal", None)
    with pytest.raises(ValueError):
        pr.layer_mask(w, valid, 0.5, "inconnue", "rank")


def test_prune_config_roundtrip():
    """PruneConfig : JSON aller-retour, anciens config.json (clés absentes ou retirées), validation."""
    from specprune.prune import PruneConfig
    cfg = PruneConfig(run_dirs=["a"], mode="both", p=[0, 0.5], repeats=2, scope="global")
    assert PruneConfig.from_dict(json.loads(json.dumps(cfg.to_dict()))) == cfg
    assert cfg.n_rows() == 2 + 4
    old = {"run_dirs": ["a"], "mode": "pre", "p": [0.5], "method": "mixte", "gpus": [0], "finish": False}
    cfg = PruneConfig.from_dict(old)
    assert (cfg.scope, cfg.random_baseline, cfg.allow_frozen, cfg.method) == ("layer", False, False, "mixte")
    for bad in ({"p": [1.5]}, {"method": "x"}, {"scope": "x"}, {"mode": "x"}):
        with pytest.raises(ValueError):
            PruneConfig(**bad)
