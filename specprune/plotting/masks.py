"""Masques de pruning : part gardée par position, par couche, et ce que voit chaque filtre."""
import json
import os
from typing import Dict, Optional, Sequence

import numpy as np

from matplotlib.colors import LinearSegmentedColormap
from .style import COLORS, Style, _legend, _limits, _read_csv
from ..utils.log import get_logger

log = get_logger(__name__)


# --- Masques : part des poids gardés à chaque position ------------------------------------

def kept_fraction(mask: np.ndarray, meta: Dict, param: str = "lambda_in",
                  filt: Optional[int] = None) -> np.ndarray:
    """
    Masque (F, C, L) -> part des poids gardés par position, (T,) ou (H, W) : moyenne sur tous les
    filtres et canaux, ou sur les canaux du filtre `filt`. lambda_in : positions d'entrée, padding
    retiré ; lambda_out, alpha : positions de sortie (output_grid de layers.json).
    """
    sel = mask if filt is None else mask[filt:filt + 1]
    if param == "lambda_in":
        grid = sel.reshape(sel.shape[:2] + tuple(meta["padded_grid"])).mean(axis=(0, 1))
        crop = tuple(slice(pad, pad + size) for pad, size in zip(meta["padding"], meta["input_hw"]))
        return grid[crop]
    if "output_grid" not in meta:
        raise ValueError("grille de sortie inconnue : relancer scripts/prune.py (masks/layers.json)")
    return sel.reshape(sel.shape[:2] + tuple(meta["output_grid"])).mean(axis=(0, 1))


def _pruning_run(pruning_dir: str, run: Optional[str]):
    """(config du pruning, nom du run, dossier du run)."""
    with open(os.path.join(pruning_dir, "config.json")) as f:
        config = json.load(f)
    by_name = {os.path.basename(os.path.normpath(r)): r for r in config["runs"]}
    run = run or next(iter(by_name))
    if run not in by_name:
        raise ValueError(f"run '{run}' absent de {pruning_dir} : {list(by_name)}")
    return config, run, by_name[run]


def layer_metas(pruning_dir: str, run: Optional[str] = None):
    """
    Couches élaguées d'un run : (param, {nom: géométrie}) depuis masks/layers.json (écrit par
    scripts/prune.py), ou, pour un ancien dossier, depuis les lambda_in_files du run.
    """
    config, run, run_dir = _pruning_run(pruning_dir, run)
    path = os.path.join(pruning_dir, run, "masks", "layers.json")
    if os.path.exists(path):
        with open(path) as f:
            g = json.load(f)
        return g["param"], {m["layer"]: m for m in g["layers"]}
    with open(os.path.join(run_dir, "config.json")) as f:
        files = {m["layer"]: m for m in json.load(f)["lambda_in_files"]}
    return config["args"].get("param", "lambda_in"), files


def _pick_layer(metas: Dict[str, Dict], layer, available) -> str:
    """Couche voulue : nom ou indice de convolution ; défaut, la première élaguée."""
    if layer is None:
        return available[0]
    if str(layer) in metas:
        return str(layer)
    for name, m in metas.items():
        if str(m.get("conv_index")) == str(layer):
            return name
    known = [f"{n} (conv {m.get('conv_index')})" for n, m in metas.items()]
    raise ValueError(f"couche '{layer}' inconnue : {known}")


def load_masks(pruning_dir: str, run: Optional[str] = None, layer=None, filt: Optional[int] = None,
               raw: bool = False):
    """
    Masques enregistrés par scripts/prune.py pour un run et une couche (nom ou indice de convolution) :
    {p: part gardée par position} (raw=True : {p: masque (F, C, L)}), géométrie, param.
    """
    param, metas = layer_metas(pruning_dir, run)
    _, run, _ = _pruning_run(pruning_dir, run)
    folder = os.path.join(pruning_dir, run, "masks")
    out, key = {}, None
    for name in sorted(f for f in os.listdir(folder) if f.endswith(".npz")):
        data = np.load(os.path.join(folder, name))
        key = key or _pick_layer(metas, layer, data.files)
        if key not in data.files:
            raise ValueError(f"couche '{key}' non élaguée dans {pruning_dir} : {data.files}")
        m = data[key]
        if m.ndim != 3:                      # poids sans structure (filtre, canal, position)
            m = m.reshape(m.shape[0] if m.ndim else 1, 1, -1)
        out[float(name[1:-4])] = m if raw else kept_fraction(m, metas[key], param, filt)
    if not out:
        raise ValueError(f"aucun masque dans {folder}")
    return out, metas[key], param


KEPT_CMAP = LinearSegmentedColormap.from_list("kept", [COLORS[0], "#f2f2f2", COLORS[1]])


def _select_p(available, p_values):
    ps = sorted(available) if p_values is None else [p for p in sorted(available)
                                                     if any(abs(p - q) < 1e-9 for q in p_values)]
    if not ps:
        raise ValueError(f"aucun des p demandés parmi {sorted(available)}")
    return ps


def _clean(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def plot_masks(pruning_dir: str, style: Style, run: Optional[str] = None, layer=None,
               p_values: Optional[Sequence[float]] = None, xlabel: Optional[str] = None,
               ylabel: Optional[str] = None, cbar_label: str = "Fraction of weights kept",
               filters: Optional[Sequence[int]] = None):
    """
    Part des poids gardés à chaque position (orange = retiré, bleu = gardé), pour une couche
    élaguée (nom ou indice de convolution) : moyenne sur les filtres, ou une ligne par filtre de
    `filters`. lambda_in : positions d'entrée ; lambda_out, alpha : positions de sortie.
    Signaux : une carte p (axe y) x temps (axe x) par ligne. Images : une carte par p.
    """
    rows = list(filters) if filters else [None]
    kept = {f: load_masks(pruning_dir, run, layer, f)[0] for f in rows}
    _, meta, param = load_masks(pruning_dir, run, layer)
    ps = _select_p(kept[rows[0]], p_values)
    pos = "Time step" if meta["dim"] == 1 else None
    if meta["dim"] == 1:
        fig, axes = style.figure(len(rows), 1, squeeze=False, sharex=True)
        axes = list(axes[:, 0])
        for a, f in zip(axes, rows):
            img = np.stack([kept[f][p] for p in ps])
            im = a.imshow(img, cmap=KEPT_CMAP, vmin=0, vmax=1, aspect="auto", interpolation="nearest",
                          origin="lower", extent=[-0.5, img.shape[1] - 0.5, -0.5, len(ps) - 0.5])
            a.set_yticks(range(len(ps)), [f"{p:g}" for p in ps])
            a.set_ylabel(ylabel or ("Pruning ratio p" if f is None else f"Filter {f}\np"))
        axes[-1].set_xlabel(xlabel or ("Output position" if param != "lambda_in" else pos))
    else:
        fig, grid = style.figure(len(rows), len(ps), squeeze=False)
        axes = list(grid.ravel())
        for i, f in enumerate(rows):
            for j, p in enumerate(ps):
                a = grid[i, j]
                im = a.imshow(kept[f][p], cmap=KEPT_CMAP, vmin=0, vmax=1, interpolation="nearest")
                _clean(a)
                if i == len(rows) - 1:
                    a.set_xlabel(f"p = {p:g}")
                if j == 0 and f is not None:
                    a.set_ylabel(f"Filter {f}")
        if xlabel:
            fig.supxlabel(xlabel, fontsize=style.font_size)
    cb = fig.colorbar(im, ax=axes, fraction=0.04 if meta["dim"] == 1 else 0.02, pad=0.02)
    cb.set_label(cbar_label)
    cb.outline.set_linewidth(style.axis_width)
    cb.ax.tick_params(width=style.axis_width)
    return fig


# --- Fraction retirée dans chaque couche (pruning global) ---------------------------------

def layer_fractions(pruning_dir: str, mode: str = "pre"):
    """
    {p: (noms des couches, fractions retirées par run (runs, couches))} depuis la colonne
    pruned_per_layer des results*.csv de scripts/prune.py.
    """
    files = [os.path.join(pruning_dir, "results.csv")] + sorted(
        os.path.join(pruning_dir, f) for f in os.listdir(pruning_dir) if f.startswith("results_part"))
    by_p: Dict[float, Dict[str, Dict[str, float]]] = {}
    for path in files:
        if not os.path.exists(path):
            continue
        for r in _read_csv(path):
            if r["mode"] != mode or not r.get("pruned_per_layer"):
                continue
            fr = {k: float(v) for k, v in (x.rsplit(":", 1) for x in r["pruned_per_layer"].split(";"))}
            by_p.setdefault(float(r["p"]), {})[(r["run"], r.get("repeat", "0"))] = fr
    if not by_p:
        raise ValueError(f"pas de colonne pruned_per_layer dans {pruning_dir} (dossier fait avant "
                         "cette option : relancer scripts/prune.py)")
    out = {}
    for p, runs in by_p.items():
        names = list(next(iter(runs.values())))
        out[p] = (names, np.array([[fr[n] for n in names] for fr in runs.values()]))
    return out


def plot_layers(pruning_dir: str, style: Style, mode: str = "pre", p_values: Optional[Sequence[float]] = None,
                stat: str = "median", band: str = "quantile", labels: Optional[Sequence[str]] = None,
                xlabel: str = "Layer", ylabel: str = "Fraction pruned", ylim=(0, 1.02)):
    """Fraction retirée dans chaque couche, une courbe par p (médiane et bande sur les runs)."""
    data = layer_fractions(pruning_dir, mode)
    ps = _select_p([p for p in data if 0 < p < 1] or list(data), p_values)
    try:
        _, metas = layer_metas(pruning_dir)
        index = {n: m.get("conv_index", n) for n, m in metas.items()}
    except (OSError, KeyError, ValueError):
        index = {}
    fig, ax = style.figure()
    for i, p in enumerate(ps):
        names, y = data[p]
        x = np.arange(len(names))
        center = np.median(y, 0) if stat == "median" else y.mean(0)
        col = style.color(i)
        if len(y) > 1 and band != "none":
            lo, hi = ((np.quantile(y, 0.05, 0), np.quantile(y, 0.95, 0)) if band == "quantile"
                      else (y.mean(0) - y.std(0), y.mean(0) + y.std(0)))
            ax.fill_between(x, lo, hi, color=col, alpha=0.2, lw=0)
        ax.plot(x, center, color=col, marker=style.marker(i), markeredgecolor="white", markeredgewidth=0.4,
                label=labels[i] if labels and i < len(labels) else f"p = {p:g}")
        ax.axhline(p, color=col, lw=0.6, ls=":", zorder=0)   # fraction moyenne visée
    ax.set_xticks(x, [str(index.get(n, n)) for n in names])
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    _limits(ax, None, ylim)
    _legend(ax, style, len(ps))
    return fig


# --- Ce que voit un filtre après le pruning ------------------------------------------------

def layer_input(agent, layer, x: np.ndarray) -> np.ndarray:
    """Entrée de `layer` pour l'exemple x (sans batch) : (H, W, C) ou (T, C)."""
    seen = {}
    call = layer.call

    def hook(X, *a, **kw):
        seen["x"] = X
        return call(X, *a, **kw)

    layer.call = hook
    try:
        agent(x[None], training=False)
    finally:
        try:
            del layer.call
        except AttributeError:
            layer.call = call
    return np.asarray(seen["x"])[0]


def plot_filters(pruning_dir: str, style: Style, run: Optional[str] = None, layer=None,
                 filters: Sequence[int] = (0,), p_values: Optional[Sequence[float]] = None,
                 example: int = 0, channel: Optional[int] = None, cmap: str = "gray"):
    """
    Ce que voit chaque filtre `filters` de la couche `layer` (nom ou indice de convolution) après
    le pruning de lambda_in : l'entrée de la couche pour l'exemple `example` du jeu de test,
    multipliée par le masque du filtre. Une ligne par filtre, une colonne par p (la première :
    entrée sans pruning). Première couche à 1 ou 3 canaux : l'image (un pixel retiré prend la
    couleur moyenne du dataset). Autres couches : moyenne sur les canaux du filtre (ou le canal
    `channel`) de la carte d'activation d'entrée.
    """
    from ..runs import load_run, load_run_data, spectral_layers
    masks, meta, param = load_masks(pruning_dir, run, layer, raw=True)
    if param != "lambda_in":
        raise ValueError(f"figure filters : pour lambda_in seulement (ce dossier élague {param})")
    _, _, run_dir = _pruning_run(pruning_dir, run)
    agent, config = load_run(run_dir)
    _, _, (x_test, _), info = load_run_data(config)
    target = next(l for l in spectral_layers(agent) if l.name == meta["layer"]) \
        if any(l.name == meta["layer"] for l in spectral_layers(agent)) \
        else spectral_layers(agent)[meta["conv_index"]]
    X = layer_input(agent, target, x_test[example])                      # (H, W, C) ou (T, C)
    F, Cg = masks[next(iter(masks))].shape[:2]
    per_group = F // target.groups
    first = meta["conv_index"] == 0 and X.shape[-1] in (1, 3) and Cg == X.shape[-1]
    ps = [0.0] + [p for p in _select_p(masks, p_values) if p > 0]
    mean, std = np.array(info.mean), np.array(info.std)

    def view(f, p):
        g = f // per_group
        xf = X[..., g * Cg:(g + 1) * Cg]
        if p > 0:
            m = masks[p][f].reshape((Cg,) + tuple(meta["padded_grid"]))
            crop = tuple(slice(pad, pad + size) for pad, size in zip(meta["padding"], meta["input_hw"]))
            xf = xf * np.moveaxis(m[(slice(None),) + crop], 0, -1)
        if first:
            return xf * std + mean                                       # image, canaux d'origine
        return xf[..., channel] if channel is not None else xf.mean(-1)

    if meta["dim"] == 1:
        fig, grid = style.figure(len(filters), len(ps), squeeze=False, sharex=True, sharey="row")
        for i, f in enumerate(filters):
            for j, p in enumerate(ps):
                a, v = grid[i, j], view(f, p)
                a.plot(v if v.ndim == 1 else v, lw=0.7, color="black")
                if i == len(filters) - 1:
                    a.set_xlabel("Original" if p == 0 else f"p = {p:g}")
                if j == 0:
                    a.set_ylabel(f"Filter {f}")
        return fig
    fig, grid = style.figure(len(filters), len(ps), squeeze=False,
                             gridspec_kw={"wspace": 0.05, "hspace": 0.08})
    for i, f in enumerate(filters):
        ref = view(f, 0.0)
        lo, hi = float(ref.min()), float(ref.max())
        if first and lo >= 0 and hi <= 1:
            lo, hi = 0.0, 1.0
        for j, p in enumerate(ps):
            a = grid[i, j]
            img = np.clip((view(f, p) - lo) / (hi - lo + 1e-12), 0, 1)
            if img.ndim == 3:
                a.imshow(img[..., 0] if img.shape[-1] == 1 else img,
                         cmap="gray" if img.shape[-1] == 1 else None, vmin=0, vmax=1, interpolation="nearest")
            else:
                a.imshow(img, cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
            _clean(a)
            if i == len(filters) - 1:
                a.set_xlabel("Original" if p == 0 else f"p = {p:g}")
            if j == 0:
                a.set_ylabel(f"Filter {f}")
    return fig
