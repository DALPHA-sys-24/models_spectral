"""
Figures de publication (style Nature Communications) à partir des résultats enregistrés.

Les scripts enregistrent toutes les données (results.csv, summary.csv, history.csv, masks/*.npz) ;
les figures se font ensuite, à part, avec ce module ou avec plot_results.py en ligne de commande.

Style : pas de titre, seulement les noms des axes (en anglais) ; police sans empattement de 7 pt ;
traits fins ; axes haut et droit retirés ; largeur d'une colonne Nature (89 mm) ou de deux
(183 mm) ; export vectoriel (PDF, SVG, polices incorporées) et PNG 600 dpi.
Couleurs : orange, bleu, puis vert (palette Okabe-Ito, lisible par les daltoniens).

    from specprune.plotting import Style, plot_pruning, save
    style = Style(width_mm=89)
    fig = plot_pruning(["runs_pruning/mnist1d_spectral_resnet20_both_20261102_093000"], style)
    save(fig, "figures/accuracy_vs_p", style)
"""
import csv
import json
import os
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

import matplotlib

# Hors notebook (scripts), les figures sont seulement enregistrées : backend sans affichage,
# qui ne dépend pas d'un serveur graphique (sous WSL, DISPLAY peut être défini sans écran).
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
from .log import get_logger

log = get_logger(__name__)

MM = 1 / 25.4                                      # mm -> pouces
COLORS = ["#E07B00", "#0072B2", "#009E73"]         # orange, bleu, vert
MARKERS = ["o", "s", "^", "D", "v"]
MODE_LABELS = {"pre": "Pre-training", "post": "Post-training"}


@dataclass
class Style:
    """Réglages communs à toutes les figures (tous modifiables en ligne de commande)."""
    width_mm: float = 89.0           # 89 = une colonne, 183 = deux colonnes
    height_mm: float = 60.0
    font: str = "Arial"              # repli : Helvetica, Liberation Sans, DejaVu Sans
    font_size: float = 7.0           # texte ; graduations et légende 1 pt plus petites
    line_width: float = 1.2
    marker_size: float = 3.5
    axis_width: float = 0.6
    colors: List[str] = field(default_factory=lambda: list(COLORS))
    markers: bool = True
    grid: bool = False
    legend: str = "best"             # position matplotlib, ou "none"
    formats: List[str] = field(default_factory=lambda: ["pdf", "png"])
    dpi: int = 600

    def apply(self) -> None:
        plt.rcParams.update({
            "font.family": "sans-serif",
            "font.sans-serif": [self.font, "Helvetica", "Liberation Sans", "DejaVu Sans"],
            "font.size": self.font_size, "axes.labelsize": self.font_size,
            "xtick.labelsize": self.font_size - 1, "ytick.labelsize": self.font_size - 1,
            "legend.fontsize": self.font_size - 1, "legend.frameon": False,
            "axes.linewidth": self.axis_width, "axes.spines.top": False, "axes.spines.right": False,
            "xtick.major.width": self.axis_width, "ytick.major.width": self.axis_width,
            "xtick.major.size": 3, "ytick.major.size": 3,
            "xtick.direction": "out", "ytick.direction": "out",
            "axes.grid": self.grid, "grid.linewidth": 0.4, "grid.color": "#d9d9d9",
            "lines.linewidth": self.line_width, "lines.markersize": self.marker_size,
            "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
            "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        })

    def figure(self, nrows: int = 1, ncols: int = 1, **kw):
        self.apply()
        return plt.subplots(nrows, ncols, figsize=(self.width_mm * MM, self.height_mm * MM), **kw)

    def color(self, i: int) -> str:
        return self.colors[i % len(self.colors)]

    def marker(self, i: int) -> Optional[str]:
        return MARKERS[i % len(MARKERS)] if self.markers else None


def save(fig, path: str, style: Style) -> List[str]:
    """Enregistre la figure dans chaque format (path sans extension). Renvoie les fichiers écrits."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    out = []
    for fmt in style.formats:
        f = f"{path}.{fmt}"
        fig.savefig(f, dpi=style.dpi if fmt in ("png", "jpg", "tif", "tiff") else None)
        out.append(f)
    plt.close(fig)
    return out


def _legend(ax, style: Style, n_series: int) -> None:
    if style.legend != "none" and n_series > 1:
        ax.legend(loc=style.legend, handlelength=1.8)


def _limits(ax, xlim, ylim) -> None:
    if xlim:
        ax.set_xlim(*xlim)
    if ylim:
        ax.set_ylim(*ylim)


def _read_csv(path: str) -> List[Dict[str, str]]:
    with open(path) as f:
        return list(csv.DictReader(f))


# --- Précision selon p (pruning.py) -----------------------------------------------------

def pruning_curves(pruning_dirs: Sequence[str], modes: Sequence[str] = ("pre", "post")) -> List[Dict]:
    """
    Courbes d'un ou plusieurs dossiers de pruning.py (summary.csv) : une par (dossier, mode).
    Chaque courbe : {"dir", "mode", "method", "p", "mean", "median", "q05", "q95", "std", "n"}.
    """
    curves = []
    for d in pruning_dirs:
        rows = _read_csv(os.path.join(d, "summary.csv"))
        with open(os.path.join(d, "config.json")) as f:
            args = json.load(f)["args"]
        for mode in modes:
            r = sorted((x for x in rows if x["mode"] == mode), key=lambda x: float(x["p"]))
            if r:
                curves.append({"dir": d, "mode": mode, "method": args.get("method", ""),
                               "n": max(int(x["n"]) for x in r),
                               **{k: np.array([float(x[k]) for x in r])
                                  for k in ("p", "mean", "median", "q05", "q95", "std")}})
    if not curves:
        raise ValueError(f"aucune courbe des modes {list(modes)} dans {list(pruning_dirs)}")
    return curves


def default_label(curve: Dict, several_dirs: bool) -> str:
    label = MODE_LABELS.get(curve["mode"], curve["mode"])
    return f"{curve['method']}, {label.lower()}" if several_dirs and curve["method"] else label


def plot_pruning(pruning_dirs: Sequence[str], style: Style, modes: Sequence[str] = ("pre", "post"),
                 stat: str = "median", band: str = "quantile", labels: Optional[Sequence[str]] = None,
                 xlabel: str = "Pruning ratio p", ylabel: str = "Accuracy",
                 percent_x: bool = False, xlim=None, ylim=(0, 1.02), chance: Optional[float] = None):
    """
    Précision test selon p. stat : "median" ou "mean" ; band : "quantile" (5 %-95 %), "std" ou
    "none" (la bande n'est tracée que s'il y a plusieurs runs ou répétitions).
    chance : niveau du hasard (ex. 0.1 pour 10 classes), en pointillés.
    """
    curves = pruning_curves(pruning_dirs, modes)
    if labels and len(labels) != len(curves):
        raise ValueError(f"{len(labels)} noms pour {len(curves)} courbes "
                         f"({[default_label(c, True) for c in curves]})")
    fig, ax = style.figure()
    scale = 100.0 if percent_x else 1.0
    for i, c in enumerate(curves):
        x, y, col = c["p"] * scale, c[stat], style.color(i)
        if band != "none" and c["n"] > 1:
            lo, hi = (c["q05"], c["q95"]) if band == "quantile" else (c["mean"] - c["std"], c["mean"] + c["std"])
            ax.fill_between(x, lo, hi, color=col, alpha=0.2, lw=0)
        label = labels[i] if labels else default_label(c, len(pruning_dirs) > 1)
        ax.plot(x, y, color=col, marker=style.marker(i), label=label,
                markeredgecolor="white", markeredgewidth=0.4)
    if chance is not None:
        ax.axhline(chance, color="#8c8c8c", lw=0.6, ls="--", zorder=0)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    _limits(ax, xlim, ylim)
    _legend(ax, style, len(curves))
    return fig


# --- Courbes d'entraînement (history.csv) -----------------------------------------------

METRIC_LABELS = {"accuracy": "Train", "val_accuracy": "Validation", "loss": "Train",
                 "val_loss": "Validation"}


def _metric_labels(history_file: str) -> Dict[str, str]:
    """Noms des métriques ; val_* = « Test » si le run n'avait pas de validation (val_split = 0)."""
    labels = dict(METRIC_LABELS)
    config = os.path.join(os.path.dirname(os.path.abspath(history_file)), "config.json")
    if os.path.exists(config):
        with open(config) as f:
            if json.load(f).get("validation_on") == "test":
                labels.update(val_accuracy="Test", val_loss="Test")
    return labels


def _aggregate(curves: List[np.ndarray], stat: str, band: str):
    """Courbes de plusieurs runs (même longueur) -> (centre, bas, haut) ; bande None si band="none"."""
    y = np.stack(curves)
    center = np.median(y, axis=0) if stat == "median" else y.mean(axis=0)
    if band == "quantile":
        return center, np.quantile(y, 0.05, axis=0), np.quantile(y, 0.95, axis=0)
    if band == "std":
        return center, y.mean(axis=0) - y.std(axis=0), y.mean(axis=0) + y.std(axis=0)
    return center, None, None


def plot_history(history_files: Sequence[str], style: Style,
                 metrics: Sequence[str] = ("accuracy", "val_accuracy"),
                 labels: Optional[Sequence[str]] = None, xlabel: str = "Epoch",
                 ylabel: str = "Accuracy", xlim=None, ylim=None, stat: str = "median",
                 band: str = "quantile", individual: bool = False):
    """
    Courbes d'entraînement. Un seul run : une courbe par métrique. Plusieurs runs (ex. plusieurs
    graines) : par défaut une courbe par métrique, médiane (ou moyenne) des runs avec une bande
    5 %-95 % (ou ± écart-type), sur les epochs communes à tous les runs ; individual=True trace
    plutôt une courbe par (run, métrique).
    """
    runs = []
    for path in history_files:
        rows = _read_csv(path)
        runs.append((os.path.basename(os.path.dirname(os.path.abspath(path))), rows))
    metrics = [m for m in metrics if any(rows and m in rows[0] for _, rows in runs)]
    names = _metric_labels(history_files[0])
    if not metrics:
        raise ValueError(f"aucune des métriques demandées dans {list(history_files)}")

    series = []  # (nom par défaut, x, centre, bas, haut)
    if len(runs) == 1 or individual:
        for run, rows in runs:
            for m in metrics:
                if rows and m in rows[0]:
                    name = names.get(m, m) if len(runs) == 1 else f"{run}, {names.get(m, m).lower()}"
                    series.append((name, np.arange(1, len(rows) + 1),
                                   np.array([float(r[m]) for r in rows]), None, None))
    else:
        for m in metrics:
            curves = [np.array([float(r[m]) for r in rows]) for _, rows in runs if rows and m in rows[0]]
            n = min(len(c) for c in curves)
            if any(len(c) != n for c in curves):
                log.info(f"  {m} : runs de longueurs différentes, {n} epochs communes tracées")
            center, lo, hi = _aggregate([c[:n] for c in curves], stat, band)
            series.append((names.get(m, m), np.arange(1, n + 1), center, lo, hi))
    if labels and len(labels) != len(series):
        raise ValueError(f"{len(labels)} noms pour {len(series)} courbes ({[s[0] for s in series]})")

    fig, ax = style.figure()
    for i, (name, x, y, lo, hi) in enumerate(series):
        col = style.color(i)
        if lo is not None:
            ax.fill_between(x, lo, hi, color=col, alpha=0.2, lw=0)
        ax.plot(x, y, color=col, label=labels[i] if labels else name,
                marker=style.marker(i) if len(x) <= 25 else None,
                markeredgecolor="white", markeredgewidth=0.4)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    _limits(ax, xlim, ylim)
    _legend(ax, style, len(series))
    return fig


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
        raise ValueError("grille de sortie inconnue : relancer pruning.py (masks/layers.json)")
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
    pruning.py), ou, pour un ancien dossier, depuis les lambda_in_files du run.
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
    Masques enregistrés par pruning.py pour un run et une couche (nom ou indice de convolution) :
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
    pruned_per_layer des results*.csv de pruning.py.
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
                         "cette option : relancer pruning.py)")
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
    from .runs import load_run, load_run_data, spectral_layers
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
