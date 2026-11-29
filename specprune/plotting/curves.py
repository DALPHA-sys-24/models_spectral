"""Courbes : précision selon p (scripts/prune.py) et entraînement (history.csv)."""
import json
import os
from typing import Dict, List, Optional, Sequence

import numpy as np

from matplotlib.ticker import MaxNLocator
from .style import MODE_LABELS, Style, _legend, _limits, _read_csv
from ..utils.log import get_logger

log = get_logger(__name__)


# --- Précision selon p (scripts/prune.py) -----------------------------------------------------

def pruning_curves(pruning_dirs: Sequence[str], modes: Sequence[str] = ("pre", "post")) -> List[Dict]:
    """
    Courbes d'un ou plusieurs dossiers de scripts/prune.py (summary.csv) : une par (dossier, mode).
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
