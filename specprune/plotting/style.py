"""Style des figures (Nature Communications) et enregistrement."""
import csv
import os
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional


import matplotlib

# Hors notebook (scripts), les figures sont seulement enregistrées : backend sans affichage,
# qui ne dépend pas d'un serveur graphique (sous WSL, DISPLAY peut être défini sans écran).
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from ..utils.log import get_logger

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
