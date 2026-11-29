"""
Figures de publication (style Nature Communications) à partir des résultats enregistrés.

Les scripts enregistrent toutes les données (results.csv, summary.csv, history.csv, masks/*.npz) ;
les figures se font ensuite, à part, avec ce module ou avec scripts/plot.py en ligne de commande.

Style : pas de titre, seulement les noms des axes (en anglais) ; police sans empattement de 7 pt ;
traits fins ; axes haut et droit retirés ; largeur d'une colonne Nature (89 mm) ou de deux
(183 mm) ; export vectoriel (PDF, SVG, polices incorporées) et PNG 600 dpi.
Couleurs : orange, bleu, puis vert (palette Okabe-Ito, lisible par les daltoniens).

    from specprune.plotting import Style, plot_pruning, save
    style = Style(width_mm=89)
    fig = plot_pruning(["runs_pruning/mnist1d_spectral_resnet20_both_20261102_093000"], style)
    save(fig, "figures/accuracy_vs_p", style)
"""
from .style import Style, save, _legend, _limits, _read_csv  # noqa: F401
from .curves import pruning_curves, default_label, plot_pruning, _metric_labels, _aggregate, plot_history, METRIC_LABELS  # noqa: F401
from .masks import kept_fraction, _pruning_run, layer_metas, _pick_layer, load_masks, _select_p, _clean, plot_masks, layer_fractions, plot_layers, layer_input, plot_filters, KEPT_CMAP  # noqa: F401
from .style import COLORS, MARKERS, MM, MODE_LABELS  # noqa: F401
