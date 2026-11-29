"""
Masques de pruning d'un modèle : choix des couches, calcul (compute_masks, masks_for), application
(apply_masks, prune_spectral) et évaluation directe (pré-training).
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Union

import numpy as np

from ..runs import spectral_layers, valid_positions
from .methods import CRITERIA, get_method, global_masks, layer_mask, random_scores

PARAMS = ("lambda_in", "lambda_out", "alpha")
SCOPES = ("layer", "global")
LayerSpec = Union[str, int, Sequence[Union[str, int]]]


# --- Choix des couches ----------------------------------------------------------------

def _parse_indices(spec: str, n: int) -> List[int]:
    """'0', '1-5', '*', '0,3,5-7' -> indices de convolution (même syntaxe que spectral_config)."""
    out: List[int] = []
    for part in str(spec).split(","):
        part = part.strip()
        if part == "*":
            out += list(range(n))
        elif "-" in part:
            lo, hi = part.split("-")
            out += list(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    bad = [i for i in out if not 0 <= i < n]
    if bad:
        raise ValueError(f"indices de convolution hors limites {bad} (le modèle en a {n} : 0 à {n - 1})")
    return sorted(set(out))


def select_layers(agent, layers: LayerSpec = "trained", param: str = "lambda_in") -> list:
    """
    Couches spectrales visées.

    layers : "trained"  couches où `param` est entraîné (défaut : les autres ont des valeurs
                        constantes, 1 ou 0, qu'un classement par magnitude ne départage pas)
             "*", "0", "1-5", "0,3,5-7"   indices de convolution (comme dans spectral_config.json)
             int, nom de couche, ou liste d'indices / de noms
    """
    spec = spectral_layers(agent)
    if isinstance(layers, str) and layers == "trained":
        chosen = [l for l in spec if getattr(l, f"trainable_{param}")]
        if not chosen:
            raise ValueError(f"Aucune couche n'entraîne {param} dans ce modèle : préciser les couches "
                             "(ex. layers='0').")
        return chosen
    items = [layers] if isinstance(layers, (str, int)) else list(layers)
    by_name = {l.name: l for l in spec}
    chosen = []
    for item in items:
        if isinstance(item, str) and item in by_name:
            chosen.append(by_name[item])
        else:
            chosen += [spec[i] for i in _parse_indices(item, len(spec))]
    return list(dict.fromkeys(chosen))  # sans doublons, dans l'ordre


def _weight(layer, param: str):
    if param not in PARAMS:
        raise ValueError(f"param doit être parmi {PARAMS}, reçu '{param}'")
    return getattr(layer, param)


# --- Pruning --------------------------------------------------------------------------

@dataclass
class PruneReport:
    """Résultat d'un pruning : masques gardés (True = conservé) et comptes."""
    p: float
    param: str
    method: str
    criterion: str
    masks: Dict[str, np.ndarray] = field(default_factory=dict)   # nom de couche -> masque (forme du poids)
    pruned: int = 0          # poids mis à zéro (positions de padding exclues)
    total: int = 0           # poids classés
    counts: Dict[str, tuple] = field(default_factory=dict)       # nom de couche -> (retirés, classés)

    @property
    def fraction(self) -> float:
        return self.pruned / self.total if self.total else 0.0

    def per_layer(self) -> Dict[str, float]:
        """Fraction retirée dans chaque couche (positions de padding exclues)."""
        return {name: pruned / total if total else 0.0 for name, (pruned, total) in self.counts.items()}


def compute_masks(agent, p: float, layers: LayerSpec = "trained", param: str = "lambda_in",
                  method: str = "element", criterion: str = "percentile",
                  include_padding: bool = False,
                  values: Optional[Dict[str, np.ndarray]] = None,
                  scope: str = "layer", allow_frozen: bool = False) -> PruneReport:
    """
    Calcule les masques du pruning d'ordre p sans modifier le modèle.

    values : valeurs à classer {nom de couche: poids} ; défaut = poids actuels du modèle
             (permet de classer des valeurs d'origine après un premier pruning, ou une médiane).
    scope  : "layer" (défaut) chaque couche est élaguée de p séparément ; "global" un seul seuil
             pour toutes les couches visées (global_masks).
    allow_frozen : scope="global" refuse par défaut des couches où `param` n'est pas entraîné :
             leurs valeurs constantes (1 pour lambda_in et alpha, 0 pour lambda_out) ne sont pas
             des scores, et le seuil commun viderait les couches entraînées (les |w| poussés vers 0
             par la L1 passent tous sous le seuil) sans rien retirer des couches figées.
    """
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"p doit être une fraction dans [0, 1], reçu {p}")
    get_method(method)
    if criterion not in CRITERIA:
        raise ValueError(f"criterion doit être parmi {CRITERIA}, reçu '{criterion}'")
    if scope not in SCOPES:
        raise ValueError(f"scope doit être parmi {SCOPES}, reçu '{scope}'")

    report = PruneReport(p=p, param=param, method=method, criterion=criterion)
    chosen, items = select_layers(agent, layers, param), []
    if scope == "global" and not allow_frozen:
        frozen = [l.name for l in chosen if not getattr(l, f"trainable_{param}")]
        if frozen:
            index = {l.name: i for i, l in enumerate(spectral_layers(agent))}
            raise ValueError(
                f"pruning global : {param} n'est pas entraîné dans les couches "
                f"{[index[n] for n in frozen]} ({', '.join(frozen)}). Leurs valeurs constantes ne sont "
                "pas des scores : le seuil commun retirerait d'abord tout ce qui est entraîné. "
                "Utiliser --layers trained, ou --allow_frozen pour passer outre.")
    for layer in chosen:
        w = values[layer.name] if values is not None else _weight(layer, param).numpy()
        if w.ndim != 3:  # sans structure (filtre, canal, position) : une ligne par filtre
            w = w.reshape(w.shape[0] if w.ndim else 1, 1, -1)
        # lambda_in : positions de padding exclues ; lambda_out, alpha : positions de sortie, toutes
        valid = (valid_positions(layer) if param == "lambda_in" and not include_padding
                 else np.ones(w.shape, bool))
        items.append((w, valid))
    masks = (global_masks(items, p, method, criterion) if scope == "global"
             else [layer_mask(w, valid, p, method, criterion) for w, valid in items])
    for layer, (w, valid), mask in zip(chosen, items, masks):
        shape = tuple(_weight(layer, param).shape)
        report.masks[layer.name] = mask.reshape(shape)
        n_total, n_pruned = int(valid.sum()), int((~mask & valid).sum())
        report.counts[layer.name] = (n_pruned, n_total)
        report.total += n_total
        report.pruned += n_pruned
    return report


def _check_writable(layer) -> None:
    """Une couche calculée comme une convolution classique ne verrait pas des lambda modifiés."""
    if getattr(layer, "classic", False):
        raise ValueError(f"{layer.name} : lambda figés à (1, 0, 1), calculée comme une convolution "
                         "classique ; pour modifier ses poids spectraux, appeler "
                         "specprune.layers.set_fast_path(False) avant de construire le modèle "
                         "(scripts/prune.py le fait avec --layers autre que trained).")


def apply_masks(agent, masks: Dict[str, np.ndarray], param: str = "lambda_in",
                values: Optional[Dict[str, np.ndarray]] = None) -> None:
    """Met à zéro les poids hors masque (sur `values` si donné, sinon sur les poids actuels)."""
    by_name = {l.name: l for l in spectral_layers(agent)}
    for name, mask in masks.items():
        _check_writable(by_name[name])
        var = _weight(by_name[name], param)
        w = values[name] if values is not None else var.numpy()
        var.assign(np.where(mask, w, 0.0).astype(np.float32))


def prune_spectral(agent, p: float, layers: LayerSpec = "trained", param: str = "lambda_in",
                   method: str = "element", criterion: str = "percentile",
                   include_padding: bool = False) -> PruneReport:
    """Pruning d'ordre p appliqué au modèle (en place). Renvoie les masques et les comptes."""
    report = compute_masks(agent, p, layers, param, method, criterion, include_padding)
    apply_masks(agent, report.masks, param)
    return report


# --- Valeurs spectrales ----------------------------------------------------------------

def get_spectral_values(agent, param: str = "lambda_in", layers: LayerSpec = "*") -> Dict[str, np.ndarray]:
    """Copie des valeurs d'un poids spectral {nom de couche: tableau}."""
    return {l.name: _weight(l, param).numpy().copy() for l in select_layers(agent, layers, param)}



# --- Pré-training : pruning puis prédiction directe ----------------------------------

def masks_for(agent, p_values: Sequence[float], layers: LayerSpec = "trained",
              param: str = "lambda_in", method: str = "element", criterion: str = "percentile",
              include_padding: bool = False, random_seed: Optional[int] = None,
              scope: str = "layer", allow_frozen: bool = False):
    """
    Valeurs d'origine des couches visées et masques de chaque p, classés sur ces valeurs.

    random_seed : masque de contrôle ; les masques sont classés sur des scores aléatoires
                  (random_scores) au lieu des |w|, et appliqués aux mêmes valeurs d'origine.

    Returns:
        (original, reports) : {nom de couche: valeurs}, {p: PruneReport}
    """
    names = [l.name for l in select_layers(agent, layers, param)]
    original = get_spectral_values(agent, param, names)
    ranked = original if random_seed is None else random_scores(original, random_seed)
    reports = {p: compute_masks(agent, p, names, param, method, criterion, include_padding,
                                values=ranked, scope=scope, allow_frozen=allow_frozen) for p in p_values}
    return original, reports


def evaluate_pruned(agent, report: PruneReport, original: Dict[str, np.ndarray], test_ds):
    """
    Pré-training : applique les masques de `report` aux valeurs d'origine puis évalue le modèle
    (compilé) sur test_ds. Renvoie (précision, perte). Le modèle reste élagué : rappeler avec
    un autre report, ou assign_spectral_weights(agent, original) pour revenir au modèle entraîné.
    """
    apply_masks(agent, report.masks, report.param, values=original)
    loss, acc = agent.evaluate(test_ds, verbose=0)
    return float(acc), float(loss)
