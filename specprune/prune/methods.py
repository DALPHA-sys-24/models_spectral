"""
Méthodes de pruning : registre et calcul des masques d'une couche (layer_mask) ou de plusieurs
couches avec un seuil commun (global_masks). Aucune dépendance à Keras : tableaux numpy seulement.

Une méthode se décrit par sa structure (Method) : axes de w (F filtres, C canaux, L positions)
réunis en un score, et seuil par filtre ou par couche. Ajouter une méthode :

    from specprune.prune import register_method
    register_method("canal", axes=(0,), per_filter=False, doc="(canal, pixel) commun aux filtres")
"""
from dataclasses import dataclass
from typing import Callable, Dict, List

import numpy as np

CRITERIA = ("percentile", "rank")


def _drop(scores: np.ndarray, p: float, criterion: str) -> np.ndarray:
    """Scores (1D) à retirer pour l'ordre p : en deçà du percentile d'ordre p, ou les round(p*n) plus petits."""
    if p >= 1.0:
        return np.ones(scores.size, bool)
    if criterion == "rank":
        drop = np.zeros(scores.size, bool)
        drop[np.argsort(scores, kind="stable")[:int(round(p * scores.size))]] = True
        return drop
    return scores < np.percentile(scores, 100.0 * p)


# --- Registre des méthodes ----------------------------------------------------------------

@dataclass(frozen=True)
class Method:
    """
    Méthode de pruning, décrite par sa structure et non par du code propre à chaque cas.

    axes       axes de w (F, C, L) réunis en un score : () poids par poids, (1,) canaux d'un
               pixel, (0, 1) filtres et canaux d'un pixel. Le masque est ensuite étendu à ces axes.
    per_filter scope="layer" : un seuil par filtre (True) ou un seul pour la couche (False).
    score      transformation des valeurs avant agrégation (défaut : |w|).
    Agrégation : somme par couche, moyenne en global (couches de tailles différentes comparables ;
    par couche, somme et moyenne donnent le même classement).
    """
    name: str
    axes: tuple
    per_filter: bool
    doc: str = ""
    score: Callable[[np.ndarray], np.ndarray] = np.abs

    def scores(self, a: np.ndarray, valid: np.ndarray, reduce) -> tuple:
        """(scores, positions classées) d'un bloc (f, C, L) de scores élémentaires."""
        if not self.axes:
            return a, valid
        first = tuple(0 if i in self.axes else slice(None) for i in range(a.ndim))
        return reduce(a, axis=self.axes), valid[first]

    def expand(self, keep: np.ndarray, shape) -> np.ndarray:
        """Masque des scores étendu à la forme des poids."""
        return np.broadcast_to(np.expand_dims(keep, self.axes) if self.axes else keep, shape)


_METHODS: Dict[str, Method] = {}


def register_method(name: str, axes: tuple, per_filter: bool, doc: str = "",
                    score: Callable[[np.ndarray], np.ndarray] = np.abs) -> Method:
    """Ajoute une méthode (utilisable ensuite par compute_masks, scripts/prune.py --method, etc.)."""
    if not set(axes) <= {0, 1}:
        raise ValueError(f"axes doit être pris parmi (0, 1) (filtres, canaux), reçu {axes}")
    _METHODS[name] = Method(name, tuple(axes), per_filter, doc, score)
    return _METHODS[name]


def get_method(name: str) -> Method:
    if name not in _METHODS:
        raise ValueError(f"method doit être parmi {tuple(_METHODS)}, reçu '{name}'")
    return _METHODS[name]


def method_names() -> tuple:
    """Noms des méthodes enregistrées."""
    return tuple(_METHODS)


register_method("gradient", (), True, "poids par poids, seuil par filtre")
register_method("element", (1,), True, "pixel d'un filtre (canaux réunis), seuil par filtre")
register_method("mixte", (0, 1), False, "pixel commun à tous les filtres, seuil par couche")
METHODS = method_names()   # méthodes de base (choix des options en ligne de commande)


def _keep(s: np.ndarray, ok: np.ndarray, drop: np.ndarray) -> np.ndarray:
    keep = np.ones(s.shape, bool)
    keep[ok] = ~drop
    return keep


def layer_mask(w: np.ndarray, valid: np.ndarray, p: float, method: str, criterion: str) -> np.ndarray:
    """
    Masque gardé (True = conservé) d'une couche, de la forme de w (F, C, L).

    Fonction publique : scripts/prune.py et scripts/paper.py calculent leurs masques avec elle, ce qui
    garantit que les figures et la table montrent exactement les masques évalués.
    valid : positions classées (False = padding, laissé tel quel).
    """
    m = get_method(method)
    a, keep = m.score(w), np.ones(w.shape, bool)
    groups = [slice(f, f + 1) for f in range(w.shape[0])] if m.per_filter else [slice(None)]
    for g in groups:
        s, ok = m.scores(a[g], valid[g], np.sum)
        keep[g] = m.expand(_keep(s, ok, _drop(s[ok], p, criterion)), a[g].shape)
    return keep


_layer_mask = layer_mask   # ancien nom (scripts et notebooks existants)


def random_scores(values: Dict[str, np.ndarray], seed: int) -> Dict[str, np.ndarray]:
    """
    Scores aléatoires (loi uniforme) de la forme des poids, pour le masque de contrôle : classés à
    la place des |w| avec la même méthode, ils retirent le même nombre de poids ou de pixels, avec
    la même structure, mais choisis au hasard. Mêmes scores pour tous les p (masques emboîtés).
    """
    rng = np.random.default_rng(seed)
    return {name: rng.random(np.shape(w)) for name, w in values.items()}


def global_masks(items, p: float, method: str, criterion: str) -> List[np.ndarray]:
    """
    Pruning global : un seul seuil pour toutes les couches de `items` [(w, valid), ...].

    Même structure que par couche, mais tous les scores sont classés ensemble, sans seuil par
    filtre ni par couche (même avec une seule couche, gradient et element diffèrent donc de
    scope="layer", où chaque filtre perd p de ses poids) :
        gradient  chaque poids (filtre, canal, position) de chaque couche
        element   chaque (filtre, position) de chaque couche ; score = moyenne des |w| sur les canaux
        mixte     chaque position de chaque couche ; score = moyenne des |w| sur filtres et canaux
    Moyennes et non sommes : des couches de tailles différentes restent comparables (par couche,
    moyenne et somme donnent le même classement). Une couche peut donc perdre plus ou moins que p.
    """
    m = get_method(method)
    blocks = [m.scores(m.score(w), valid, np.mean) for w, valid in items]
    drop = _drop(np.concatenate([s[ok] for s, ok in blocks]), p, criterion)
    masks, start = [], 0
    for (w, _), (s, ok) in zip(items, blocks):
        n = int(ok.sum())
        masks.append(m.expand(_keep(s, ok, drop[start:start + n]), w.shape).copy())
        start += n
    return masks
