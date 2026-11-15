"""
Pruning des poids spectraux (lambda_in, lambda_out, alpha) des couches SpecCnn1D / SpecCnn2D.

Pruning d'ordre p : dans chaque groupe de valeurs |w|, on calcule le percentile d'ordre p et on met
à zéro ce qui est en deçà. p est une fraction : 0 = rien, 1 = tout.

    from specprune.prune import prune_spectral, freeze_spectral
    report = prune_spectral(agent, p=0.5, method="element")   # lambda_in des couches entraînées
    freeze_spectral(agent, train="phi")                         # post-training : seuls les phi bougent

Méthodes (lambda_in a la forme (F filtres, C canaux, L positions)) :
    gradient  filtre par filtre : percentile sur tous les |w| du filtre (tous canaux et positions) ;
              chaque poids est retiré séparément, un pixel peut garder une partie de ses canaux
              (le masque montre une dégradation progressive)
    element   filtre par filtre : score d'un pixel = somme sur les canaux des |w| ; percentile sur
              ces scores ; un pixel en deçà est retiré pour tous ses canaux (RGB nul), pour ce filtre
    mixte     comme element, mais sur tous les filtres : score d'un pixel = somme sur les filtres et
              les canaux des |w| ; un pixel en deçà est retiré pour tous les filtres et canaux
Portée (scope) : "layer" (défaut), chaque couche est traitée séparément et perd une fraction p ;
"global", un seul seuil pour toutes les couches visées (global_masks), qui perdent plus ou moins.
Les positions de padding de lambda_in (qui multiplient toujours des zéros) sont exclues du calcul
et laissées telles quelles, sauf include_padding=True.

Poids élagués (param) et effet d'une valeur mise à zéro, dans W = alpha * phi * (lambda_in - lambda_out) :
    lambda_in   (F, C, L entrées)  l'entrée à cette position est retirée du filtre
    alpha       (F, C, O sorties)  la contribution du canal à cette sortie est retirée
    lambda_out  (F, C, O sorties)  la modulation de sortie est retirée : le noyau redevient
                                   phi * lambda_in à cette sortie (0 est la valeur neutre)
Pour alpha et lambda_out, les « positions » sont les positions de sortie (toutes classées).

Critère : "percentile" (défaut) met à zéro les scores < percentile d'ordre p (à p = 1, tout est
retiré) ; "rank" retire exactement round(p * n) scores, les plus petits (identique sauf ex aequo).
"""
from dataclasses import dataclass, field
import weakref
from typing import Dict, List, Optional, Sequence, Union

import keras
import numpy as np

from .layers import SpecCnn1D, SpecCnn2D

from .runs import spectral_layers, valid_positions
from .log import get_logger

log = get_logger(__name__)

PARAMS = ("lambda_in", "lambda_out", "alpha")
METHODS = ("gradient", "element", "mixte")
CRITERIA = ("percentile", "rank")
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


def _drop(scores: np.ndarray, p: float, criterion: str) -> np.ndarray:
    """Scores (1D) à retirer pour l'ordre p : en deçà du percentile d'ordre p, ou les round(p*n) plus petits."""
    if p >= 1.0:
        return np.ones(scores.size, bool)
    if criterion == "rank":
        drop = np.zeros(scores.size, bool)
        drop[np.argsort(scores, kind="stable")[:int(round(p * scores.size))]] = True
        return drop
    return scores < np.percentile(scores, 100.0 * p)


def layer_mask(w: np.ndarray, valid: np.ndarray, p: float, method: str, criterion: str) -> np.ndarray:
    """
    Masque gardé (True = conservé) d'une couche, de la forme de w (F, C, L).

    Fonction publique : pruning.py et paper_results.py calculent leurs masques avec elle, ce qui
    garantit que les figures et la table montrent exactement les masques évalués.
    valid : positions classées (False = padding, laissé tel quel).
    """
    a, keep = np.abs(w), np.ones(w.shape, bool)
    if method == "mixte":
        ok = valid[0, 0]
        pix = np.ones(ok.shape, bool)
        pix[ok] = ~_drop(a.sum(axis=(0, 1))[ok], p, criterion)
        return np.broadcast_to(pix, w.shape).copy()
    for f in range(w.shape[0]):
        if method == "gradient":
            keep[f][valid[f]] = ~_drop(a[f][valid[f]], p, criterion)
        else:  # element : pixels du filtre f, tous canaux ensemble
            ok = valid[f, 0]
            pix = np.ones(ok.shape, bool)
            pix[ok] = ~_drop(a[f].sum(axis=0)[ok], p, criterion)
            keep[f] = pix[None]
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
    scores, oks = [], []
    for w, valid in items:
        a = np.abs(w)
        if method == "gradient":
            s, ok = a, valid
        elif method == "element":
            s, ok = a.mean(axis=1), valid[:, 0]
        else:
            s, ok = a.mean(axis=(0, 1)), valid[0, 0]
        scores.append(s); oks.append(ok)
    drop = _drop(np.concatenate([s[ok] for s, ok in zip(scores, oks)]), p, criterion)
    masks, start = [], 0
    for (w, _), s, ok in zip(items, scores, oks):
        keep = np.ones(s.shape, bool)
        n = int(ok.sum())
        keep[ok] = ~drop[start:start + n]
        start += n
        if method == "element":
            keep = keep[:, None, :]
        masks.append(np.broadcast_to(keep, w.shape).copy())
    return masks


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
    if method not in METHODS:
        raise ValueError(f"method doit être parmi {METHODS}, reçu '{method}'")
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
                         "(pruning.py le fait avec --layers autre que trained).")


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


# --- Valeurs spectrales : lire, réassigner, figer ------------------------------------

def get_spectral_values(agent, param: str = "lambda_in", layers: LayerSpec = "*") -> Dict[str, np.ndarray]:
    """Copie des valeurs d'un poids spectral {nom de couche: tableau}."""
    return {l.name: _weight(l, param).numpy().copy() for l in select_layers(agent, layers, param)}


def assign_spectral_weights(agent, weights: Dict[str, np.ndarray], param: str = "lambda_in",
                            verbose: bool = True) -> int:
    """
    Assigne des valeurs calculées ailleurs {nom de couche: tableau} (ex. median_lambda_in de
    specprune.runs, pour partir de la médiane de plusieurs runs). Les noms inconnus sont ignorés.
    Renvoie le nombre de couches modifiées.
    """
    n = 0
    for layer in spectral_layers(agent):
        if layer.name not in weights:
            continue
        _check_writable(layer)
        var, arr = _weight(layer, param), np.asarray(weights[layer.name], np.float32)
        if arr.shape != tuple(var.shape):
            raise ValueError(f"{layer.name}.{param} : forme {arr.shape} au lieu de {tuple(var.shape)}")
        var.assign(arr)
        n += 1
        if verbose:
            log.info(f"  {layer.name}.{param} {arr.shape} assigné")
    if verbose and n == 0:
        log.info("  Aucune couche assignée : vérifier les noms de couches.")
    return n


# Keras 2 : ordre des listes de poids de chaque couche avant freeze_spectral (save_weights les lit)
_ORDER_BEFORE_FREEZE = weakref.WeakKeyDictionary()


def _weight_lists(agent):
    """Couches Keras 2 (listes _trainable_weights) ; vide sous Keras 3."""
    return [l for l in agent._backbone.layers if hasattr(l, "_trainable_weights")]


def _order(layers):
    return [(l, list(l._trainable_weights), list(l._non_trainable_weights)) for l in layers]


def _put_order(state):
    for l, tw, ntw in state:
        for lst, values in ((l._trainable_weights, tw), (l._non_trainable_weights, ntw)):
            del lst[:]
            lst.extend(values)


def save_weights(agent, path: str) -> None:
    """
    agent.save_weights, avec l'ordre des poids d'avant freeze_spectral : sous Keras 2, les poids
    sont enregistrés dans l'ordre des listes de chaque couche, que freeze_spectral change ; le
    fichier se relit alors avec load_run comme un run ordinaire.
    """
    before = _ORDER_BEFORE_FREEZE.get(agent)
    if not before:
        agent.save_weights(path)
        return
    frozen = _order([l for l, _, _ in before])
    _put_order(before)
    try:
        agent.save_weights(path)
    finally:
        _put_order(frozen)


def set_trainable(layer, var, trainable: bool) -> None:
    """
    Rend une variable d'une couche entraînable ou non.

    Keras 3 (TensorFlow >= 2.16) : attribut trainable de la variable. Keras 2 (TensorFlow 2.15,
    module de Lyra) : une variable tf.Variable ne change pas d'état ; on la déplace entre les
    listes de poids entraînables et figés de sa couche, ce que lisent fit() et l'optimiseur.
    """
    try:
        var.trainable = trainable
        return
    except AttributeError:
        pass
    src, dst = ((layer._non_trainable_weights, layer._trainable_weights) if trainable
                else (layer._trainable_weights, layer._non_trainable_weights))
    for i, v in enumerate(src):
        if v is var:
            del src[i]
            dst.append(var)
            return
    if not any(v is var for v in dst):
        raise ValueError(f"{var.name} n'appartient pas à la couche {layer.name}")


def freeze_spectral(agent, train: str = "phi") -> Dict[str, int]:
    """
    Fige lambda_in, lambda_out et alpha de toutes les couches spectrales (post-training).

    train : "phi"           seuls les filtres phi sont entraînés (gamma/beta des BatchNorm et tête
                            figés ; les BatchNorm normalisent avec les statistiques du batch)
            "non_spectral"  phi + BatchNorm + tête Dense ; seuls les poids spectraux sont figés
    Les filtres phi sont rendus entraînables même s'ils étaient figés pendant l'entraînement.
    À appeler avant compile(). Renvoie le nombre de paramètres entraînables / figés.
    """
    if train not in ("phi", "non_spectral"):
        raise ValueError(f"train doit être 'phi' ou 'non_spectral', reçu '{train}'")
    spec = spectral_layers(agent)
    if agent not in _ORDER_BEFORE_FREEZE:
        _ORDER_BEFORE_FREEZE[agent] = _order(_weight_lists(agent))
    if train == "phi":
        # Dense, etc. : figés. BatchNorm : gamma et beta figés, mais la couche reste en mode
        # entraînement (normalisation par les statistiques du batch, moyennes mobiles mises à
        # jour). Une BatchNorm entièrement figée (layer.trainable = False) normalise avec ses
        # statistiques d'origine : quand les phi changent, les activations ne sont plus
        # renormalisées et le réentraînement diverge (perte nan, précision au hasard).
        for layer in agent._backbone.layers:
            if isinstance(layer, (SpecCnn1D, SpecCnn2D)) or not layer.weights:
                continue
            if isinstance(layer, keras.layers.BatchNormalization):
                for var in (layer.gamma, layer.beta):
                    if var is not None:
                        set_trainable(layer, var, False)
            else:
                layer.trainable = False
        for layer in (agent._logits,):
            layer.trainable = False
    for layer in spec:
        set_trainable(layer, layer.phi_weights, True)
        for name in PARAMS:
            set_trainable(layer, getattr(layer, name), False)
        if layer.use_bias and train == "phi":
            set_trainable(layer, layer.bias, False)
    trainable = int(sum(np.prod(v.shape) for v in agent.trainable_variables))
    frozen = int(sum(np.prod(v.shape) for v in agent.non_trainable_variables))
    return {"trainable": trainable, "frozen": frozen}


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
