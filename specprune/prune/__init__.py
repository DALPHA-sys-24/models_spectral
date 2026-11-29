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
from .config import DEFAULT_P, PRUNE_MODES, PruneConfig
from .freeze import assign_spectral_weights, freeze_spectral
from .masks import (PARAMS, SCOPES, LayerSpec, PruneReport, apply_masks, compute_masks, evaluate_pruned,
                    get_spectral_values, masks_for, prune_spectral, select_layers)
from .methods import (CRITERIA, METHODS, Method, _drop, _layer_mask, get_method, global_masks,  # noqa: F401
                      layer_mask, method_names, random_scores, register_method)
from ..utils.compat import save_weights, set_trainable

__all__ = ["DEFAULT_P", "PRUNE_MODES", "PruneConfig", "assign_spectral_weights", "freeze_spectral",
           "get_spectral_values", "PARAMS", "SCOPES", "LayerSpec", "PruneReport", "apply_masks",
           "compute_masks", "evaluate_pruned", "masks_for", "prune_spectral", "select_layers", "CRITERIA",
           "METHODS", "Method", "get_method", "global_masks", "layer_mask", "method_names", "random_scores",
           "register_method", "save_weights", "set_trainable"]
