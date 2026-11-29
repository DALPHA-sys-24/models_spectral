"""
Valeurs spectrales : lire, réassigner, figer (post-training : seuls les phi sont réentraînés).
"""
from typing import Dict

import keras
import numpy as np

from ..layers import SpecCnn1D, SpecCnn2D
from ..runs import spectral_layers
from ..utils.compat import remember_weight_order, set_trainable
from ..utils.log import get_logger
from .masks import PARAMS, _check_writable, _weight, get_spectral_values  # noqa: F401 (réexporté)

log = get_logger(__name__)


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
    remember_weight_order(agent)   # Keras 2 : pour save_weights (compat.py)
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
