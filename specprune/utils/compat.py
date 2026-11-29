"""
Compatibilité Keras 2 (TensorFlow 2.15, modules du cluster Lyra).

Tout le code propre à Keras 2 est ici. Sous Keras 3 (TensorFlow >= 2.16), ces fonctions se
réduisent à l'appel direct (var.trainable = ..., agent.save_weights). Le jour où Lyra passe à
TensorFlow >= 2.16 et que 2.15 n'est plus utilisé :
    - set_trainable(layer, var, t)   ->  var.trainable = t
    - save_weights(agent, path)      ->  agent.save_weights(path)
    - remember_weight_order(agent)   ->  à retirer
puis supprimer ce fichier, retirer 2.15 de .github/workflows/tests.yml et de pyproject.toml
(tensorflow>=2.16). Ailleurs, seul cli/train.py garde une ligne pour Keras 2 (dossier backup/
vidé mais pas supprimé en fin d'entraînement), sans effet sous Keras 3.

Pourquoi : sous Keras 2, une tf.Variable ne change pas d'état entraînable ; fit() et l'optimiseur
lisent les listes _trainable_weights / _non_trainable_weights de chaque couche, et save_weights
enregistre les poids dans l'ordre de ces listes. freeze_spectral déplace donc les variables entre
ces listes, et save_weights remet l'ordre d'origine le temps d'écrire le fichier.
"""
import weakref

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


def remember_weight_order(agent) -> None:
    """Keras 2 : note l'ordre des listes de poids de chaque couche, avant que freeze_spectral le change."""
    if agent not in _ORDER_BEFORE_FREEZE:
        _ORDER_BEFORE_FREEZE[agent] = _order(_weight_lists(agent))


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
