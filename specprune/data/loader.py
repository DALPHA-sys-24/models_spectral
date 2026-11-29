"""
Chargement principal : source (registre), étiquettes, sous-ensembles, validation, redimensionnement,
normalisation par canal, puis tf.data (make_tf_datasets).
"""
from dataclasses import asdict, dataclass, field
from typing import List, Optional

import numpy as np
import tensorflow as tf

from .registry import _SOURCES, get_source
from .stream import ImageFiles, tf_slices


@dataclass
class DatasetInfo:
    """Tout ce qu'il faut savoir (et enregistrer) sur les données d'un run."""
    name: str
    source: str
    num_classes: int
    input_shape: List[int]
    n_train: int
    n_val: int
    n_test: int
    mean: List[float]
    std: List[float]
    augment: str
    class_names: List[str] = field(default_factory=list)
    modality: str = "image"   # "image" (N, H, W, C) ou "signal" (N, T, C)

    def to_dict(self):
        return asdict(self)


def _modality(name: str, src, x, modality: str) -> str:
    """Images ou signaux, d'après --modality, la source et la forme des données."""
    if modality == "auto":
        if src.modality != "any":
            return src.modality
        return "signal" if np.ndim(x) == 2 else "image"
    if src.modality not in ("any", modality):
        raise SystemExit(f"--modality {modality} : '{name}' contient des {'signaux' if src.modality == 'signal' else 'images'}")
    if modality == "signal" and np.ndim(x) not in (2, 3):
        raise SystemExit(f"--modality signal : x doit être (N, T) ou (N, T, C), reçu {np.shape(x)}")
    if modality == "image" and np.ndim(x) not in (3, 4):
        raise SystemExit(f"--modality image : x doit être (N, H, W) ou (N, H, W, C), reçu {np.shape(x)}")
    return modality


def load_dataset(name: str, data_path: Optional[str] = None, augment: str = "auto",
                 train_subset: int = 0, test_subset: int = 0, val_split: float = 0.0,
                 image_size: int = 0, seed: int = 42, modality: str = "auto", stream: bool = False):
    """
    Charge, découpe et normalise un dataset (images ou signaux, voir --modality).
    stream : images laissées sur le disque et lues pendant l'entraînement (folder seulement).

    Returns:
        (x_train, y_train), (x_val, y_val) ou None, (x_test, y_test), DatasetInfo
    """
    src, arg = get_source(name)
    if stream and not src.stream:
        raise SystemExit(f"--stream : pas pour --dataset {name} (sources en flux : "
                         f"{[s.label() for s in _SOURCES.values() if s.stream]}) ; les autres "
                         "tiennent en mémoire ou se convertissent en dossier d'images.")
    if src.needs_path and not data_path:
        raise SystemExit(f"--dataset {name} nécessite --data_path")
    loaded = src.load(arg, data_path or None, stream)
    arrays, source, class_names = loaded.arrays, loaded.source, list(loaded.class_names)
    default_augment = src.default_augment

    x_train, y_train, x_test, y_test = arrays
    modality = _modality(name, src, x_train, modality)
    y_train, y_test = np.asarray(y_train).reshape(-1), np.asarray(y_test).reshape(-1)
    x_train, x_test = _with_channels(x_train, modality), _with_channels(x_test, modality)

    # Étiquettes renumérotées 0..K-1 si besoin (ex. 1/2 ou -1/1 dans des fichiers de signaux)
    labels = np.unique(np.concatenate([y_train, y_test]))
    if not np.array_equal(labels, np.arange(len(labels))):
        y_train, y_test = np.searchsorted(labels, y_train), np.searchsorted(labels, y_test)
        class_names = class_names or [str(v) for v in labels]
    num_classes = int(max(y_train.max(), y_test.max()) + 1)

    if train_subset:
        x_train, y_train = x_train[:train_subset], y_train[:train_subset]
    if test_subset:
        x_test, y_test = x_test[:test_subset], y_test[:test_subset]

    # Validation tirée du train (mélange reproductible par seed) ; sinon on valide sur le test.
    val = None
    if val_split > 0:
        idx = np.random.default_rng(seed).permutation(len(x_train))
        n_val = int(round(len(x_train) * val_split))
        val_idx, train_idx = idx[:n_val], idx[n_val:]
        val = (x_train[val_idx], y_train[val_idx])
        x_train, y_train = x_train[train_idx], y_train[train_idx]

    if image_size and modality == "signal":
        raise SystemExit("--image_size ne s'applique qu'aux images")
    if image_size:
        resize = (lambda x: x.resized(image_size)) if stream else \
            (lambda x: tf.image.resize(x, (image_size, image_size)).numpy())  # noqa: E731
        x_train, x_test = resize(x_train), resize(x_test)
        val = (resize(val[0]), val[1]) if val else None

    if stream:   # statistiques sur un échantillon du train, images lues seulement pendant l'entraînement
        mean, std = x_train.channel_stats(seed=seed)
        std = std + 1e-7
        x_train, x_test = x_train.normalized(mean, std, 255.0), x_test.normalized(mean, std, 255.0)
        val = (val[0].normalized(mean, std, 255.0), val[1]) if val else None
        return _finish(name, source, num_classes, x_train, val, x_test, y_train, y_test, mean, std,
                       augment, default_augment, class_names, modality)

    # Normalisation par canal avec les statistiques du train uniquement
    scale = 1.0
    if modality == "image" and (x_train.dtype == np.uint8 or x_train.max() > 1.5):
        scale = 255.0
    x_train = x_train.astype(np.float32) / scale
    axes = tuple(range(x_train.ndim - 1))  # tout sauf le canal
    mean = x_train.mean(axis=axes)
    std = x_train.std(axis=axes) + 1e-7
    norm = lambda x: ((x.astype(np.float32) / scale) - mean) / std  # noqa: E731
    x_train = (x_train - mean) / std
    x_test = norm(x_test)
    val = (norm(val[0]), val[1]) if val else None
    return _finish(name, source, num_classes, x_train, val, x_test, y_train, y_test, mean, std,
                   augment, default_augment, class_names, modality)


def _finish(name, source, num_classes, x_train, val, x_test, y_train, y_test, mean, std,
            augment, default_augment, class_names, modality):
    """Augmentation par défaut et DatasetInfo."""
    if augment == "auto":
        augment = "crop" if modality == "signal" else default_augment
    if modality == "signal" and "flip" in augment:
        raise SystemExit("--augment crop_flip : pas de flip pour des signaux (utiliser crop ou none)")

    info = DatasetInfo(
        name=name, source=source, num_classes=num_classes,
        input_shape=list(x_train.shape[1:]),
        n_train=len(x_train), n_val=len(val[0]) if val else 0, n_test=len(x_test),
        mean=[float(m) for m in mean], std=[float(s) for s in std],
        augment=augment,
        class_names=class_names,
        modality=modality,
    )
    return (x_train, y_train), val, (x_test, y_test), info


def _with_channels(x: np.ndarray, modality: str) -> np.ndarray:
    """Ajoute l'axe des canaux s'il manque : (N, H, W) -> (N, H, W, 1), (N, T) -> (N, T, 1)."""
    if isinstance(x, ImageFiles):
        return x
    x = np.asarray(x)
    missing = x.ndim == (3 if modality == "image" else 2)
    return x[..., None] if missing else x


def make_tf_datasets(train, val, test, info: DatasetInfo, batch_size: int,
                     crop_pad: int = 4, seed: int = 42):
    """tf.data : mélange + augmentation (crop / flip selon info.augment) + batch."""
    shape = info.input_shape                 # [H, W, C] ou [T, C]
    pads = [[crop_pad, crop_pad]] * (len(shape) - 1) + [[0, 0]]

    def augment(x, y):
        if "crop" in info.augment:
            # image : décalage en espace ; signal : décalage dans le temps
            x = tf.pad(x, pads, mode="REFLECT")
            x = tf.image.random_crop(x, shape)
        if "flip" in info.augment:
            x = tf.image.random_flip_left_right(x)
        return x, y

    if isinstance(train[0], ImageFiles):   # mélange des chemins, lecture ensuite
        train_ds = train[0].tf_dataset(train[1], shuffle_seed=seed)
    else:
        train_ds = tf.data.Dataset.from_tensor_slices(train).shuffle(
            len(train[0]), seed=seed, reshuffle_each_iteration=True)
    if info.augment != "none":
        train_ds = train_ds.map(augment, num_parallel_calls=tf.data.AUTOTUNE)
    train_ds = train_ds.batch(batch_size, drop_remainder=True).prefetch(tf.data.AUTOTUNE)
    batch = lambda d: tf_slices(d).batch(512).prefetch(tf.data.AUTOTUNE)  # noqa: E731
    return train_ds, batch(val) if val else None, batch(test)
