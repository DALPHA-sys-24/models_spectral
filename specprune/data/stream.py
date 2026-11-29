"""
Lecture en flux d'un dossier d'images (--stream) : ImageFiles se comporte comme un tableau
(len, shape, x[i], x[:n], x[indices]) mais ne lit les images qu'à la demande, par lot dans tf.data.
"""
import os

import numpy as np
import tensorflow as tf

IMAGE_EXTENSIONS = (".bmp", ".gif", ".jpeg", ".jpg", ".png")
STREAM_STATS_SAMPLES = 20000


def folder_files(path: str):
    """Fichiers image de path/<split>/<classe>/ : {split: (chemins, étiquettes)}, classes triées."""
    names = sorted(d for d in os.listdir(os.path.join(path, "train"))
                   if os.path.isdir(os.path.join(path, "train", d)))
    out = {}
    for split in ("train", "test"):
        paths, labels = [], []
        for k, c in enumerate(names):
            folder = os.path.join(path, split, c)
            files = sorted(f for f in os.listdir(folder) if f.lower().endswith(IMAGE_EXTENSIONS)) \
                if os.path.isdir(folder) else []
            paths += [os.path.join(folder, f) for f in files]
            labels += [k] * len(files)
        out[split] = (np.array(paths), np.array(labels, np.int64))
    return out, names


class ImageFiles:
    """
    Images d'un dossier, lues à la demande : se comporte comme un tableau float32 (N, H, W, C)
    pour len(x), x.shape, x[i] (une image décodée, redimensionnée et normalisée), x[:n] et
    x[indices] (sous-ensembles, sans rien lire). tf_dataset(y) donne le flux tf.data équivalent.
    np.asarray(x) lit tout (à éviter sur un grand dataset).
    """
    dtype = np.dtype(np.float32)

    def __init__(self, paths, size, channels, base_size=None, scale=255.0, mean=None, std=None):
        self.paths = np.asarray(paths)
        self.size = tuple(size)              # (H, W) rendus
        self.channels = int(channels)
        self.base_size = tuple(base_size or size)   # taille de la 1re image (comme image_dataset_from_directory)
        self.scale = float(scale)
        self.mean = None if mean is None else np.asarray(mean, np.float32)
        self.std = None if std is None else np.asarray(std, np.float32)

    def _like(self, **changes):
        kw = dict(paths=self.paths, size=self.size, channels=self.channels, base_size=self.base_size,
                  scale=self.scale, mean=self.mean, std=self.std)
        kw.update(changes)
        return ImageFiles(**kw)

    # --- comme un tableau ---
    def __len__(self):
        return len(self.paths)

    @property
    def shape(self):
        return (len(self),) + self.size + (self.channels,)

    @property
    def ndim(self):
        return 4

    def __getitem__(self, idx):
        if isinstance(idx, (int, np.integer)):
            return self.decode(tf.constant(self.paths[idx])).numpy()
        return self._like(paths=self.paths[idx])

    def __array__(self, dtype=None, copy=None):
        x = np.concatenate([b.numpy() for b in self.tf_dataset().batch(256)]) if len(self) else \
            np.zeros(self.shape, np.float32)
        return x.astype(dtype) if dtype is not None else x

    # --- transformations (sans lecture) ---
    def resized(self, size: int) -> "ImageFiles":
        return self._like(size=(size, size))

    def normalized(self, mean, std, scale) -> "ImageFiles":
        return self._like(mean=mean, std=std, scale=scale)

    # --- lecture ---
    def decode(self, path):
        """Une image (tf) : lue, décodée, redimensionnée, ramenée dans [0, 1], normalisée."""
        x = tf.io.decode_image(tf.io.read_file(path), channels=self.channels, expand_animations=False)
        x = tf.image.resize(tf.cast(x, tf.float32), self.base_size)
        if self.size != self.base_size:
            x = tf.image.resize(x, self.size)
        x.set_shape(self.size + (self.channels,))
        x = x / self.scale
        if self.mean is not None:
            x = (x - self.mean) / self.std
        return x

    def tf_dataset(self, y=None, shuffle_seed=None) -> tf.data.Dataset:
        """Flux tf.data des images (et étiquettes y) ; mélangé avant lecture si shuffle_seed."""
        ds = tf.data.Dataset.from_tensor_slices(self.paths if y is None else (self.paths, y))
        if shuffle_seed is not None:
            ds = ds.shuffle(len(self), seed=shuffle_seed, reshuffle_each_iteration=True)
        fn = self.decode if y is None else (lambda p, label: (self.decode(p), label))
        return ds.map(fn, num_parallel_calls=tf.data.AUTOTUNE)

    def channel_stats(self, max_samples: int = STREAM_STATS_SAMPLES, seed: int = 42):
        """Moyenne et écart-type par canal (images dans [0, 1]) sur au plus max_samples images."""
        sub = self
        if len(self) > max_samples:
            sub = self[np.sort(np.random.default_rng(seed).choice(len(self), max_samples, replace=False))]
        total, total2, n = 0.0, 0.0, 0
        for b in sub._like(mean=None, std=None).tf_dataset().batch(256):
            b = b.numpy().astype(np.float64)
            total, total2 = total + b.sum(axis=(0, 1, 2)), total2 + (b ** 2).sum(axis=(0, 1, 2))
            n += b.shape[0] * b.shape[1] * b.shape[2]
        mean = total / n
        return mean.astype(np.float32), np.sqrt(np.maximum(total2 / n - mean ** 2, 0)).astype(np.float32)


def stream_folder(path: str):
    """(x_train, y_train, x_test, y_test) en ImageFiles, et noms des classes."""
    files, names = folder_files(path)
    first = files["train"][0][0]
    img = tf.io.decode_image(tf.io.read_file(first), expand_animations=False)
    size, channels = tuple(img.shape[:2]), int(img.shape[2])
    x_tr, x_te = (ImageFiles(files[s][0], size, channels) for s in ("train", "test"))
    return (x_tr, files["train"][1], x_te, files["test"][1]), names


def tf_slices(data) -> tf.data.Dataset:
    """tf.data.Dataset.from_tensor_slices((x, y)), ou le flux depuis le disque si x est un ImageFiles."""
    x, y = data
    if isinstance(x, ImageFiles):
        return x.tf_dataset(y)
    return tf.data.Dataset.from_tensor_slices(data)
