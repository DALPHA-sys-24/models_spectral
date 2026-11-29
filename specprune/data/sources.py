"""
Sources de données livrées avec le paquet, enregistrées dans le registre (registry.py) :
cifar10, cifar100, mnist, fashion_mnist, tfds:<nom>, npz, folder, mnist1d, ucr:<Nom>.
"""
import glob
import os
import pickle
import zipfile
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import tensorflow as tf

from .registry import Loaded, register_dataset
from .stream import stream_folder

Arrays = Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def _keras(loader: Callable) -> Callable[[], Arrays]:
    def load():
        (x_train, y_train), (x_test, y_test) = loader()
        return x_train, y_train, x_test, y_test
    return load


# (fonction de chargement, augmentation par défaut, noms des classes)
_KERAS_DATASETS: Dict[str, Tuple[Callable, str, List[str]]] = {
    "cifar10": (_keras(tf.keras.datasets.cifar10.load_data), "crop_flip",
                ["airplane", "automobile", "bird", "cat", "deer",
                 "dog", "frog", "horse", "ship", "truck"]),
    "cifar100": (_keras(lambda: tf.keras.datasets.cifar100.load_data("fine")), "crop_flip", []),
    "mnist": (_keras(tf.keras.datasets.mnist.load_data), "crop", [str(i) for i in range(10)]),
    "fashion_mnist": (_keras(tf.keras.datasets.fashion_mnist.load_data), "crop_flip",
                      ["T-shirt", "Trouser", "Pullover", "Dress", "Coat",
                       "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]),
}


def _load_tfds(name: str) -> Tuple[Arrays, List[str]]:
    try:
        import tensorflow_datasets as tfds
    except ImportError as e:
        raise SystemExit("tfds:<nom> nécessite `pip install tensorflow-datasets`.") from e
    (tr, te), info = tfds.load(name, split=["train", "test"], batch_size=-1,
                               as_supervised=True, with_info=True)
    tr, te = tfds.as_numpy(tr), tfds.as_numpy(te)
    names = list(info.features["label"].names) if hasattr(info.features["label"], "names") else []
    return (tr[0], tr[1], te[0], te[1]), names


def _load_npz(path: str) -> Arrays:
    data = np.load(path)
    missing = {"x_train", "y_train", "x_test", "y_test"} - set(data.files)
    if missing:
        raise SystemExit(f"{path} : clés manquantes {sorted(missing)}")
    return data["x_train"], data["y_train"], data["x_test"], data["y_test"]


def _load_folder(path: str) -> Tuple[Arrays, List[str]]:
    """Dossier train/<classe>/, test/<classe>/ chargé en mémoire."""
    # image_dataset_from_directory impose une taille : on lit la taille de la 1re image.
    first_class = sorted(os.listdir(os.path.join(path, "train")))[0]
    first_file = sorted(os.listdir(os.path.join(path, "train", first_class)))[0]
    img = tf.io.decode_image(tf.io.read_file(os.path.join(path, "train", first_class, first_file)))
    size = tuple(img.shape[:2])
    mode = {1: "grayscale", 3: "rgb", 4: "rgba"}[img.shape[2]]

    out, names = [], []
    for split in ("train", "test"):
        ds = tf.keras.utils.image_dataset_from_directory(
            os.path.join(path, split), labels="inferred", label_mode="int", color_mode=mode,
            image_size=size, batch_size=None, shuffle=False)
        names = ds.class_names
        xs, ys = zip(*[(x.numpy(), y.numpy()) for x, y in ds])
        out += [np.stack(xs), np.array(ys)]
    return tuple(out), names


_MNIST1D_URL = "https://github.com/greydanus/mnist1d/raw/master/mnist1d_data.pkl"
_UCR_URLS = ["https://www.timeseriesclassification.com/aeon-toolkit/{name}.zip",
             "https://timeseriesclassification.com/Downloads/{name}.zip"]


def _download(fname: str, urls: List[str], subdir: str) -> str:
    """Télécharge le premier lien qui répond dans ~/.keras/datasets/<subdir>/ (cache)."""
    errors = []
    for url in urls:
        try:
            return tf.keras.utils.get_file(fname, url, cache_subdir=os.path.join("datasets", subdir))
        except Exception as e:  # lien mort, pas d'accès internet...
            errors.append(f"  {url} : {e}")
    raise SystemExit(f"Téléchargement de {fname} impossible :\n" + "\n".join(errors) +
                     "\nTélécharger le fichier à la main et le donner avec --data_path.")


def _load_mnist1d(data_path: Optional[str]) -> Tuple[Arrays, str]:
    path = data_path or _download("mnist1d_data.pkl", [_MNIST1D_URL], "mnist1d")
    with open(path, "rb") as f:
        data = pickle.load(f)  # fichier publié par l'auteur de MNIST-1D (dictionnaire numpy)
    return (data["x"], data["y"], data["x_test"], data["y_test"]), os.path.abspath(path)


def _read_ts(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Fichier .ts (sktime / aeon) : une ligne par série, canaux séparés par ':', étiquette à la fin."""
    xs, ys, in_data = [], [], False
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if not in_data:
                in_data = line.lower().startswith("@data")
                continue
            *channels, label = line.split(":")
            xs.append([[float(v) for v in c.replace("?", "nan").split(",")] for c in channels])
            ys.append(label.strip())
    lengths = {len(c) for x in xs for c in x}
    if len(lengths) > 1:
        raise SystemExit(f"{path} : séries de longueurs différentes ({min(lengths)} à "
                         f"{max(lengths)}), non prises en charge")
    return np.asarray(xs, np.float32).transpose(0, 2, 1), np.asarray(ys)  # (N, T, C)


def _read_txt(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Fichier .txt / .tsv de l'archive UCR : une série univariée par ligne, étiquette en 1re colonne."""
    data = np.genfromtxt(path, delimiter="\t" if path.endswith(".tsv") else None)
    return data[:, 1:].astype(np.float32), data[:, 0]


def _load_ucr(name: str, data_path: Optional[str]) -> Tuple[Arrays, str]:
    path = data_path or _download(f"{name}.zip", [u.format(name=name) for u in _UCR_URLS], "ucr")
    folder = path
    if zipfile.is_zipfile(path):
        folder = os.path.join(os.path.dirname(path), name)
        if not os.path.isdir(folder):
            with zipfile.ZipFile(path) as z:
                z.extractall(folder)
    found = {}
    for ext, reader in [(".ts", _read_ts), (".tsv", _read_txt), (".txt", _read_txt)]:
        files = {split: glob.glob(os.path.join(folder, "**", f"*{name}_{split}{ext}"), recursive=True)
                 for split in ("TRAIN", "TEST")}
        if files["TRAIN"] and files["TEST"]:
            found = {split: reader(paths[0]) for split, paths in files.items()}
            break
    if not found:
        raise SystemExit(f"{folder} : fichiers {name}_TRAIN / {name}_TEST (.ts, .tsv ou .txt) introuvables")
    (x_train, y_train), (x_test, y_test) = found["TRAIN"], found["TEST"]
    if np.isnan(x_train).any() or np.isnan(x_test).any():
        raise SystemExit(f"ucr:{name} contient des valeurs manquantes, non prises en charge")
    try:  # étiquettes numériques écrites en texte : ordre numérique (2 avant 10)
        y_train, y_test = y_train.astype(float), y_test.astype(float)
        if np.all(np.mod(np.concatenate([y_train, y_test]), 1) == 0):
            y_train, y_test = y_train.astype(int), y_test.astype(int)
    except ValueError:
        pass
    return (x_train, y_train, x_test, y_test), os.path.abspath(folder)


# --- Enregistrement des sources ----------------------------------------------------------------

def _need_path(name, data_path):
    if not data_path:
        raise SystemExit(f"--dataset {name} nécessite --data_path")
    return os.path.abspath(data_path)


for _name, (_loader, _augment, _names) in _KERAS_DATASETS.items():
    register_dataset(_name, (lambda loader, names: lambda arg, path, stream:
                             Loaded(loader(), "tf.keras.datasets", list(names)))(_loader, _names),
                     default_augment=_augment, doc="tf.keras.datasets (téléchargé au 1er appel)")


def _tfds(arg, path, stream):
    arrays, names = _load_tfds(arg)
    return Loaded(arrays, "tensorflow_datasets", names)


def _npz(arg, path, stream):
    return Loaded(_load_npz(_need_path("npz", path)), os.path.abspath(path))


def _folder(arg, path, stream):
    source = _need_path("folder", path)
    arrays, names = (stream_folder if stream else _load_folder)(path)
    return Loaded(arrays, source, names)


def _mnist1d(arg, path, stream):
    arrays, source = _load_mnist1d(path or None)
    return Loaded(arrays, source, [str(i) for i in range(10)])


def _ucr(arg, path, stream):
    arrays, source = _load_ucr(arg, path or None)
    return Loaded(arrays, source)


register_dataset("tfds:", _tfds, doc="dataset image de tensorflow_datasets (pip install tensorflow-datasets)")
register_dataset("npz", _npz, modality="any", needs_path=True,
                 doc=".npz avec x_train, y_train, x_test, y_test (images ou signaux)")
register_dataset("folder", _folder, needs_path=True, stream=True,
                 doc="dossier train/<classe>/*.png et test/<classe>/*.png")
register_dataset("mnist1d", _mnist1d, modality="signal", default_augment="crop", doc="MNIST-1D (signaux)")
register_dataset("ucr:", _ucr, modality="signal", default_augment="crop", doc="archive UCR/UEA (signaux)")
