"""
Registre des sources de données (--dataset).

Une source est une fonction load(argument, data_path, stream) -> Loaded, enregistrée sous un nom
exact ("cifar10") ou un préfixe ("tfds:", suivi du nom donné à la source). Ajouter une source :

    from specprune.data import Loaded, register_dataset

    def load_mien(arg, data_path, stream):
        x_train, y_train, x_test, y_test = ...          # tableaux numpy
        return Loaded((x_train, y_train, x_test, y_test), source=data_path, class_names=[...])

    register_dataset("mien", load_mien, modality="image", default_augment="crop")

et --dataset mien est accepté par tous les scripts (à faire avant le chargement, par exemple
dans un module importé par le script).
"""
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

MODALITIES = ("image", "signal", "any")


@dataclass
class Loaded:
    """Ce que renvoie une source : (x_train, y_train, x_test, y_test), provenance, noms des classes."""
    arrays: tuple
    source: str
    class_names: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class DatasetSource:
    name: str                       # nom exact, ou préfixe terminé par ":" (prefix=True)
    load: Callable[[str, Optional[str], bool], Loaded]
    modality: str = "image"         # image, signal, ou any (selon la forme des données)
    default_augment: str = "crop_flip"
    needs_path: bool = False        # --data_path obligatoire
    stream: bool = False            # lecture en flux possible (--stream)
    prefix: bool = False
    doc: str = ""

    def label(self) -> str:
        return f"{self.name}<nom>" if self.prefix else self.name


_SOURCES: Dict[str, DatasetSource] = {}


def register_dataset(name: str, load: Callable, modality: str = "image", default_augment: str = "crop_flip",
                     needs_path: bool = False, stream: bool = False, doc: str = "") -> DatasetSource:
    """Ajoute une source ; un nom terminé par ":" est un préfixe (ex. "tfds:")."""
    if modality not in MODALITIES:
        raise ValueError(f"modality doit être parmi {MODALITIES}, reçu '{modality}'")
    src = DatasetSource(name, load, modality, default_augment, needs_path, stream, name.endswith(":"), doc)
    _SOURCES[name] = src
    return src


def get_source(name: str):
    """(source, argument) : argument = ce qui suit le préfixe (ex. "svhn_cropped" pour tfds:svhn_cropped)."""
    if name in _SOURCES and not _SOURCES[name].prefix:
        return _SOURCES[name], name
    for key, src in _SOURCES.items():
        if src.prefix and name.startswith(key) and len(name) > len(key):
            return src, name[len(key):]
    raise SystemExit(f"Dataset inconnu : '{name}'. Disponibles : {available_datasets()}")


def available_datasets() -> List[str]:
    return [s.label() for s in _SOURCES.values()]
