"""
Options et utilitaires communs aux commandes : parser avec --config, appareil, dossiers,
configuration spectrale.

--config (toutes les commandes) : fichier YAML ou JSON d'options, ou nom d'un fichier de
configs/<commande>/ (ex. --config cifar10_resnet20 = configs/train/cifar10_resnet20.yaml).
Clés = noms des options sans "--" ; --config se répète (le dernier fichier l'emporte) ; une
option donnée en ligne de commande l'emporte toujours sur les fichiers.
"""
import argparse
import os
import sys

from .. import CONFIGS_DIR
from ..utils.configio import find_config, list_configs, load_options
from ..utils.log import get_logger
from ..utils.names import dataset_tag  # noqa: F401  (réexporté)
from ..utils.shard import parse_shard  # noqa: F401  (réexporté)

log = get_logger(__name__)

SPECTRAL_DIR = os.path.join(CONFIGS_DIR, "spectral")
DATASETS_DIR = os.path.join(CONFIGS_DIR, "datasets")
# clés des fichiers de configs/datasets/ qui ne sont pas des options (lues par plan, plot...)
DATASET_INFO_KEYS = ("chance", "description")
DEFAULT_SPECTRAL_CONFIG = os.path.join(SPECTRAL_DIR, "default.yaml")
# anciens noms (configs/*.json avant le rangement par dossier) -> configs/spectral/<nom>.yaml
SPECTRAL_ALIASES = {"spectral_config": "default"}


class Formatter(argparse.RawDescriptionHelpFormatter, argparse.ArgumentDefaultsHelpFormatter):
    """Aide avec la docstring du script telle quelle et les valeurs par défaut des options."""

    def _get_help_string(self, action):
        text = action.help or ""
        if "défaut" in text or action.default in (None, False, argparse.SUPPRESS) or not action.option_strings:
            return text
        return f"{text} (défaut : %(default)s)" if text else "défaut : %(default)s"


class ConfigParser(argparse.ArgumentParser):
    """ArgumentParser qui lit aussi ses options dans des fichiers (--config, voir en tête du module)."""

    def __init__(self, *args, config_dir: str = "", with_config: bool = True, dataset_config: bool = False,
                 **kwargs):
        kwargs.setdefault("formatter_class", Formatter)
        super().__init__(*args, **kwargs)
        self.config_dir = os.path.join(CONFIGS_DIR, config_dir) if config_dir else CONFIGS_DIR
        self.with_config = with_config
        # configs/datasets/<dataset>.yaml appliqué avant les fichiers --config (désactivé pour rejouer un run)
        self.dataset_config = dataset_config
        if with_config:
            names = list_configs(self.config_dir)
            self.add_argument("--config", action="append", default=None, metavar="FICHIER",
                              help="options lues dans un fichier YAML / JSON, ou un nom de "
                                   f"{os.path.relpath(self.config_dir, os.path.dirname(CONFIGS_DIR))}/"
                                   + (f" ({', '.join(names)})" if names else "")
                                   + " ; répétable, la ligne de commande l'emporte")

    def _config_files(self, args):
        names = []
        for i, a in enumerate(args):
            if a == "--":
                break
            if a == "--config" and i + 1 < len(args):
                names.append(args[i + 1])
            elif a.startswith("--config="):
                names.append(a.split("=", 1)[1])
        paths = []
        for name in names:
            path = find_config(name, self.config_dir) or find_config(name, CONFIGS_DIR)
            if not path:
                self.error(f"--config {name} : introuvable (ni tel quel, ni dans {self.config_dir} ; "
                           f"disponibles : {list_configs(self.config_dir)})")
            paths.append(path)
        return paths

    def _load(self, path):
        try:
            values = load_options(path, (self.config_dir, CONFIGS_DIR))
        except (OSError, ValueError) as e:
            self.error(f"--config {path} : {e}")
        if not isinstance(values, dict):
            self.error(f"--config {path} : un dictionnaire d'options est attendu")
        return values

    def _apply(self, path, skip=()):
        values = self._load(path)
        actions = {a.dest: a for a in self._actions if a.dest not in ("help", "config")}
        defaults = {}
        for key, value in values.items():
            if key in skip:
                continue
            dest = str(key).replace("-", "_")
            if dest not in actions:
                self.error(f"--config {path} : option inconnue « {key} » (options : {', '.join(sorted(actions))})")
            defaults[dest] = self._convert(actions[dest], value, path)
        self.set_defaults(**defaults)

    def _convert(self, action, value, path):
        many = action.nargs in ("+", "*") or isinstance(action.nargs, int) and action.nargs > 1
        if many and not isinstance(value, list):
            value = [value]
        items = value if many else [value]
        out = []
        for v in items:
            if action.type is not None and v is not None and not isinstance(v, bool):
                try:
                    v = action.type(v) if isinstance(v, str) or action.type in (int, float) else v
                except (TypeError, ValueError):
                    self.error(f"--config {path} : {action.dest} = {v!r} invalide")
            if action.choices is not None and v not in action.choices:
                self.error(f"--config {path} : {action.dest} = {v!r}, attendu parmi {list(action.choices)}")
            out.append(v)
        return out if many else out[0]

    def _dataset_file(self, args, paths):
        """configs/datasets/<dataset>.yaml du dataset choisi (ligne de commande, sinon --config, sinon défaut)."""
        choice = _option(args, "--dataset_config") or self.get_default("dataset_config") or "auto"
        if choice == "none":
            return ""
        if choice != "auto":
            path = find_config(choice, DATASETS_DIR)
            if not path:
                self.error(f"--dataset_config {choice} : introuvable (disponibles : {list_configs(DATASETS_DIR)})")
            return path
        dataset = _option(args, "--dataset")
        for path in reversed(paths):
            if dataset is None:
                dataset = self._load(path).get("dataset")
        dataset = dataset or self.get_default("dataset")
        return find_config(dataset_tag(str(dataset)), DATASETS_DIR) if dataset else ""

    def parse_known_args(self, args=None, namespace=None):
        args = sys.argv[1:] if args is None else list(args)
        paths = self._config_files(args) if self.with_config else []
        dataset_file = self._dataset_file(args, paths) if self.dataset_config else ""
        if dataset_file:
            self._apply(dataset_file, skip=DATASET_INFO_KEYS)
        for path in paths:
            self._apply(path)
        ns, rest = super().parse_known_args(args, namespace)
        if self.with_config:
            ns.config = paths
        if self.dataset_config and hasattr(ns, "dataset_config"):
            ns.dataset_config = dataset_file or "none"
        return ns, rest


def _option(args, name):
    """Valeur de l'option `name` écrite dans args (la dernière), ou None."""
    value = None
    for i, a in enumerate(args):
        if a == "--":
            break
        if a == name and i + 1 < len(args):
            value = args[i + 1]
        elif a.startswith(name + "="):
            value = a.split("=", 1)[1]
    return value


def dataset_info(dataset: str) -> dict:
    """Contenu de configs/datasets/<dataset>.yaml ({} s'il n'existe pas) : options et clés chance..."""
    path = find_config(dataset_tag(dataset), DATASETS_DIR)
    return load_options(path, (DATASETS_DIR,)) if path else {}


def parser(doc: str, config_dir: str = "", **kwargs) -> ConfigParser:
    # dataset_config=True : applique aussi configs/datasets/<dataset>.yaml (train, tune)
    """Parser d'une commande ; --config cherche les noms dans configs/<config_dir>/."""
    return ConfigParser(description=doc, config_dir=config_dir, **kwargs)


def add_device(g, default: str = "/GPU:0") -> None:
    g.add_argument("--device", default=default, help='"/GPU:0", "/GPU:1", "/CPU:0"...')


def add_verbose(g, default: int = 2) -> None:
    g.add_argument("--verbose", type=int, default=default, choices=[0, 1, 2],
                   help="affichage de Keras pendant l'entraînement")


def resolve_spectral_config(path: str) -> str:
    """
    Chemin de la configuration spectrale (vérifié avant tout calcul) : tel quel s'il existe, sinon
    un nom de configs/spectral/ (default, classique, all_spectral), avec ou sans extension ; les
    anciens noms (configs/spectral/default.yaml...) mènent au fichier YAML correspondant.
    """
    if not path or os.path.exists(path):
        return path
    stem = os.path.splitext(os.path.basename(path))[0]
    candidate = find_config(SPECTRAL_ALIASES.get(stem, stem), SPECTRAL_DIR)
    if candidate:
        if os.path.basename(path) != stem:   # chemin donné, introuvable : le dire
            log.info(f"--spectral_config {path} introuvable ici : {candidate} utilisé")
        return candidate
    sys.exit(f"--spectral_config {path} introuvable (ni depuis {os.getcwd()}, ni dans configs/spectral/). "
             f"Configurations disponibles : {list_configs(SPECTRAL_DIR)}")
