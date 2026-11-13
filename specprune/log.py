"""
Messages des scripts et du paquet (module logging, logger "specprune").

    from specprune.log import get_logger
    log = get_logger(__name__)
    log.info("message")       # affiché
    log.warning("Attention")  # affiché, compté comme avertissement
    log.debug("détail")       # affiché seulement avec SPECPRUNE_LOG_LEVEL=DEBUG

Les messages vont sur la sortie standard, comme avant. Réglages par variables d'environnement :
    SPECPRUNE_LOG_LEVEL   DEBUG, INFO (défaut), WARNING, ERROR
    SPECPRUNE_LOG_TIME    1 : date et heure devant chaque ligne ; 0 : jamais. Par défaut, l'heure
                          est ajoutée dans une tâche Slurm (variable SLURM_JOB_ID) et pas ailleurs.
Un programme qui configure lui-même logging (handler sur "specprune") garde sa configuration.
"""
import logging
import os
import sys

ROOT = "specprune"


class _Stdout(logging.StreamHandler):
    """Écrit sur le sys.stdout du moment (notebooks, pytest qui le remplacent après l'import)."""

    def __init__(self):
        super().__init__(sys.stdout)

    @property
    def stream(self):
        return sys.stdout

    @stream.setter
    def stream(self, value):
        pass


def _with_time() -> bool:
    value = os.environ.get("SPECPRUNE_LOG_TIME")
    if value is not None:
        return value.strip().lower() in ("1", "true", "yes", "oui")
    return "SLURM_JOB_ID" in os.environ


def setup(level=None, time=None) -> logging.Logger:
    """(Re)configure le logger du paquet ; appelé automatiquement au premier get_logger."""
    root = logging.getLogger(ROOT)
    for h in [h for h in root.handlers if isinstance(h, _Stdout)]:
        root.removeHandler(h)
    handler = _Stdout()
    show_time = _with_time() if time is None else time
    handler.setFormatter(logging.Formatter("%(asctime)s  %(message)s" if show_time else "%(message)s",
                                           datefmt="%Y-%m-%d %H:%M:%S"))
    root.addHandler(handler)
    root.setLevel(level or os.environ.get("SPECPRUNE_LOG_LEVEL", "INFO").upper())
    root.propagate = False
    return root


def get_logger(name: str) -> logging.Logger:
    root = logging.getLogger(ROOT)
    if not root.handlers:
        setup()
    return logging.getLogger(name if name.startswith(ROOT) else f"{ROOT}.{name}")
