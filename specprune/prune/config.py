"""
Configuration typée d'un pruning (scripts/prune.py), écrite dans config.json["args"] et relue par
--resume, les parts --shard, scripts/plot.py et scripts/plan.py.

    cfg = PruneConfig.from_args(args)          # depuis les options de la ligne de commande
    cfg.to_dict()                              # -> config.json["args"]
    cfg = PruneConfig.from_dict(saved["args"]) # reprise : clés absentes -> valeur par défaut

Un ancien config.json (sans scope, random_baseline, allow_frozen...) se relit avec les valeurs par
défaut de ces options ; une clé inconnue (option retirée depuis) est ignorée.
"""
from dataclasses import asdict, dataclass, field, fields, replace
from typing import List, Optional

PRUNE_MODES = ("pre", "post", "both")
DEFAULT_P = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


@dataclass
class PruneConfig:
    run_dirs: List[str] = field(default_factory=list)
    # pruning
    mode: str = "pre"
    p: List[float] = field(default_factory=lambda: list(DEFAULT_P))
    param: str = "lambda_in"
    layers: str = "trained"
    method: str = "element"
    criterion: str = "percentile"
    scope: str = "layer"
    allow_frozen: bool = False
    include_padding: bool = False
    random_baseline: bool = False
    random_seed: Optional[int] = None
    # post-training
    train: str = "phi"
    epochs: int = 50
    lr: Optional[float] = None
    batch_size: Optional[int] = None
    optimizer: Optional[str] = None
    weight_decay: Optional[float] = None
    schedule: Optional[str] = None
    warmup_epochs: int = 0
    repeats: int = 1
    seed: Optional[int] = None
    save_weights: bool = False
    # exécution
    device: Optional[str] = None
    allow_mixed: bool = False
    out_dir: str = "runs_pruning"
    name: str = ""
    verbose: int = 0

    def __post_init__(self):
        from .masks import PARAMS, SCOPES
        from .methods import CRITERIA, get_method
        self.p = [float(x) for x in self.p]
        self.layers = str(self.layers)
        if any(not 0.0 <= x <= 1.0 for x in self.p):
            raise ValueError(f"p : fractions entre 0 et 1, reçu {self.p}")
        for name, value, allowed in (("mode", self.mode, PRUNE_MODES), ("param", self.param, PARAMS),
                                     ("criterion", self.criterion, CRITERIA), ("scope", self.scope, SCOPES),
                                     ("train", self.train, ("phi", "non_spectral"))):
            if value not in allowed:
                raise ValueError(f"{name} doit être parmi {allowed}, reçu '{value}'")
        get_method(self.method)
        if self.repeats < 1:
            raise ValueError(f"repeats doit être >= 1, reçu {self.repeats}")

    # --- modes ---
    @property
    def modes(self) -> tuple:
        return ("pre", "post") if self.mode == "both" else (self.mode,)

    def n_rows(self) -> int:
        """Lignes attendues dans results*.csv une fois tout fait."""
        return len(self.run_dirs) * len(self.p) * sum(1 if m == "pre" else self.repeats for m in self.modes)

    # --- (dé)sérialisation ---
    @classmethod
    def keys(cls) -> List[str]:
        return [f.name for f in fields(cls)]

    @classmethod
    def from_dict(cls, d: dict) -> "PruneConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.keys()})

    @classmethod
    def from_args(cls, args) -> "PruneConfig":
        """Depuis un argparse.Namespace (les options d'exécution seules, --resume, --gpus..., sont ignorées)."""
        return cls.from_dict(vars(args))

    def to_dict(self) -> dict:
        return asdict(self)

    def replace(self, **changes) -> "PruneConfig":
        return replace(self, **changes)
