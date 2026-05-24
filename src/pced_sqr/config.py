import json
from dataclasses import dataclass
from pathlib import Path
from typing import List


@dataclass
class BeijingConfig:
    data_dir: str
    output_dir: str
    taus: List[float]
    epsilons: List[float]
    bootstrap_resamples: int
    random_seed: int
    train_end: str
    covariates: List[str]
    covariate_names: List[str]
    mu: float = 1.0

    @property
    def p(self) -> int:
        return 1 + len(self.covariates)


def load_config(path: str) -> BeijingConfig:
    """Load experiment configuration from a JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    return BeijingConfig(**cfg)


def ensure_output_dir(output_dir: str) -> Path:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    return out
