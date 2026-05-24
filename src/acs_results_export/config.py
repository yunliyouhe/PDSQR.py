import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List


@dataclass
class ACSExportConfig:
    results_pkl: str
    output_dir: str
    taus: List[float]
    method_order: List[str]
    covariate_names: List[str]
    mae: Dict[str, Dict[str, float]]


def load_config(path: str) -> ACSExportConfig:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return ACSExportConfig(**raw)


def resolve_path(path: str, repo_root: Path) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    return repo_root / p
