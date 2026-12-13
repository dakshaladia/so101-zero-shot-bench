from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | Path = ROOT / "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_positions(cfg: dict) -> dict:
    with open(ROOT / cfg["run"]["positions_file"]) as f:
        return yaml.safe_load(f)
