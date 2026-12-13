import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | Path = ROOT / "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def give_back(path: str | Path) -> None:
    """Under sudo (needed for RealSense on macOS), hand written files back to the real user."""
    uid, gid = os.environ.get("SUDO_UID"), os.environ.get("SUDO_GID")
    if uid and gid and os.geteuid() == 0:
        p = Path(path)
        for q in [p, *([p.parent] if p.parent != ROOT else [])]:
            if q.exists():
                os.chown(q, int(uid), int(gid))


def load_positions(cfg: dict) -> dict:
    with open(ROOT / cfg["run"]["positions_file"]) as f:
        return yaml.safe_load(f)
