"""Small helpers shared by every script: config, paths, seeds, files, logging."""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import platform
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("dermalens")


class UserError(Exception):
    """A problem the user can fix. Shown as a short message without a traceback."""


def run_script(main) -> None:
    """Run a script's main() and explain the expected problems in plain words."""
    try:
        main()
    except UserError as error:
        log.error("STOPPED: %s", error)
        raise SystemExit(1) from None
    except torch.cuda.OutOfMemoryError:
        log.error("STOPPED: the GPU ran out of memory. Run again with --batch-size 16 --restart")
        raise SystemExit(1) from None


# ---------------------------------------------------------------- config
def load_config(path: str | Path = "configs/default.yaml") -> dict:
    import yaml

    with open(resolve(path), encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def with_overrides(cfg: dict, overrides: dict[str, Any]) -> dict:
    """Return a copy of cfg with dotted keys replaced, e.g. {"training.lr": 0.001}."""
    cfg = copy.deepcopy(cfg)
    for dotted, value in overrides.items():
        *parents, key = dotted.split(".")
        node = cfg
        for parent in parents:
            node = node.get(parent) if isinstance(node, dict) else None
        if not isinstance(node, dict) or key not in node:
            raise KeyError(f"Unknown config key: {dotted}")
        # YAML reads "1e-3" as text, so follow the type of the current value.
        if isinstance(node[key], float) and not isinstance(value, bool):
            value = float(value)
        node[key] = value
    return cfg


def parse_overrides(items: list[str] | None) -> dict[str, Any]:
    """Parse command-line pairs such as training.lr=0.0005."""
    import yaml

    overrides = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"--set expects key=value, got: {item}")
        key, value = item.split("=", 1)
        overrides[key.strip()] = yaml.safe_load(value)
    return overrides


# ---------------------------------------------------------------- paths
def resolve(path: str | Path) -> Path:
    """Relative paths always start at the repository root."""
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


class Outputs:
    """Where a run writes its files.

    The real run writes into the repository. The smoke test writes the same
    layout into smoke/, so test files can never mix with real results.
    """

    def __init__(self, root: str | Path = ROOT) -> None:
        self.root = resolve(root)
        self.checkpoints = self.root / "checkpoints"
        self.results = self.root / "results"
        self.reports = self.root / "reports"
        self.figures = self.reports / "figures"
        self.gradcam = self.figures / "gradcam"
        self.models = self.root / "models"
        self.samples = self.root / "app" / "samples"

    def create(self) -> "Outputs":
        for folder in (self.checkpoints, self.results, self.figures, self.gradcam,
                       self.models, self.samples):
            folder.mkdir(parents=True, exist_ok=True)
        return self


# ---------------------------------------------------------------- reproducibility
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(name: str | None = None) -> torch.device:
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def cpu_name() -> str:
    """Readable CPU name, for the latency results."""
    info = Path("/proc/cpuinfo")
    if info.exists():
        for line in info.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine() or "CPU"


def fingerprint(*parts: Any) -> str:
    """Short hash of any JSON-friendly values."""
    text = json.dumps(parts, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


# ---------------------------------------------------------------- files
def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def load_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_torch(path: Path, data: Any) -> None:
    """Write to a temporary file first, so a crash cannot leave half a checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(data, temporary)
    os.replace(temporary, path)


# ---------------------------------------------------------------- logging
def setup_logging(name: str) -> None:
    """Log to the terminal and to logs/<name>.log."""
    folder = ROOT / "logs"
    folder.mkdir(exist_ok=True)
    log.setLevel(logging.INFO)
    log.handlers.clear()
    log.propagate = False
    formatter = logging.Formatter("%(asctime)s | %(message)s", "%H:%M:%S")
    for handler in (logging.StreamHandler(sys.stdout),
                    logging.FileHandler(folder / f"{name}.log", encoding="utf-8")):
        handler.setFormatter(formatter)
        log.addHandler(handler)
