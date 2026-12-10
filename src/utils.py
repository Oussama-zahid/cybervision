"""Utilitaires communs : configuration, chemins, hachage, graines."""
from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path = "configs/data.yaml") -> dict[str, Any]:
    """Charge un fichier YAML de configuration (chemin relatif à la racine du projet)."""
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    with open(p, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def project_path(rel: str | Path) -> Path:
    """Retourne un chemin absolu dans le projet et crée le dossier parent."""
    p = ROOT / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def sha256_file(path: str | Path) -> str:
    """Empreinte SHA256 d'un fichier."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def set_seed(seed: int) -> None:
    """Fixe les graines numpy / random (et torch si disponible)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def write_json(obj: Any, path: str | Path) -> None:
    """Écrit un objet JSON (UTF-8, indenté) dans le projet."""
    p = project_path(path) if not Path(path).is_absolute() else Path(path)
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False, default=str)


def deep_merge(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Fusion récursive : b écrase a."""
    out = dict(a)
    for k, v in b.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_run_config(path: str | Path) -> dict[str, Any]:
    """Charge une config d'expérience avec héritage via la clé ``base`` (chemin relatif au fichier)."""
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    cfg = load_config(p)
    if "base" in cfg:
        base = load_run_config(p.parent / cfg.pop("base"))
        cfg = deep_merge(base, cfg)
    return cfg
