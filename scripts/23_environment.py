"""Étape 23 — Environnement matériel et logiciel de la machine locale (pour le rapport et l'article).

Relevé automatique : système, processeur, mémoire vive, GPU (via torch), versions de Python et des bibliothèques
clés. Les entraînements N200 ont été faits sur Kaggle (Tesla T4) : cette machine distante n'est pas relevée ici ;
elle est documentée par le registre de calcul (results/compute.csv).
Usage : python scripts/23_environment.py
Sortie : results/environment.json
"""
from __future__ import annotations

import json
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import ROOT, write_json  # noqa: E402

PACKAGES = ["torch", "numpy", "pandas", "scikit-learn", "lightgbm", "imbalanced-learn", "scipy", "matplotlib", "pyarrow"]


def windows_hw() -> dict[str, object]:
    """Processeur et mémoire vive via CIM (Windows) ; vide ailleurs."""
    if platform.system() != "Windows":
        return {}
    ps = ("$c = Get-CimInstance Win32_Processor | Select-Object -First 1; "
          "$m = Get-CimInstance Win32_ComputerSystem; "
          "@{cpu=$c.Name.Trim(); cores=$c.NumberOfCores; threads=$c.NumberOfLogicalProcessors; "
          "ram_bytes=$m.TotalPhysicalMemory} | ConvertTo-Json -Compress")
    out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, check=True)
    d = json.loads(out.stdout)
    return {"cpu": d["cpu"], "cpu_cores": int(d["cores"]), "cpu_threads": int(d["threads"]),
            "ram_gb": round(int(d["ram_bytes"]) / 2**30, 1)}


def gpu() -> dict[str, object]:
    """GPU CUDA visible par torch (nom, mémoire, version CUDA de torch)."""
    import torch
    if not torch.cuda.is_available():
        return {"gpu": None}
    p = torch.cuda.get_device_properties(0)
    return {"gpu": p.name, "gpu_memory_gb": round(p.total_memory / 2**30, 1), "cuda_torch": torch.version.cuda}


def os_name() -> str:
    """Nom du système ; Windows 11 se déclare « 10 » dans platform.release() (build >= 22000 = Windows 11)."""
    rel, ver = platform.release(), platform.version()
    if platform.system() == "Windows" and rel == "10" and int(ver.split(".")[-1]) >= 22000:
        rel = "11"
    return f"{platform.system()} {rel} (build {ver})"


def main() -> None:
    env = {"os": os_name(),
           "python": platform.python_version(), **windows_hw(), **gpu(),
           "packages": {p: metadata.version(p) for p in PACKAGES},
           "remote_gpu": "Kaggle Tesla T4 (régime N200 ; cf. results/compute.csv)"}
    write_json(env, ROOT / "results" / "environment.json")
    print(json.dumps(env, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
