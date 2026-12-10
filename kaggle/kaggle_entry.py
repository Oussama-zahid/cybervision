"""Point d'entrée du kernel Kaggle (GPU, privé).

Copie le bundle (code + données traitées, sans test) dans /kaggle/working/cv, exécute
scripts/07_train_gan.py pour chaque config de JOBS, puis archive runs/gan et results/gan dans
/kaggle/working/out.tar.gz (récupéré par `kaggle kernels output`).
JOBS est réécrit par scripts/kaggle_run.sh au moment du push.
"""
import glob
import os
import shutil
import subprocess
import sys
import tarfile
import time

JOBS = []  # remplacé au push
EXPECTED_CODE = ""  # empreinte git du bundle attendu, remplacée au push

src = next(os.path.dirname(os.path.dirname(p)) for p in glob.glob("/kaggle/input/**/src/utils.py", recursive=True))
work = "/kaggle/working/cv"
shutil.copytree(src, work, dirs_exist_ok=True)
os.chdir(work)
code = open("src/CODE_VERSION.txt").read().strip() if os.path.exists("src/CODE_VERSION.txt") else "absent"
print(f"bundle CODE_VERSION={code} attendu={EXPECTED_CODE}", flush=True)
if code != EXPECTED_CODE:  # le kernel peut monter une version antérieure du dataset
    raise SystemExit(f"Version de code inattendue : {code} != {EXPECTED_CODE}")
subprocess.run([sys.executable, "-c", "import torch;print(torch.__version__, torch.cuda.is_available(), "
                "torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"], check=False)
t0 = time.time()
for cfg in JOBS:
    print(f"=== {cfg}", flush=True)
    r = subprocess.run([sys.executable, "scripts/07_train_gan.py", "--config", cfg],
                       env={**os.environ, "PYTHONWARNINGS": "ignore"})
    print(f"=== {cfg} -> code {r.returncode}, {time.time() - t0:.0f} s cumulés", flush=True)
with tarfile.open("/kaggle/working/out.tar.gz", "w:gz") as tar:
    for d in ("runs/gan", "results/gan"):
        if os.path.isdir(d):
            tar.add(d, filter=lambda ti: None if ti.name.endswith("state.pt") else ti)  # instantanés gardés (re-sélection)
shutil.rmtree(work)
print(f"GPU_SECONDS={time.time() - t0:.0f}")
