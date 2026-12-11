#!/usr/bin/env bash
# Cycle Kaggle (tout reste PRIVÉ) :
#   scripts/kaggle_run.sh upload                 crée/versionne le dataset privé (code + data/processed SANS test)
#   scripts/kaggle_run.sh push CONFIG [...]      pousse le kernel GPU privé avec la liste de configs
#   scripts/kaggle_run.sh status                 état du kernel
#   scripts/kaggle_run.sh fetch                  télécharge la sortie et la décompresse dans runs/ et results/
#   scripts/kaggle_run.sh cycle CONFIG [...]     upload + push + attente + fetch
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
KAGGLE="${KAGGLE:-$ROOT/.venv/Scripts/kaggle}"; [ -x "$KAGGLE" ] || KAGGLE="$ROOT/.venv/bin/kaggle"
PY="${PY:-$ROOT/.venv/Scripts/python}"; [ -x "$PY" ] || PY="$ROOT/.venv/bin/python"
export KAGGLE_API_TOKEN="$(cat "$ROOT/.secrets/kaggle_token")"
DATASET="$("$PY" -c "import json;print(json.load(open('kaggle/dataset-metadata.json'))['id'])")"
KERNEL="$("$PY" -c "import json;print(json.load(open('kaggle/kernel-metadata.json'))['id'])")"
BUILD="$ROOT/kaggle/build"

code_version() {  # empreinte du code embarqué (commit + état des fichiers suivis)
  [ -z "$(git status --porcelain -- src scripts configs)" ] || { echo "ERREUR : modifications non commitées dans src/scripts/configs" >&2; exit 1; }
  git log -1 --format=%h -- src scripts configs  # dernier commit du code (insensible aux commits de résultats)
}

build_bundle() {
  rm -rf "$BUILD/dataset"; mkdir -p "$BUILD/dataset/data/processed" "$BUILD/dataset/data/splits"
  cp -r src scripts configs "$BUILD/dataset/"
  find "$BUILD/dataset" -name "__pycache__" -type d -prune -exec rm -rf {} +
  cp data/processed/{train.parquet,val.parquet,features.json,transformer.json,constraints_kept.json,postprocess.json} "$BUILD/dataset/data/processed/"
  cp data/splits/*.npy data/splits/manifest.json "$BUILD/dataset/data/splits/"
  cp kaggle/dataset-metadata.json "$BUILD/dataset/"
  code_version > "$BUILD/dataset/src/CODE_VERSION.txt"
  [ ! -e "$BUILD/dataset/data/processed/test.parquet" ] || { echo "ERREUR : test dans le bundle"; exit 1; }
}

upload() {
  build_bundle
  if "$KAGGLE" datasets status "$DATASET" >/dev/null 2>&1; then
    "$KAGGLE" datasets version -p "$BUILD/dataset" -m "bundle $(git rev-parse --short HEAD)" --dir-mode zip
  else
    "$KAGGLE" datasets create -p "$BUILD/dataset" --dir-mode zip   # privé par défaut (pas de --public)
  fi
  for _ in $(seq 1 60); do
    s="$("$KAGGLE" datasets status "$DATASET" 2>/dev/null || true)"; echo "dataset: $s"
    [[ "$s" == *ready* ]] && { echo "attente de propagation de la version (120 s)"; sleep 120; return 0; }
    sleep 10
  done
  echo "dataset pas prêt"; exit 1
}

push() {
  [ $# -ge 1 ] || { echo "push CONFIG [...]"; exit 1; }
  rm -rf "$BUILD/kernel"; mkdir -p "$BUILD/kernel"
  cp kaggle/kernel-metadata.json "$BUILD/kernel/"
  jobs="$(printf '"%s", ' "$@")"
  sed -e "s|^JOBS = \[\].*|JOBS = [${jobs%, }]|" -e "s|^EXPECTED_CODE = \"\".*|EXPECTED_CODE = \"$(code_version)\"|"     kaggle/kaggle_entry.py > "$BUILD/kernel/kaggle_entry.py"
  grep -n -E "^(JOBS|EXPECTED_CODE)" "$BUILD/kernel/kaggle_entry.py"
  "$PY" -c "import json,sys;m=json.load(open(sys.argv[1]));assert m['is_private'] and m['enable_gpu']" "$BUILD/kernel/kernel-metadata.json"
  "$KAGGLE" kernels push -p "$BUILD/kernel"
}

status() { "$KAGGLE" kernels status "$KERNEL"; }

wait_done() {
  while true; do
    s="$(status 2>&1 || true)"; echo "$(date +%H:%M:%S) $s"
    case "$s" in *COMPLETE*|*complete*) return 0;; *ERROR*|*error*|*CANCEL*|*cancel*) return 1;; esac
    sleep 60
  done
}

fetch() {
  out="$ROOT/kaggle/out/$(date +%Y%m%d_%H%M%S)"; mkdir -p "$out"
  "$KAGGLE" kernels output "$KERNEL" -p "$out"
  tar -xzf "$out/out.tar.gz" -C "$ROOT"
  grep -h "GPU_SECONDS" "$out"/*.log 2>/dev/null || true
  echo "sortie : $out"
}

cmd="${1:-}"; shift || true
case "$cmd" in
  upload) upload ;;
  push) push "$@" ;;
  status) status ;;
  fetch) fetch ;;
  cycle) upload; push "$@"; wait_done; fetch ;;
  *) sed -n '2,7p' "$0"; exit 1 ;;
esac
