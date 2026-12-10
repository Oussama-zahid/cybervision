"""Étape 1 — Ingestion : CSV bruts -> data/interim/flows_raw.parquet (contient encore les IP, non versionné)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.ingest import ingest_all  # noqa: E402
from src.utils import load_config, project_path  # noqa: E402


def main() -> None:
    cfg = load_config()
    df = ingest_all(project_path(cfg["paths"]["raw_dir"]), cfg["ingest"]["encoding"],
                    cfg["ingest"]["pm_threshold"])
    out = project_path(Path(cfg["paths"]["interim_dir"]) / "flows_raw.parquet")
    df.to_parquet(out, index=False)
    print(f"{len(df)} lignes, {df.shape[1]} colonnes -> {out}")
    print(df.groupby("file")["Timestamp"].agg(["min", "max"]).to_string())


if __name__ == "__main__":
    main()
