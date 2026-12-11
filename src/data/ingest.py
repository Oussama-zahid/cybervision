"""Ingestion des CSV CIC-IDS2017 (TrafficLabelling) vers un parquet intermédiaire.

Normalisations appliquées ici (sans aucune décision de nettoyage) :
- noms de colonnes débarrassés des espaces en tête/fin ;
- lignes entièrement vides supprimées (288 602 dans le CSV WebAttacks) ;
- labels : octet 0x96 (latin-1) remplacé par "-" ;
- Timestamp converti en datetime (format jour/mois, 12 h sans AM/PM corrigé) ;
- colonnes `file` (nom court du CSV) et `row_in_file` (ordre d'origine) ajoutées.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def parse_timestamp(ts: pd.Series, pm_threshold: int = 8) -> pd.Series:
    """Convertit les Timestamp CIC-IDS2017 en datetime.

    Deux formats coexistent : ``d/m/YYYY H:MM`` et ``dd/mm/YYYY HH:MM:SS`` (lundi).
    Les heures sont sur 12 h sans AM/PM : une heure < ``pm_threshold`` est l'après-midi (+12 h).
    """
    parts = ts.astype(str).str.strip().str.extract(
        r"^(\d{1,2})/(\d{1,2})/(\d{4}) (\d{1,2}):(\d{2})(?::(\d{2}))?$"
    )
    if parts[0].isna().any():
        bad = ts[parts[0].isna()].unique()[:5]
        raise ValueError(f"Timestamp non reconnu : {bad}")
    day, month, year, hour, minute = (parts[i].astype(int) for i in range(5))
    second = pd.to_numeric(parts[5]).fillna(0).astype(int)
    hour = hour.where(hour >= pm_threshold, hour + 12)
    return pd.to_datetime(
        pd.DataFrame({"year": year, "month": month, "day": day,
                      "hour": hour, "minute": minute, "second": second})
    )


def read_one_csv(path: Path, encoding: str, pm_threshold: int) -> pd.DataFrame:
    """Lit un CSV brut et applique les normalisations de format."""
    # float_precision="round_trip" : conversion décimale exacte, indépendante de la version de pandas
    # (le parseur par défaut de pandas 3.0.2 diffère de 3.1.2 au dernier bit sur le CSV du lundi, ce qui suffit à
    # changer la détection exacte des doublons et conflits ; vérifié identique à l'ingestion d'origine).
    df = pd.read_csv(path, encoding=encoding, low_memory=False, float_precision="round_trip")
    df.columns = [c.strip() for c in df.columns]
    df = df.dropna(how="all").reset_index(drop=True)
    df["Label"] = df["Label"].astype(str).str.replace("\x96", "-", regex=False).str.strip()
    df["Timestamp_raw"] = df["Timestamp"].astype(str)
    df["Timestamp"] = parse_timestamp(df["Timestamp"], pm_threshold)
    df["file"] = path.name.split(".")[0]
    df["row_in_file"] = np.arange(len(df), dtype=np.int64)
    return df


def ingest_all(raw_dir: Path, encoding: str = "latin-1", pm_threshold: int = 8) -> pd.DataFrame:
    """Concatène tous les CSV du dossier brut (ordre alphabétique des fichiers)."""
    files = sorted(Path(raw_dir).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"Aucun CSV dans {raw_dir}")
    frames = [read_one_csv(f, encoding, pm_threshold) for f in files]
    df = pd.concat(frames, ignore_index=True)
    df["raw_id"] = np.arange(len(df), dtype=np.int64)
    return df
