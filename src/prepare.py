"""ÉTAPE 1 : lit les CSV bruts par morceaux, nettoie, plafonne et écrit un Parquet par jour.
Usage :  python src/prepare.py          (ajouter --force pour refaire les fichiers déjà convertis)
"""
import sys
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
import json
import numpy as np
import pandas as pd
from config import *

ID_COLS = ["Flow ID", "Src IP", "Src Port", "Dst IP"]   # identifiants : risque de fuite -> supprimés
FORCE = "--force" in sys.argv

files = sorted(RAW.glob("*.csv"))
if not files:
    raise SystemExit(f"Aucun fichier CSV dans {RAW}")

for f in files:
    day = f.name.split("_")[0]
    out = PQ / f"{day}.parquet"
    if out.exists() and not FORCE:
        print(f"[déjà fait] {day}")
        continue
    s = dict(fichier=f.name, lignes_lues=0, entetes_repetes=0, timestamp_invalides=0,
             nan_inf=0, doublons=0)
    parts = []
    for chunk in pd.read_csv(f, chunksize=500_000, low_memory=False):
        chunk.columns = chunk.columns.str.strip()
        s["lignes_lues"] += len(chunk)
        chunk["Label"] = chunk["Label"].astype(str).str.strip()
        bad = chunk["Label"] == "Label"                       # en-tête répété au milieu du fichier
        s["entetes_repetes"] += int(bad.sum())
        chunk = chunk[~bad].drop(columns=[c for c in ID_COLS if c in chunk.columns]).copy()

        # fenêtre temporelle de 10 min (sert à découper train/test sans fuite temporelle)
        ts = pd.to_datetime(chunk["Timestamp"], dayfirst=True, errors="coerce")
        nat = ts.isna()
        if nat.any():                                          # formats de date mélangés
            ts[nat] = pd.to_datetime(chunk.loc[nat, "Timestamp"], format="mixed", errors="coerce")
        chunk["bucket"] = ts.dt.floor("10min").dt.strftime("%Y%m%d%H%M")
        chunk = chunk.drop(columns=["Timestamp"])

        feats = [c for c in chunk.columns if c not in ("Label", "bucket")]
        chunk[feats] = chunk[feats].apply(pd.to_numeric, errors="coerce")
        chunk = chunk.replace([np.inf, -np.inf], np.nan)
        n_before = len(chunk)
        n_ts = int(chunk["bucket"].isna().sum())
        chunk = chunk.dropna()
        s["timestamp_invalides"] += n_ts
        s["nan_inf"] += n_before - len(chunk) - n_ts
        chunk[feats] = chunk[feats].astype("float32")
        parts.append(chunk)

    d = pd.concat(parts, ignore_index=True)
    del parts
    feats = [c for c in d.columns if c not in ("Label", "bucket")]
    n = len(d)
    d = d.drop_duplicates(subset=feats + ["Label"])
    s["doublons"] = n - len(d)
    s["classes_apres_nettoyage"] = {k: int(v) for k, v in d["Label"].value_counts().items()}
    d["day"] = day
    d = cap_per_class(d, "Label", CAP_PER_DAY_LABEL)
    s["classes_apres_plafond"] = {k: int(v) for k, v in d["Label"].value_counts().items()}
    d.to_parquet(out, index=False)
    (PQ / f"{day}.json").write_text(json.dumps(s, indent=2, ensure_ascii=False), encoding="utf-8")
    print(day, {k: v for k, v in s.items() if not k.startswith("classes")}, flush=True)

allstats = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(PQ.glob("*.json"))}
(REPORTS / "stats_nettoyage.json").write_text(json.dumps(allstats, indent=2, ensure_ascii=False),
                                              encoding="utf-8")
print("\nStatistiques de nettoyage écrites dans", REPORTS / "stats_nettoyage.json")
