"""Configuration commune à tous les scripts."""
import os
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Pour tester avec des données factices : définir la variable d'environnement IDS_DATA=data_test
DATA = Path(os.environ.get("IDS_DATA", ROOT / "data"))
if not DATA.is_absolute():
    DATA = ROOT / DATA
RAW, PQ, SAMPLE, MODELS = DATA / "raw", DATA / "parquet", DATA / "sample", DATA / "models"
REPORTS = ROOT / "reports" if "IDS_DATA" not in os.environ else DATA / "reports"
FIG, TAB = REPORTS / "figures", REPORTS / "tables"
for p in (RAW, PQ, SAMPLE, MODELS, FIG, TAB):
    p.mkdir(parents=True, exist_ok=True)

SEED = 42
CAP_PER_DAY_LABEL = 100_000   # max de lignes gardées par (jour, étiquette) dans prepare.py
CAP_PER_FAMILY = 40_000       # max de lignes par famille dans l'échantillon final
SPLIT_TRIES = 40             # nb de découpages temporels essayés (on garde le plus équilibré)
MIN_FAMILY_ROWS = 300         # une famille avec moins de lignes est écartée (et justifiée dans le rapport)
FEATURE_SET = "top30"         # jeu de variables utilisé : "brut", "filtre", "top30" ou "top15"
NON_FEATURES = ["Label", "family", "day", "bucket"]


def to_family(label: str) -> str:
    """Regroupe les étiquettes fines de CSE-CIC-IDS2018 en familles d'attaques."""
    l = str(label).lower()
    if l == "benign":
        return "Benign"
    if "ddos" in l:
        return "DDoS"
    if "dos" in l:
        return "DoS"
    if "bot" in l:
        return "Bot"
    if "ftp" in l or "ssh" in l:
        return "BruteForce"
    if "web" in l or "xss" in l or "sql" in l:
        return "WebAttack"
    if "infil" in l:
        return "Infiltration"
    return str(label)


def feature_cols(df):
    return [c for c in df.columns if c not in NON_FEATURES]


def cap_per_class(df, col, cap):
    """Garde au plus `cap` lignes (tirées au hasard) pour chaque valeur de `col`."""
    return df.sample(frac=1, random_state=SEED).groupby(col).head(cap).reset_index(drop=True)


def load_features():
    return json.loads((SAMPLE / "features.json").read_text(encoding="utf-8"))[FEATURE_SET]
