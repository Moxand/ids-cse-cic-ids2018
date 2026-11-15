"""ÉTAPE 5 : comparaison de 3 algorithmes + 3 stratégies de déséquilibre, par validation croisée
(5 plis, groupés par fenêtre temporelle). Sur le TRAIN uniquement.
Usage :  python src/compare_models.py          (rapide : sous-échantillon de 100 000 lignes)
         python src/compare_models.py --full   (complet : plus long)
"""
import warnings
warnings.filterwarnings("ignore")
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier
from config import *
from utils import make_models

FULL = "--full" in sys.argv
FEATS = load_features()
train = pd.read_parquet(SAMPLE / "train.parquet")
if not FULL:
    train = train.sample(min(100_000, len(train)), random_state=SEED)
X, y, groups = train[FEATS].to_numpy(), train["family"].to_numpy(), train["bucket"].to_numpy()
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
scoring = ["accuracy", "f1_macro", "precision_macro", "recall_macro", "f1_weighted"]


def run(name, est, store):
    r = cross_validate(est, X, y, groups=groups, cv=cv, scoring=scoring, n_jobs=1, error_score=np.nan)
    row = {"config": name}
    for k in scoring:
        v = r[f"test_{k}"]
        row[k] = f"{np.nanmean(v):.4f} ± {np.nanstd(v):.4f}"
    row["temps_fit_s"] = round(float(np.mean(r["fit_time"])), 1)
    row["temps_predict_s"] = round(float(np.mean(r["score_time"])), 1)
    store.append(row)
    print(row, flush=True)


# Partie 1 : 3 algorithmes (class_weight='balanced')
res_models = []
for name, model in make_models().items():
    run(name, model, res_models)
pd.DataFrame(res_models).to_csv(TAB / "cv_algorithmes.csv", index=False)

# Partie 2 : stratégies de déséquilibre avec LightGBM
counts = pd.Series(y).value_counts()
smote_target = {c: 5000 for c, n in counts.items() if n < 3000}
res_imb = []
run("LightGBM - rien", LGBMClassifier(n_estimators=300, random_state=SEED, n_jobs=-1, verbose=-1), res_imb)
run("LightGBM - class_weight", LGBMClassifier(n_estimators=300, class_weight="balanced",
                                              random_state=SEED, n_jobs=-1, verbose=-1), res_imb)
if smote_target:
    smote_pipe = ImbPipeline([
        ("smote", SMOTE(sampling_strategy=smote_target, k_neighbors=3, random_state=SEED)),
        ("clf", LGBMClassifier(n_estimators=300, random_state=SEED, n_jobs=-1, verbose=-1))])
    run("LightGBM - SMOTE (dans chaque pli)", smote_pipe, res_imb)
pd.DataFrame(res_imb).to_csv(TAB / "cv_desequilibre.csv", index=False)
print("\nTableaux écrits dans", TAB)
