"""ÉTAPE 4 : sélection de variables (sur le TRAIN uniquement).
Usage :  python src/select_features.py
Écrit data/sample/features.json (jeux : brut, filtre, top30, top15) et le tableau de comparaison.
"""
import warnings
warnings.filterwarnings("ignore")
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from lightgbm import LGBMClassifier
from config import *

train = pd.read_parquet(SAMPLE / "train.parquet")
brut = feature_cols(train)

# 1. variables constantes
const = [c for c in brut if train[c].nunique() <= 1]
f1 = [c for c in brut if c not in const]
# 2. variables très corrélées (|corr| > 0.95) : on garde la première de chaque paire
corr = train[f1].sample(min(100_000, len(train)), random_state=SEED).corr().abs()
upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
drop_corr = [c for c in upper.columns if (upper[c] > 0.95).any()]
filtre = [c for c in f1 if c not in drop_corr]
print(f"brut={len(brut)} | constantes={len(const)} | corrélées supprimées={len(drop_corr)} | filtre={len(filtre)}")

# 3. classement par importance (Random Forest) et information mutuelle
sub = train.sample(min(80_000, len(train)), random_state=SEED)
rf = RandomForestClassifier(n_estimators=100, n_jobs=-1, class_weight="balanced", random_state=SEED)
rf.fit(sub[filtre].to_numpy(), sub["family"].to_numpy())
imp = pd.Series(rf.feature_importances_, index=filtre).sort_values(ascending=False)
sub_mi = sub.sample(min(20_000, len(sub)), random_state=SEED)
mi = pd.Series(mutual_info_classif(sub_mi[filtre].to_numpy(), pd.factorize(sub_mi["family"])[0],
                                   random_state=SEED), index=filtre).sort_values(ascending=False)
pd.DataFrame({"importance_RF": imp, "information_mutuelle": mi}).sort_values(
    "importance_RF", ascending=False).to_csv(TAB / "importance_variables.csv")

fig, ax = plt.subplots(figsize=(8, 7))
imp.head(20)[::-1].plot.barh(ax=ax, color="steelblue")
ax.set_title("Top 20 - importance (Random Forest)")
plt.tight_layout(); plt.savefig(FIG / "06_importance_variables.png", dpi=150); plt.close()

sets = {"brut": brut, "filtre": filtre, "top30": list(imp.index[:30]), "top15": list(imp.index[:15])}
(SAMPLE / "features.json").write_text(json.dumps(sets, indent=2, ensure_ascii=False), encoding="utf-8")

# 4. comparaison des jeux de variables (CV par fenêtres temporelles, LightGBM)
cv_sub = train.sample(min(100_000, len(train)), random_state=SEED)
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
rows = []
for name, cols in sets.items():
    clf = LGBMClassifier(n_estimators=150, class_weight="balanced", random_state=SEED, n_jobs=-1, verbose=-1)
    sc = cross_val_score(clf, cv_sub[cols].to_numpy(), cv_sub["family"].to_numpy(), cv=cv,
                         groups=cv_sub["bucket"].to_numpy(), scoring="f1_macro")
    rows.append({"jeu": name, "n_variables": len(cols), "f1_macro_moy": sc.mean(), "f1_macro_std": sc.std()})
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(TAB / "comparaison_jeux_variables.csv", index=False)
print("\nJeu retenu par défaut dans config.py :", FEATURE_SET)
