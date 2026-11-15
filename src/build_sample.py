"""ÉTAPE 2 : assemble les jours, déduplique, regroupe en familles, échantillonne, découpe train/test.
Usage :  python src/build_sample.py
Produit deux découpages :
  - train/test              : découpe par FENÊTRES TEMPORELLES (protocole honnête, sans fuite entre flux voisins)
  - train_naive/test_naive  : découpe aléatoire stratifiée (protocole naïf, pour montrer l'optimisme)
"""
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from config import *

files = sorted(PQ.glob("*.parquet"))
if not files:
    raise SystemExit("Lancez d'abord : python src/prepare.py")
dfs = [pd.read_parquet(f) for f in files]
common = [c for c in dfs[0].columns if all(c in d.columns for d in dfs)]
missing = set().union(*[set(d.columns) for d in dfs]) - set(common)
if missing:
    print("ATTENTION - colonnes absentes de certains fichiers, ignorées :", missing)
df = pd.concat([d[common] for d in dfs], ignore_index=True)
del dfs

df["family"] = df["Label"].map(to_family)
feats = feature_cols(df)
stats = {"lignes_avant_dedup_global": len(df)}

# Étiquettes fines x jour (utile pour le rapport)
pd.crosstab(df["day"], df["Label"]).to_csv(TAB / "classes_par_jour.csv")
df["Label"].value_counts().to_csv(TAB / "classes_etiquettes_fines.csv")

# Doublons entre fichiers, et conflits d'étiquettes (mêmes variables, étiquettes différentes)
n_dup_feats = df.duplicated(subset=feats, keep=False).sum()
n_dup_all = df.duplicated(subset=feats + ["Label"], keep=False).sum()
stats["lignes_impliquees_conflits_etiquettes"] = int(n_dup_feats - n_dup_all)
df = df.drop_duplicates(subset=feats).reset_index(drop=True)
stats["lignes_apres_dedup_global"] = len(df)

# Familles trop rares -> écartées (à justifier dans le rapport)
fam_counts = df["family"].value_counts()
stats["familles_avant_filtre"] = {k: int(v) for k, v in fam_counts.items()}
rares = fam_counts[fam_counts < MIN_FAMILY_ROWS].index.tolist()
if rares:
    print("Familles écartées (trop rares) :", rares)
df = df[~df["family"].isin(rares)]
stats["familles_ecartees"] = rares

df = cap_per_class(df, "family", CAP_PER_FAMILY)
stats["familles_dans_echantillon"] = {k: int(v) for k, v in df["family"].value_counts().items()}
print("\nÉchantillon final :\n", df["family"].value_counts(), "\n")
df.to_parquet(SAMPLE / "sample.parquet", index=False)

# Découpage honnête : groupes = fenêtres de 10 minutes.
# Les attaques sont concentrées sur peu de fenêtres : un seul tirage peut être très déséquilibré.
# On essaie SPLIT_TRIES tirages et on garde celui dont la part de test est la plus proche de 20 % pour TOUTES les familles.
codes_fam, _ = pd.factorize(df["family"])
codes_grp = pd.factorize(df["bucket"])[0]
fam_tot = np.bincount(codes_fam)
best = None
for seed in range(SPLIT_TRIES):
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for tr_i, te_i in sgkf.split(np.zeros(len(df)), codes_fam, groups=codes_grp):
        share = np.bincount(codes_fam[te_i], minlength=len(fam_tot)) / fam_tot
        score = float(np.abs(share - 0.2).max())
        if best is None or score < best[0]:
            best = (score, tr_i, te_i, seed)
score, tr_idx, te_idx, seed_used = best
print(f"Découpage temporel retenu : seed={seed_used}, écart maximal à 20 % de test = {score:.3f}")
stats["split_seed"] = seed_used
stats["split_ecart_max_a_20pct"] = round(score, 4)
stats["fenetres_10min_par_famille"] = {k: int(v) for k, v in df.groupby("family")["bucket"].nunique().items()}
print("Nombre de fenêtres de 10 min par famille :", stats["fenetres_10min_par_famille"])
train, test = df.iloc[tr_idx], df.iloc[te_idx]
train.to_parquet(SAMPLE / "train.parquet", index=False)
test.to_parquet(SAMPLE / "test.parquet", index=False)

# Découpage naïf : aléatoire stratifié
tr_n, te_n = train_test_split(df, test_size=0.2, stratify=df["family"], random_state=SEED)
tr_n.to_parquet(SAMPLE / "train_naive.parquet", index=False)
te_n.to_parquet(SAMPLE / "test_naive.parquet", index=False)

summary = pd.DataFrame({"train": train["family"].value_counts(), "test": test["family"].value_counts(),
                        "train_naive": tr_n["family"].value_counts(),
                        "test_naive": te_n["family"].value_counts()}).fillna(0).astype(int)
summary.to_csv(TAB / "repartition_train_test.csv")
print("Répartition train/test :\n", summary, "\n")
for fam in summary.index:
    if summary.loc[fam, "train"] == 0 or summary.loc[fam, "test"] == 0:
        print(f"ATTENTION : la famille {fam} est absente du train ou du test (découpage temporel).")

(REPORTS / "stats_build_sample.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False),
                                                 encoding="utf-8")
print(json.dumps(stats, indent=2, ensure_ascii=False))
