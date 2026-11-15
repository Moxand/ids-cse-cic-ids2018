"""ÉTAPE 3 : exploration et visualisations (figures dans reports/figures).
Usage :  python src/explore.py
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from config import *
from utils import slog

df = pd.read_parquet(SAMPLE / "sample.parquet")
feats = feature_cols(df)
print(df.shape, "| variables :", len(feats))

# 1. Effectifs par famille et par étiquette fine (échelle log)
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
df["family"].value_counts().plot.barh(ax=ax[0], logx=True, color="steelblue")
ax[0].set_title("Effectifs par famille (échantillon, échelle log)")
df["Label"].value_counts().plot.barh(ax=ax[1], logx=True, color="indianred")
ax[1].set_title("Effectifs par étiquette fine (échelle log)")
plt.tight_layout(); plt.savefig(FIG / "01_effectifs_classes.png", dpi=150); plt.close()

# 2. Étiquettes x jour
ct = pd.crosstab(df["day"], df["Label"])
fig, ax = plt.subplots(figsize=(14, 5))
sns.heatmap(np.log10(ct + 1), annot=ct, fmt="d", cmap="viridis", cbar_kws={"label": "log10(1+n)"}, ax=ax)
ax.set_title("Nombre de flux par jour et par étiquette (échantillon)")
plt.tight_layout(); plt.savefig(FIG / "02_classes_par_jour.png", dpi=150); plt.close()

# 3. Corrélations
sub = df[feats].sample(min(50_000, len(df)), random_state=SEED)
corr = sub.corr()
fig, ax = plt.subplots(figsize=(12, 10))
sns.heatmap(corr, cmap="coolwarm", center=0, xticklabels=False, yticklabels=False, ax=ax)
ax.set_title("Matrice de corrélation des variables")
plt.tight_layout(); plt.savefig(FIG / "03_correlations.png", dpi=150); plt.close()
upper = corr.abs().where(np.triu(np.ones(corr.shape), k=1).astype(bool))
n_pairs = int((upper > 0.95).sum().sum())
print(f"Paires de variables avec |corr| > 0.95 : {n_pairs}")

# 4. Boxplots de quelques variables par famille (log signé)
wanted = ["Flow Duration", "Tot Fwd Pkts", "TotLen Fwd Pkts", "Flow Byts/s", "Flow IAT Mean", "Pkt Len Mean"]
show = [c for c in wanted if c in feats][:6] or feats[:6]
s2 = df.sample(min(60_000, len(df)), random_state=SEED)
fig, axes = plt.subplots(2, 3, figsize=(18, 9))
for a, c in zip(axes.ravel(), show):
    tmp = pd.DataFrame({"family": s2["family"], "v": slog(s2[c].to_numpy())})
    sns.boxplot(data=tmp, x="family", y="v", ax=a, showfliers=False)
    a.set_title(f"{c} (log signé)"); a.tick_params(axis="x", rotation=45)
plt.tight_layout(); plt.savefig(FIG / "04_boxplots.png", dpi=150); plt.close()

# 5. Projection PCA 2D
s3 = df.sample(min(30_000, len(df)), random_state=SEED)
Z = StandardScaler().fit_transform(slog(s3[feats].to_numpy()))
P = PCA(n_components=2, random_state=SEED).fit_transform(Z)
fig, ax = plt.subplots(figsize=(9, 7))
for fam, g in s3.groupby("family"):
    idx = s3.index.get_indexer(g.index)
    ax.scatter(P[idx, 0], P[idx, 1], s=3, alpha=0.4, label=fam)
ax.legend(markerscale=4); ax.set_title("Projection PCA 2D (log signé + standardisation)")
plt.tight_layout(); plt.savefig(FIG / "05_pca.png", dpi=150); plt.close()

# 6. Statistiques descriptives (tableau pour le rapport)
df[feats].describe().T.to_csv(TAB / "stats_descriptives.csv")
print("Figures écrites dans", FIG)
