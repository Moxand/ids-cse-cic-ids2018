"""ÉTAPE 7 : analyse critique (scores trop beaux, dépendance aux variables, robustesse, déploiement).
Usage :  python src/analyse_critique.py
"""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, confusion_matrix, classification_report
from config import *
from utils import make_models, binary_view

FEATS = load_features()
tr = pd.read_parquet(SAMPLE / "train.parquet")
te = pd.read_parquet(SAMPLE / "test.parquet")
ytr, yte = tr["family"].to_numpy(), te["family"].to_numpy()


def fit_eval(cols):
    m = make_models()["LightGBM"].fit(tr[cols].to_numpy(), ytr)
    p = m.predict(te[cols].to_numpy())
    fpr, tpr = binary_view(yte, p)
    return m, p, f1_score(yte, p, average="macro"), fpr, tpr


# 1. Modèle de base + classes avec F1 >= 0.99 (à expliquer !)
base, pred, f1b, fprb, tprb = fit_eval(FEATS)
rep = pd.DataFrame(classification_report(yte, pred, output_dict=True, zero_division=0)).T
suspect = rep[(rep["f1-score"] >= 0.99) & rep.index.isin(set(yte))]
print("Classes avec F1 >= 0.99 (à vérifier et expliquer) :", list(suspect.index))

# 2. Ablation : que se passe-t-il sans les variables les plus importantes ?
order = pd.Series(base.feature_importances_, index=FEATS).sort_values(ascending=False)
rows = [{"scenario": "toutes les variables", "f1_macro": f1b, "FPR": fprb, "TPR": tprb}]
for k in (1, 3, 5):
    cols = [c for c in FEATS if c not in order.index[:k]]
    _, _, f1k, fk, tk = fit_eval(cols)
    rows.append({"scenario": f"sans le top-{k} : {', '.join(order.index[:k])}", "f1_macro": f1k, "FPR": fk, "TPR": tk})
ports = [c for c in ("Dst Port", "Protocol") if c in FEATS]
if ports:
    _, _, f1p, fp, tp = fit_eval([c for c in FEATS if c not in ports])
    rows.append({"scenario": f"sans {', '.join(ports)}", "f1_macro": f1p, "FPR": fp, "TPR": tp})
abl = pd.DataFrame(rows)
abl.to_csv(TAB / "ablation_variables.csv", index=False)
print("\nAblation :\n", abl.round(4).to_string(index=False))

# 3. Robustesse au bruit (bruit gaussien proportionnel à l'écart-type de chaque variable)
rng = np.random.default_rng(SEED)
Xte = te[FEATS].to_numpy().astype("float64")
sd = tr[FEATS].to_numpy().std(axis=0)
rows = []
for sigma in (0.0, 0.05, 0.1, 0.2, 0.5):
    Xn = Xte + rng.normal(0, 1, Xte.shape) * sigma * sd
    pn = base.predict(Xn)
    fpr, tpr = binary_view(yte, pn)
    rows.append({"sigma": sigma, "f1_macro": f1_score(yte, pn, average="macro"), "FPR": fpr, "TPR": tpr})
noise = pd.DataFrame(rows)
noise.to_csv(TAB / "robustesse_bruit.csv", index=False)
print("\nRobustesse au bruit :\n", noise.round(4).to_string(index=False))

# 4. Confusions principales (faux positifs / faux négatifs)
classes = sorted(set(yte) | set(pred))
cm = confusion_matrix(yte, pred, labels=classes)
conf = [{"vrai": classes[i], "predit": classes[j], "n": int(cm[i, j]),
         "part_de_la_classe": cm[i, j] / cm[i].sum()}
        for i in range(len(classes)) for j in range(len(classes)) if i != j and cm[i, j] > 0]
conf = pd.DataFrame(conf).sort_values("n", ascending=False).head(15)
conf.to_csv(TAB / "confusions_principales.csv", index=False)
print("\nConfusions principales :\n", conf.round(4).to_string(index=False))

# 5. Pourquoi le taux de faux positifs est LE problème : précision réelle selon la prévalence des attaques
rows = []
for pi in (0.5, 0.1, 0.01, 0.001, 0.0001):
    denom = tprb * pi + fprb * (1 - pi)
    rows.append({"proportion_attaques": pi,
                 "precision_reelle": tprb * pi / denom if denom > 0 else np.nan,
                 "fausses_alertes_par_million_de_flux": fprb * (1 - pi) * 1_000_000})
prev = pd.DataFrame(rows)
prev.to_csv(TAB / "precision_selon_prevalence.csv", index=False)
print(f"\nFPR={fprb:.5f}, TPR={tprb:.5f}\n", prev.to_string(index=False))
print("\nTableaux écrits dans", TAB)
