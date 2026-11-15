"""ÉTAPE 6 : évaluation finale sur le jeu de TEST (orientée sécurité), pour les deux protocoles.
Usage :  python src/evaluate.py
"""
import warnings
warnings.filterwarnings("ignore")
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (classification_report, average_precision_score, ConfusionMatrixDisplay,
                             f1_score, accuracy_score)
from sklearn.preprocessing import label_binarize
from config import *
from utils import make_models, binary_view, infer_ms

FEATS = load_features()
rows = []
protocols = {"groupe_temps": ("train", "test"), "aleatoire": ("train_naive", "test_naive")}
for tag, (ftr, fte) in protocols.items():
    tr = pd.read_parquet(SAMPLE / f"{ftr}.parquet")
    te = pd.read_parquet(SAMPLE / f"{fte}.parquet")
    Xtr, ytr = tr[FEATS].to_numpy(), tr["family"].to_numpy()
    Xte, yte = te[FEATS].to_numpy(), te["family"].to_numpy()
    for name, model in make_models().items():
        t0 = time.perf_counter()
        model.fit(Xtr, ytr)
        fit_s = time.perf_counter() - t0
        pred, proba = model.predict(Xte), model.predict_proba(Xte)
        classes = list(model.classes_)
        Yb = label_binarize(yte, classes=classes)
        ap = {c: average_precision_score(Yb[:, i], proba[:, i]) for i, c in enumerate(classes) if Yb[:, i].sum() > 0}
        fpr, tpr = binary_view(yte, pred)

        rep = pd.DataFrame(classification_report(yte, pred, output_dict=True, zero_division=0)).T
        rep["pr_auc"] = pd.Series(ap)
        rep.to_csv(TAB / f"classes_{tag}_{name}.csv")

        fig, ax = plt.subplots(figsize=(9, 8))
        ConfusionMatrixDisplay.from_predictions(yte, pred, normalize="true", xticks_rotation=45,
                                                values_format=".2f", cmap="Blues", ax=ax)
        ax.set_title(f"Matrice de confusion normalisée - {name} ({tag})")
        plt.tight_layout(); plt.savefig(FIG / f"07_confusion_{tag}_{name}.png", dpi=150); plt.close()

        rows.append({"protocole": tag, "modele": name,
                     "accuracy": accuracy_score(yte, pred),
                     "f1_macro": f1_score(yte, pred, average="macro"),
                     "pr_auc_macro": float(np.mean(list(ap.values()))),
                     "taux_faux_positifs_Benign": fpr,
                     "taux_detection_attaques": tpr,
                     "ms_par_flux": infer_ms(model, Xte),
                     "temps_entrainement_s": fit_s})
        print(rows[-1], flush=True)
        if tag == "groupe_temps" and name == "LightGBM":
            joblib.dump(model, MODELS / "lightgbm_final.joblib")

res = pd.DataFrame(rows)
res.to_csv(TAB / "resultats_finaux.csv", index=False)
print("\n", res.round(4).to_string(index=False))
