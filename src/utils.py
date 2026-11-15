"""Modèles et métriques partagés."""
import time
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from lightgbm import LGBMClassifier
from config import SEED


def slog(X):
    """log signé : écrase les queues lourdes (utile pour la régression logistique)."""
    return np.sign(X) * np.log1p(np.abs(X))


def make_models():
    return {
        "RandomForest": RandomForestClassifier(n_estimators=200, n_jobs=-1,
                                               class_weight="balanced", random_state=SEED),
        "LightGBM": LGBMClassifier(n_estimators=300, learning_rate=0.1, class_weight="balanced",
                                   random_state=SEED, n_jobs=-1, verbose=-1),
        "LogReg": Pipeline([("slog", FunctionTransformer(slog)), ("sc", StandardScaler()),
                            ("clf", LogisticRegression(max_iter=300, class_weight="balanced"))]),
    }


def binary_view(y_true, y_pred, benign="Benign"):
    """Vue binaire : FPR = part du trafic Benign classé comme attaque ; TPR = part des attaques détectées."""
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    is_b = yt == benign
    return float((yp[is_b] != benign).mean()), float((yp[~is_b] != benign).mean())


def infer_ms(model, X, n=10000, repeats=3):
    """Temps d'inférence moyen en millisecondes par flux (meilleur de `repeats` mesures)."""
    Xs = X[:n]
    best = 1e9
    for _ in range(repeats):
        t = time.perf_counter()
        model.predict(Xs)
        best = min(best, time.perf_counter() - t)
    return best / len(Xs) * 1000
