# IDS multi-classes sur CSE-CIC-IDS2018

Projet de TP - module « Machine Learning pour la sécurité des réseaux » (Sujet 1 : système de détection d'intrusions).
Binôme : Oughlis Mohand Arab et Saidani Rabah - Remise : 24/12/2026.

## Données
Dataset CSE-CIC-IDS2018 (CIC / Université du Nouveau-Brunswick et CSE), fichiers « Processed Traffic Data for ML Algorithms ».
Non versionné (7 Go). À placer dans `data/raw/` (un CSV par jour).

## Installation
```
python -m venv .venv
.venv\Scripts\activate          # Linux/Mac : source .venv/bin/activate
pip install -r requirements.txt
```

## Reproduction (dans l'ordre, depuis la racine du projet)
| Étape | Commande | Produit |
|---|---|---|
| 1. Nettoyage (CSV -> Parquet) | `python src/prepare.py` | `data/parquet/`, `reports/stats_nettoyage.json` |
| 2. Échantillon + découpages | `python src/build_sample.py` | `data/sample/*.parquet`, tableaux de répartition |
| 3. Exploration | `python src/explore.py` | `reports/figures/01..05` |
| 4. Sélection de variables | `python src/select_features.py` | `data/sample/features.json`, figure 06 |
| 5. Comparaison des modèles (CV) | `python src/compare_models.py` | `reports/tables/cv_*.csv` |
| 6. Évaluation sur le test | `python src/evaluate.py` | `reports/tables/resultats_finaux.csv`, figures 07 |
| 7. Analyse critique | `python src/analyse_critique.py` | `reports/tables/ablation*.csv`, etc. |

Test rapide avec de fausses données : `python tests/make_fake_data.py` puis lancer les scripts avec `IDS_DATA=data_test`.

## Choix méthodologiques principaux
- Suppression des identifiants (Flow ID, IP, ports source) pour éviter la fuite de données.
- Déduplication avant tout découpage ; vérification des conflits d'étiquettes.
- Regroupement des étiquettes fines en familles (voir `to_family` dans `src/config.py`).
- Découpage train/test par fenêtres temporelles de 10 minutes (pas de flux voisins des deux côtés) ;
  comparaison avec un découpage aléatoire naïf pour mesurer l'optimisme.
- Normalisation et SMOTE uniquement à l'intérieur des plis de validation croisée.

## Sources et citations
Voir `CITATIONS.md`.
