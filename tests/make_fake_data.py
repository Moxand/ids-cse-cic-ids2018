"""Crée de FAUSSES données au format CSE-CIC-IDS2018 dans data_test/raw pour tester toute la chaîne
en 2-3 minutes. Usage :  python tests/make_fake_data.py
Puis lancer les scripts avec la variable d'environnement IDS_DATA=data_test (voir le guide)."""
from pathlib import Path
import numpy as np
import pandas as pd

out = Path(__file__).resolve().parents[1] / "data_test" / "raw"
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)
named = ["Dst Port", "Protocol", "Flow Duration", "Tot Fwd Pkts", "Tot Bwd Pkts", "TotLen Fwd Pkts",
         "TotLen Bwd Pkts", "Flow Byts/s", "Flow Pkts/s", "Flow IAT Mean", "Pkt Len Mean"]
others = [f"Feat {i}" for i in range(40)]
cols = named + others

plan = {
    "Wednesday-14-02-2018": ("14/02/2018", {"Benign": 14000, "FTP-BruteForce": 2500, "SSH-Bruteforce": 2500}, True),
    "Thursday-15-02-2018": ("15/02/2018", {"Benign": 14000, "DoS attacks-Hulk": 3000, "DoS attacks-GoldenEye": 1500,
                                           "DDOS attack-HOIC": 3000}, False),
    "Friday-02-03-2018": ("02/03/2018", {"Benign": 14000, "Bot": 3000, "Brute Force -Web": 400,
                                         "SQL Injection": 100, "Infiltration": 900}, False),
}
for i, (day, (date, counts, with_ids)) in enumerate(plan.items()):
    frames = []
    for k, (lab, n) in enumerate(counts.items()):
        shift = 0 if lab == "Benign" else (k + 1)
        X = rng.lognormal(mean=1 + 0.35 * shift, sigma=1.0, size=(n, len(cols)))
        df = pd.DataFrame(X, columns=cols)
        df["Dst Port"] = rng.choice([80, 443, 22, 21, 8080, 53], size=n)
        df["Protocol"] = rng.choice([6, 17], size=n)
        h = rng.integers(8, 17, size=n); m = rng.integers(0, 60, size=n); s = rng.integers(0, 60, size=n)
        df["Timestamp"] = [f"{date} {a:02d}:{b:02d}:{c:02d}" for a, b, c in zip(h, m, s)]
        df["Label"] = lab
        frames.append(df)
    d = pd.concat(frames, ignore_index=True).sample(frac=1, random_state=1).reset_index(drop=True)
    d.loc[rng.choice(len(d), 30, replace=False), "Flow Byts/s"] = np.inf      # valeurs inf
    d.loc[rng.choice(len(d), 30, replace=False), "Flow Pkts/s"] = np.nan      # valeurs NaN
    d = pd.concat([d, d.sample(500, random_state=2)], ignore_index=True)       # doublons
    d.loc[d.index[:5], "Timestamp"] = "2/16/2018 8:31:01 AM"                   # format de date différent
    if with_ids:
        d.insert(0, "Flow ID", "x"); d.insert(1, "Src IP", "1.2.3.4"); d.insert(2, "Src Port", 1234)
        d.insert(3, "Dst IP", "5.6.7.8")
    hdr = pd.DataFrame([{c: c for c in d.columns}])                            # en-tête répété
    d = pd.concat([d.iloc[:2000], hdr, d.iloc[2000:]], ignore_index=True)
    d.columns = [f" {c}" if c == "Label" else c for c in d.columns]            # espaces dans les noms
    d.to_csv(out / f"{day}_TrafficForML_CICFlowMeter.csv", index=False)
    print("écrit", day, len(d))
