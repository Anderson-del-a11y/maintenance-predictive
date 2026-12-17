"""Générateur de données réalistes de maintenance prédictive (capteurs industriels).

Lancer (depuis la racine du dépôt) :
    python src/generate_data.py                      # 30 équipements, 181 jours, graine 42
    python src/generate_data.py --equip 40 --jours 365 --graine 7

Produit (même format que le jeu d'origine, donc compatible avec tout le projet) :
    data/maintenance_predictive.csv   8 colonnes : timestamp, equipment_id, temperature, vibration,
                                      pressure, power, operating_hours, failure_next_24h
    data/equipements.csv              fiche des équipements (type, site, puissance nominale, âge)
    data/evenements_maintenance.csv   journal des pannes et des maintenances préventives

Ce qui rend les données réalistes :
  - cycles jour/nuit, semaine (week-end) et saison chaude/pluvieuse (climat de Douala) ;
  - profils différents par type d'équipement (moteur, pompe, compresseur, ventilateur) et par machine ;
  - bruit autocorrélé, capteurs couplés (charge -> puissance, vibration, température) ;
  - 4 modes de panne (roulement, surchauffe, fuite/pompe, électrique) avec dégradation progressive
    (quelques-unes soudaines), signature différente selon le mode ;
  - fausses alertes : dérives temporaires corrigées par une intervention, sans panne ;
  - arrêts pour réparation (trous dans les données), maintenance préventive, compteur d'heures remis à 1 ;
  - défauts de collecte : valeurs manquantes, pannes de capteur (valeur figée), pics aberrants,
    coupures réseau d'un site, doublons de messages.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
SENS = ["temperature", "vibration", "pressure", "power"]

# type : (temp. de base °C, vibration mm/s, pression bar, puissance kW, sensibilité à la charge)
TYPES = {
    "Moteur":       dict(t=68, v=0.55, p=4.00, w=11.5, ech=1.00),
    "Pompe":        dict(t=62, v=0.48, p=5.20, w=9.0,  ech=0.85),
    "Compresseur":  dict(t=78, v=0.70, p=7.00, w=18.0, ech=1.20),
    "Ventilateur":  dict(t=55, v=0.42, p=1.80, w=6.0,  ech=0.70),
}
SITES = ["Douala-Bonabéri", "Edéa", "Kribi"]
# modes de panne : amplitude max (en fin de dégradation) par capteur, relative ou absolue
MODES = {
    "roulement":   dict(poids=0.35, temp=(8, 16),  vib=(1.6, 4.5), pres=(-0.15, 0.0), pow=(0.8, 2.0)),
    "surchauffe":  dict(poids=0.25, temp=(18, 34), vib=(0.1, 0.5), pres=(-0.1, 0.1),  pow=(1.0, 2.5)),
    "fuite":       dict(poids=0.22, temp=(2, 7),   vib=(0.2, 0.9), pres=(-1.2, -0.5), pow=(-1.0, 1.0)),
    "electrique":  dict(poids=0.18, temp=(4, 10),  vib=(0.1, 0.4), pres=(-0.1, 0.0),  pow=(3.0, 6.5)),
}


def ar1(rng, n, phi, sigma):
    """Bruit autocorrélé (AR(1))."""
    e = rng.normal(0, sigma * np.sqrt(1 - phi ** 2), n)
    x = np.empty(n)
    x[0] = rng.normal(0, sigma)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x


def temps_avant_panne(rng, eta, forme=1.8):
    return eta * rng.weibull(forme)


def simuler_equipement(rng, idx, t, jour_annee, heure, sem, ambiante, params, eta, n_total):
    """Simule un équipement sur n_total heures. Retourne (df_mesures, liste_événements)."""
    n = n_total
    # --- charge de production : jour > nuit, baisse le week-end, variations lentes ---
    cycle = 0.78 + 0.17 * np.sin((heure - 9) / 24 * 2 * np.pi)      # pic en journée
    we = np.where(sem >= 5, 0.82, 1.0)
    charge = np.clip(cycle * we + ar1(rng, n, 0.97, 0.06) + rng.normal(0, 0.02, n), 0.35, 1.15)

    # --- événements : pannes (Weibull) et maintenances préventives, avec arrêts ---
    evts, arrets = [], np.zeros(n, bool)
    cible = np.zeros(n, int)
    op = np.zeros(n)
    sev = {k: np.zeros(n) for k in ("temp", "vib", "pres", "pow")}
    bruit_x = np.ones(n)
    h = int(rng.integers(0, 600))                  # heures de fonctionnement initiales
    pos = 0                                        # position courante (heure simulée)
    premier = True
    prochaine_prev = int(rng.integers(40, 90)) * 24
    while pos < n:
        ttf = temps_avant_panne(rng, eta)
        if premier:
            ttf *= rng.uniform(0.15, 1.0)           # vie résiduelle au démarrage
            premier = False
        ttf = max(ttf, 30)
        fin = pos + int(ttf)
        prev = prochaine_prev if pos < prochaine_prev < fin else None
        if prev is not None:                        # maintenance préventive avant la panne
            fin = prev
        # compteur d'heures sur le segment
        seg = np.arange(pos, min(fin, n))
        op[seg] = h + (seg - pos) + 1
        if prev is not None:
            duree = int(rng.integers(2, 7))
            evts.append(dict(t_idx=fin, type="maintenance_preventive", mode="", duree_arret_h=duree))
            arrets[fin:min(fin + duree, n)] = True
            pos, h = fin + duree, 0
            prochaine_prev = pos + int(rng.integers(55, 100)) * 24
            continue
        # --- panne à l'indice `fin` ---
        mode = rng.choice(list(MODES), p=[m["poids"] for m in MODES.values()])
        soudaine = rng.random() < 0.12
        lead = int(rng.integers(4, 14)) if soudaine else int(rng.integers(40, 170))
        lead = min(lead, fin - pos)
        k = rng.uniform(1.4, 3.0)
        amp = {c: rng.uniform(*MODES[mode][c]) * rng.lognormal(0, 0.15) for c in ("temp", "vib", "pres", "pow")}
        deb = fin - lead
        x = np.arange(max(deb, 0), min(fin + 1, n))
        s = ((x - deb) / max(lead, 1)) ** k
        for c in sev:
            sev[c][x] += s * amp[c]
        bruit_x[x] += 1.5 * s
        cible[max(fin - 24, 0):min(fin, n)] = 1
        duree = int(rng.integers(6, 60))
        evts.append(dict(t_idx=fin, type="panne", mode=mode, duree_arret_h=duree, soudaine=soudaine))
        arrets[fin:min(fin + duree, n)] = True
        pos, h = fin + duree, 0

    # --- fausses alertes : dérive temporaire corrigée sans panne ---
    for _ in range(rng.poisson(n / (24 * 55))):
        d0 = int(rng.integers(0, max(n - 60, 1)))
        L = int(rng.integers(8, 36))
        mode = rng.choice(list(MODES))
        x = np.arange(d0, min(d0 + L, n))
        s = ((x - d0) / L) ** 1.5 * rng.uniform(0.25, 0.55)
        for c in sev:
            sev[c][x] += s * rng.uniform(*MODES[mode][c])

    # --- signaux physiques ---
    amb = ambiante
    temp = (params["t"] + 6.0 * (charge - 0.8) * params["ech"] + 0.35 * (amb - 28)
            + ar1(rng, n, 0.85, 0.9) * bruit_x + sev["temp"])
    vib = (params["v"] * (1 + 0.35 * (charge - 0.8)) * np.exp(ar1(rng, n, 0.7, 0.06) * bruit_x)
           + sev["vib"])
    pres = (params["p"] + 0.25 * (charge - 0.8) + ar1(rng, n, 0.9, 0.05) * bruit_x + sev["pres"])
    pw = (params["w"] * charge ** 1.1 + ar1(rng, n, 0.8, 0.30) * bruit_x + sev["pow"])
    df = pd.DataFrame({"temperature": temp, "vibration": vib, "pressure": pres, "power": pw,
                       "operating_hours": op.astype(int), "failure_next_24h": cible})
    df["t_idx"] = np.arange(n)
    df["arret"] = arrets
    return df, evts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--equip", type=int, default=30)
    ap.add_argument("--jours", type=int, default=181)
    ap.add_argument("--graine", type=int, default=42)
    ap.add_argument("--debut", default="2026-01-01")
    a = ap.parse_args()
    rng = np.random.default_rng(a.graine)

    n_vis = a.jours * 24
    n = n_vis + 48                                  # +48 h simulées pour étiqueter correctement la fin
    t = pd.date_range(a.debut, periods=n, freq="h")
    jour = t.dayofyear.values
    heure = t.hour.values
    sem = t.dayofweek.values
    # température ambiante : cycle jour/nuit + saison (chaud en fév.-avr., plus frais en saison des pluies)
    saison = 29 + 2.2 * np.cos((jour - 75) / 365 * 2 * np.pi)
    jn = 3.2 * np.sin((heure - 9) / 24 * 2 * np.pi)

    fiche, tout, journal = [], [], []
    for i in range(1, a.equip + 1):
        eid = f"MTR-{i:03d}"
        typ = rng.choice(list(TYPES), p=[0.4, 0.25, 0.2, 0.15])
        site = SITES[(i - 1) % len(SITES)]
        P = {k: v * (rng.normal(1, 0.05) if k != "ech" else 1) for k, v in TYPES[typ].items()}
        eta = rng.lognormal(np.log(900), 0.35)        # durée de vie caractéristique (h), variable selon la machine
        amb = saison + jn + ar1(rng, n, 0.95, 0.8) + (1.2 if site == "Douala-Bonabéri" else 0)
        df, ev = simuler_equipement(rng, i, t, jour, heure, sem, amb, P, eta, n)
        age = int(rng.integers(1, 12))
        fiche.append(dict(equipment_id=eid, type=typ, site=site, puissance_nominale_kw=round(P["w"] * 1.25, 1),
                          annee_installation=2026 - age, fabricant=rng.choice(["Siemens", "ABB", "WEG", "Grundfos", "Atlas Copco"])))
        for e in ev:
            if e["t_idx"] < n_vis:
                journal.append(dict(equipment_id=eid, date=t[e["t_idx"]].strftime("%Y-%m-%d %H:%M"),
                                    type=e["type"], mode=e["mode"], duree_arret_h=e["duree_arret_h"],
                                    soudaine=e.get("soudaine", "")))
        df = df[(~df["arret"]) & (df["t_idx"] < n_vis)].copy()   # arrêt = pas de mesure
        df["timestamp"] = t[df["t_idx"].values]
        df["equipment_id"] = eid
        # arrondis comme un vrai capteur
        df["temperature"] = df["temperature"].round(2)
        df["vibration"] = df["vibration"].clip(lower=0.05).round(3)
        df["pressure"] = df["pressure"].clip(lower=0.1).round(2)
        df["power"] = df["power"].clip(lower=0.5).round(2)
        df["site"] = site
        tout.append(df.drop(columns=["arret"]))

    D = pd.concat(tout, ignore_index=True)

    # ---------- défauts de collecte ----------
    # 1. pannes de capteur : valeur figée (flatline) sur plusieurs heures
    for _ in range(int(a.equip * a.jours / 25)):
        e = f"MTR-{rng.integers(1, a.equip + 1):03d}"
        c = rng.choice(SENS)
        d0 = t[int(rng.integers(0, n_vis - 48))]
        L = int(rng.integers(6, 48))
        m = (D.equipment_id == e) & (D.timestamp >= d0) & (D.timestamp < d0 + pd.Timedelta(hours=L))
        if m.sum() > 2:
            D.loc[m, c] = D.loc[m, c].iloc[0]
    # 2. valeurs manquantes : aléatoires + rafales (capteur déconnecté)
    for c in SENS:
        D.loc[rng.random(len(D)) < 0.006, c] = np.nan
    for _ in range(int(a.equip * a.jours / 15)):
        e = f"MTR-{rng.integers(1, a.equip + 1):03d}"
        c = rng.choice(SENS)
        d0 = t[int(rng.integers(0, n_vis - 48))]
        L = int(rng.integers(2, 30))
        D.loc[(D.equipment_id == e) & (D.timestamp >= d0) & (D.timestamp < d0 + pd.Timedelta(hours=L)), c] = np.nan
    # 3. pics aberrants (parasites électriques) : température/vibration/puissance
    nb = int(len(D) * 0.0012)
    ix = rng.choice(len(D), nb, replace=False)
    for j in ix:
        c = rng.choice(["temperature", "vibration", "power"])
        if pd.notna(D.at[j, c]):
            D.at[j, c] = round(D.at[j, c] * rng.uniform(2.0, 3.2), 3) if c != "temperature" else round(rng.uniform(110, 190), 2)
    # 4. coupures réseau : tout un site sans données pendant quelques heures
    for _ in range(int(a.jours / 12)):
        s = rng.choice(SITES)
        d0 = t[int(rng.integers(0, n_vis - 12))]
        L = int(rng.integers(1, 7))
        D = D[~((D.site == s) & (D.timestamp >= d0) & (D.timestamp < d0 + pd.Timedelta(hours=L)))]
    # 5. doublons de messages (ré-émissions)
    dup = D.sample(frac=0.003, random_state=a.graine)
    D = pd.concat([D, dup], ignore_index=True)

    D = D.sort_values(["timestamp", "equipment_id"], kind="stable").reset_index(drop=True)
    D["timestamp"] = D["timestamp"].dt.strftime("%Y-%m-%d %H:%M")
    cols = ["timestamp", "equipment_id", *SENS, "operating_hours", "failure_next_24h"]
    out = BASE / "data"
    out.mkdir(exist_ok=True)
    D[cols].to_csv(out / "maintenance_predictive.csv", index=False)
    pd.DataFrame(fiche).to_csv(out / "equipements.csv", index=False)
    pd.DataFrame(journal).sort_values(["date", "equipment_id"]).to_csv(out / "evenements_maintenance.csv", index=False)
    print(f"{len(D)} lignes | {a.equip} équipements | {a.jours} jours | "
          f"panne<24h : {D.failure_next_24h.mean():.2%} | "
          f"pannes : {sum(j['type'] == 'panne' for j in journal)} | "
          f"manquants : {int(D[SENS].isna().sum().sum())}")


if __name__ == "__main__":
    main()
