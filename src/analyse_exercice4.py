"""Exercice 4 — Questions d'analyse (TP Cloud / Big Data / Maintenance prédictive)

Lancer :  python analyse_exercice4.py [chemin_du_csv]
Par défaut : data/maintenance_predictive.csv.

Produit :
  - un rapport texte (affiché + resultats_ex4/rapport.txt)
  - resultats_ex4/profil_avant_panne.html  (Q1)
  - resultats_ex4/*.csv                    (tableaux Q1 à Q5)

Dépendances : pandas, numpy, plotly, scikit-learn
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

warnings.filterwarnings("ignore")

from commun import BASE, CSV_DEFAUT

CSV = Path(sys.argv[1]) if len(sys.argv) > 1 else CSV_DEFAUT
OUT = BASE / "resultats_ex4"
OUT.mkdir(exist_ok=True)

SENS = ["temperature", "vibration", "pressure", "power"]
TARGET = "failure_next_24h"
H = 72                      # heures avant la panne pour Q1
C_FN, C_FP = 10.0, 1.0      # coûts relatifs (à adapter) : manquer une panne vs fausse alerte

REPORT: list[str] = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    REPORT.append(s)


def title(t):
    say("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


# ───────────────────────── Données ─────────────────────────
def load() -> pd.DataFrame:
    df = pd.read_csv(CSV, parse_dates=["timestamp"])
    n0 = len(df)
    df = (df.drop_duplicates(["equipment_id", "timestamp"])
            .sort_values(["equipment_id", "timestamp"]).reset_index(drop=True))
    say(f"Fichier : {CSV.name} | {n0} lignes ({n0 - len(df)} doublons écartés) | "
        f"{df['equipment_id'].nunique()} équipements | "
        f"{df['timestamp'].min():%Y-%m-%d} → {df['timestamp'].max():%Y-%m-%d}")
    say(f"Valeurs manquantes : {int(df[SENS].isna().sum().sum())} | "
        f"taux « panne < 24 h » : {df[TARGET].mean():.2%}")
    return df


def runs(y):
    d = np.diff(np.r_[0, np.asarray(y).astype(int), 0])
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1))


def events(g):
    """Dernière ligne de chaque période à risque = instant de la panne."""
    return [b for _, b in runs(g[TARGET])]


# ───────────────────────── Q1 : tendance avant les pannes ─────────────────────────
def q1(df):
    title("Q1 — Existe-t-il une tendance avant les pannes ?")
    curves = {s: [] for s in SENS}
    for _, g in df.groupby("equipment_id"):
        g = g.reset_index(drop=True)
        for i in events(g):
            idx = np.arange(i - H, i + 1)
            ok = idx >= 0
            for s in SENS:
                v = g[s].to_numpy(float)
                curves[s].append(np.where(ok, v[np.clip(idx, 0, None)], np.nan))
    n_ev = len(curves[SENS[0]])
    if n_ev == 0:
        say("Aucune panne détectée dans les données : impossible d'étudier une tendance.")
        return
    say(f"{n_ev} pannes détectées. Référence = de −{H} h à −{H - 23} h ; zone à risque = les 24 h avant la panne.")

    rows = []
    prof = {"heures_avant_panne": list(range(-H, 1))}
    fig = make_subplots(rows=len(SENS), cols=1, shared_xaxes=True, subplot_titles=SENS)
    x = list(range(-H, 1))
    for r, s in enumerate(SENS, 1):
        M = np.vstack(curves[s])
        mean = np.nanmean(M, axis=0)
        ref_ev = np.nanmean(M[:, :24], axis=1)
        risk_ev = np.nanmean(M[:, -24:], axis=1)
        ref, risk = np.nanmean(ref_ev), np.nanmean(risk_ev)
        normal = df.loc[df[TARGET] == 0, s]
        pos = df.loc[df[TARGET] == 1, s]
        pooled = np.sqrt((normal.var() + pos.var()) / 2)
        rows.append({
            "capteur": s,
            "moyenne_reference": ref,
            "moyenne_24h_avant_panne": risk,
            "variation_%": 100 * (risk - ref) / abs(ref) if ref else np.nan,
            "%_pannes_en_hausse": 100 * np.nanmean(risk_ev > ref_ev),
            "d_cohen(risque vs normal)": (pos.mean() - normal.mean()) / pooled if pooled else np.nan,
        })
        fig.add_scatter(x=x, y=mean, name=s, showlegend=False, row=r, col=1)
        prof[s] = mean
    pd.DataFrame(prof).to_csv(OUT / "q1_profil.csv", index=False)
    T = pd.DataFrame(rows).round(3)
    say(T.to_string(index=False))
    T.to_csv(OUT / "q1_tendance.csv", index=False)
    fig.update_layout(height=250 * len(SENS) + 60, title=f"Profil moyen avant panne ({n_ev} pannes)")
    fig.write_html(OUT / "profil_avant_panne.html")

    strong = T[(T["d_cohen(risque vs normal)"].abs() >= 0.5) | (T["variation_%"].abs() >= 5)]
    if len(strong):
        say("\n→ Tendance visible sur : " + ", ".join(strong["capteur"]) +
            " (|d| ≥ 0,5 ou variation ≥ 5 %).")
    else:
        say("\n→ Pas de tendance nette : les capteurs bougent peu avant les pannes.")
    say("(Graphique : resultats_ex4/profil_avant_panne.html)")


# ───────────────────────── Q2 : variables corrélées au risque ─────────────────────────
def add_features(df):
    d = df.copy()
    grp = d.groupby("equipment_id")
    for s in SENS:
        d[s] = grp[s].transform(lambda v: v.ffill())   # passé uniquement : pas de fuite
    d[SENS] = d[SENS].fillna(d[SENS].median())
    grp = d.groupby("equipment_id")
    for s in SENS:
        d[f"{s}_moy24"] = grp[s].transform(lambda v: v.rolling(24, min_periods=1).mean())
        d[f"{s}_std24"] = grp[s].transform(lambda v: v.rolling(24, min_periods=2).std())
        d[f"{s}_delta24"] = d[s] - grp[s].shift(24)
    feats = [c for c in d.columns if c not in ("timestamp", "equipment_id", TARGET)]
    d[feats] = d[feats].fillna(0)
    return d, feats


def q2(df, D, feats):
    title("Q2 — Quelles variables sont les plus corrélées au risque ?")
    base = SENS + ["operating_hours"]
    P = D[base + [TARGET]].corr(method="pearson")[TARGET].drop(TARGET)
    S = D[base + [TARGET]].corr(method="spearman")[TARGET].drop(TARGET)
    T = pd.DataFrame({"pearson": P, "spearman": S}).sort_values("pearson", key=abs, ascending=False)
    say("Variables brutes (corrélation avec failure_next_24h) :")
    say(T.round(3).to_string())
    F = D[feats + [TARGET]].corr(method="spearman")[TARGET].drop(TARGET).sort_values(key=abs, ascending=False)
    say("\nTop 8 des variables dérivées (fenêtres glissantes 24 h, Spearman) :")
    say(F.head(8).round(3).to_string())
    pd.concat([T, F.rename("spearman_derivees")], axis=1).to_csv(OUT / "q2_correlations.csv")
    say("\nCorrélation entre capteurs (Pearson) :")
    say(D[SENS].corr().round(2).to_string())
    top = F.index[0]
    say(f"\n→ Variable la plus liée au risque : {top} (ρ = {F.iloc[0]:+.3f}).")
    say("Rappel : corrélation ≠ causalité ; une corrélation faible n'exclut pas un lien non linéaire.")


# ───────────────────────── Q3 : profils par équipement ─────────────────────────
def q3(df):
    title("Q3 — Les équipements ont-ils des profils différents ?")
    g = df.groupby("equipment_id")
    T = g[SENS].mean().round(2)
    T["taux_risque_%"] = (100 * g[TARGET].mean()).round(2)
    T["nb_pannes"] = [len(events(x.reset_index(drop=True))) for _, x in g]
    T["heures_max"] = g["operating_hours"].max()
    say(T.to_string())
    T.to_csv(OUT / "q3_profils_equipements.csv")
    say("\nPart de variance expliquée par l'équipement (η²) : 0,01 faible · 0,06 moyen · 0,14 fort")
    for s in SENS:
        v = df[s].dropna()
        total = ((v - v.mean()) ** 2).sum()
        between = (df.loc[v.index].groupby("equipment_id")[s].transform("mean") - v.mean()).pow(2).sum()
        eta = between / total if total else np.nan
        say(f"  {s:<12} η² = {eta:.3f}")
    say("\n→ Si η² est élevé, les équipements ont des niveaux « normaux » différents : "
        "normaliser par équipement (z-score) ou ajouter equipment_id comme variable.")


# ───────────────────────── Q4 / Q5 : coûts + stabilité dans le temps ─────────────────────────
def q4_q5(df, D, feats):
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import (average_precision_score, confusion_matrix,
                                     f1_score, precision_score, recall_score, roc_auc_score)
    except ImportError:
        title("Q4 / Q5")
        say("scikit-learn absent : `pip install scikit-learn` pour les parties Q4 et Q5.")
        return

    t = D["timestamp"]
    c1, c2 = t.quantile(0.6), t.quantile(0.8)
    tr, va, te = D[t <= c1], D[(t > c1) & (t <= c2)], D[t > c2]
    if te[TARGET].nunique() < 2 or tr[TARGET].nunique() < 2 or va[TARGET].nunique() < 2:
        title("Q4 / Q5")
        say("Une des périodes (train / validation / test) ne contient qu'une classe : évaluation impossible.")
        return

    model = RandomForestClassifier(n_estimators=200, min_samples_leaf=5, n_jobs=-1,
                                   class_weight="balanced_subsample", random_state=0)
    model.fit(tr[feats], tr[TARGET])
    p_va, p_te = model.predict_proba(va[feats])[:, 1], model.predict_proba(te[feats])[:, 1]

    # ── Q4 : coût FN vs FP ──
    title("Q4 — Coût d'un faux négatif (FN) par rapport à un faux positif (FP)")
    say("Faux négatif = panne non détectée → arrêt non planifié, réparation en urgence, perte de production,\n"
        "  risque sécurité. Faux positif = fausse alerte → inspection ou maintenance inutile.\n"
        "En maintenance, un FN coûte généralement 5 à 50 fois plus qu'un FP : on privilégie donc le RECALL.")
    say(f"\nHypothèse de travail (à justifier avec l'entreprise) : coût(FN) = {C_FN:g} × coût(FP).")
    say(f"Seuil théorique si les probabilités sont calibrées : C_FP/(C_FP+C_FN) = {C_FP / (C_FP + C_FN):.3f}")

    def cost(y, p, thr):
        tn, fp, fn, tp = confusion_matrix(y, (p >= thr).astype(int), labels=[0, 1]).ravel()
        return C_FN * fn + C_FP * fp, fn, fp

    grid = np.linspace(0.02, 0.98, 49)
    best = grid[int(np.argmin([cost(va[TARGET], p_va, g)[0] for g in grid]))]
    pd.DataFrame({"seuil": grid, "coût_test": [cost(te[TARGET], p_te, g)[0] for g in grid],
                  "coût_validation": [cost(va[TARGET], p_va, g)[0] for g in grid]}).to_csv(OUT / "q4_courbe_seuil.csv", index=False)
    rows = []
    for name, thr in [("seuil 0,5", 0.5), (f"seuil optimisé sur validation ({best:.2f})", best)]:
        c, fn, fp = cost(te[TARGET], p_te, thr)
        rows.append({"stratégie": name, "FN": fn, "FP": fp, "coût_total": c})
    n_pos, n_neg = int(te[TARGET].sum()), int((te[TARGET] == 0).sum())
    rows.append({"stratégie": "ne rien prédire (baseline)", "FN": n_pos, "FP": 0, "coût_total": C_FN * n_pos})
    rows.append({"stratégie": "tout alerter", "FN": 0, "FP": n_neg, "coût_total": C_FP * n_neg})
    say("\nCoût sur la période de test :")
    say(pd.DataFrame(rows).to_string(index=False))
    pd.DataFrame(rows).to_csv(OUT / "q4_couts.csv", index=False)
    say("\n→ Abaisser le seuil augmente le recall mais crée des fausses alertes : "
        "le seuil se règle sur le coût métier, pas sur 0,5.")

    # ── Q5 : performance sur une période future ──
    title("Q5 — Le modèle reste-t-il performant sur une période future ?")
    say(f"Découpage chronologique : train ≤ {c1:%Y-%m-%d} ({len(tr)}) | "
        f"validation ≤ {c2:%Y-%m-%d} ({len(va)}) | test après ({len(te)})")

    def metrics(y, p, thr=0.5):
        yhat = (p >= thr).astype(int)
        return {"ROC-AUC": roc_auc_score(y, p), "PR-AUC": average_precision_score(y, p),
                "precision": precision_score(y, yhat, zero_division=0),
                "recall": recall_score(y, yhat, zero_division=0),
                "F1": f1_score(y, yhat, zero_division=0)}

    M = pd.DataFrame({"validation": metrics(va[TARGET], p_va),
                      "test (futur)": metrics(te[TARGET], p_te)}).round(3)
    M.loc["PR-AUC aléatoire (= prévalence)"] = [round(va[TARGET].mean(), 3), round(te[TARGET].mean(), 3)]
    say(M.to_string())
    M.to_csv(OUT / "q5_metriques.csv")

    say("\nStabilité par blocs chronologiques du test :")
    order = np.argsort(te["timestamp"].to_numpy(), kind="stable")   # tri par date (pas par équipement)
    blocs = []
    for k, b in enumerate(np.array_split(order, 3), 1):
        y = te[TARGET].iloc[b]
        ts = te["timestamp"].iloc[b]
        blocs.append({"bloc": f"bloc {k} ({ts.min():%d/%m} → {ts.max():%d/%m})",
                      "PR-AUC": average_precision_score(y, p_te[b]) if y.nunique() == 2 else np.nan})
        if y.nunique() == 2:
            say(f"  bloc {k} ({ts.min():%Y-%m-%d} → {ts.max():%Y-%m-%d}) : "
                f"PR-AUC = {average_precision_score(y, p_te[b]):.3f}")
        else:
            say(f"  bloc {k} : une seule classe, non évaluable")

    pd.DataFrame(blocs).to_csv(OUT / "q5_blocs.csv", index=False)
    say("\nDérive des capteurs (moyenne test − moyenne train, en écarts-types du train) :")
    derive = []
    for s in SENS:
        sh = (te[s].mean() - tr[s].mean()) / (tr[s].std() or 1)
        derive.append({"capteur": s, "dérive_σ": sh})
        say(f"  {s:<12} {sh:+.2f}" + ("   ← dérive notable" if abs(sh) >= 0.5 else ""))
    pd.DataFrame(derive).to_csv(OUT / "q5_derive.csv", index=False)
    gap = M.loc["PR-AUC", "validation"] - M.loc["PR-AUC", "test (futur)"]
    say(f"\n→ Écart de PR-AUC validation → test : {gap:+.3f}. "
        "Une baisse marquée ou une dérive notable indique un besoin de ré-entraînement périodique.")


def main():
    if not CSV.exists():
        sys.exit(f"Fichier introuvable : {CSV}")
    df = load()
    q1(df)
    D, feats = add_features(df)
    q2(df, D, feats)
    q3(df)
    q4_q5(df, D, feats)
    (OUT / "rapport.txt").write_text("\n".join(REPORT), encoding="utf-8")
    print(f"\nRapport enregistré dans {OUT / 'rapport.txt'}")


if __name__ == "__main__":
    main()
