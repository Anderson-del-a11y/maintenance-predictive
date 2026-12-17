"""Graphiques Machine Learning et Deep Learning du tableau de bord :
schémas des réseaux, courbes d'apprentissage, ROC, Précision-Rappel, importance, coût/seuil.
Toutes les données viennent de resultats_modeles/ (écrit par modeles_ml_dl.py)."""
import json
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from commun import RES

C_FN, C_FP = 10.0, 1.0          # mêmes coûts que modeles_ml_dl.py
COUL = {"Régression logistique": "#8a8c7e", "Random Forest": "#b4570f", "Gradient Boosting": "#0f5c4d",
        "XGBoost": "#7a3e9d", "Autoencodeur": "#c2185b", "MLP": "#1e7e34", "LSTM": "#1d2b27", "CNN 1D": "#6b7068", "Baseline naïve": "#a7a89c"}
# style de trait : ML en trait plein, Deep Learning en pointillés (lisible sans dépendre de la couleur)
DASH = {"Régression logistique": "solid", "Random Forest": "solid", "Gradient Boosting": "solid",
        "XGBoost": "solid", "Autoencodeur": "dashdot", "MLP": "dash", "LSTM": "dash", "CNN 1D": "dot", "Baseline naïve": "longdash"}
COUL_TYPE = {"Input": "#6b7068", "LSTM": "#6b7068", "Conv1D": "#6b7068", "GlobalMaxPooling1D": "#b4570f",
             "Dropout": "#1e7e34", "Dense": "#0f5c4d"}


def _mtime(f):
    return f.stat().st_mtime if f.exists() else 0


@st.cache_data(show_spinner=False)
def _lire_csv(chemin, mtime, **kw):
    return pd.read_csv(chemin, **kw)


def _csv(nom, **kw):
    f = RES / nom
    if not f.exists():
        st.info(f"{nom} absent : lancez `python modeles_ml_dl.py` (ou lancer.ps1 -Complet).")
        return None
    return _lire_csv(str(f), _mtime(f), **kw)


def _meta():
    f = RES / "meta.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


# ───────────────────────── Schémas des réseaux ─────────────────────────
def schema(lignes, titre=""):
    """Dessine un réseau : une boîte par couche (type, forme de sortie, paramètres) reliées par des flèches."""
    w, gap, n = 1.0, 0.45, len(lignes)
    fig = go.Figure()
    for i, l in enumerate(lignes):
        x0 = i * (w + gap)
        col = COUL_TYPE.get(l["type"], "#4a4f49")
        fig.add_shape(type="rect", x0=x0, x1=x0 + w, y0=0, y1=1.5, fillcolor=col, line=dict(color=col), layer="below")
        p = f"{l['paramètres']:,} param.".replace(",", " ") if l["paramètres"] else "—"
        fig.add_annotation(x=x0 + w / 2, y=0.75, showarrow=False, align="center", font=dict(color="#ffffff", size=12),
                           text=f"<b>{l['type'].replace('GlobalMaxPooling1D', 'GlobalMaxPool')}</b><br>sortie {l['forme']}<br>{p}")
        det = (l.get("détail") or "").replace(", ", "<br>")
        if det:
            fig.add_annotation(x=x0 + w / 2, y=-0.08, yanchor="top", showarrow=False, align="center",
                               font=dict(color="#4a4f49", size=11), text=det)
        if i < n - 1:
            fig.add_annotation(x=x0 + w + gap, y=0.75, ax=x0 + w, ay=0.75, xref="x", yref="y", axref="x", ayref="y",
                               showarrow=True, arrowhead=2, arrowwidth=2, arrowcolor="#a7a89c", text="")
    fig.update_xaxes(visible=False, range=[-0.1, n * (w + gap) - gap + 0.1])
    fig.update_yaxes(visible=False, range=[-1.0, 1.7])
    fig.update_layout(height=290, margin=dict(l=10, r=10, t=40, b=10), title=titre, showlegend=False)
    return fig


def architectures():
    f = RES / "architectures.json"
    if not f.exists():
        st.info("architectures.json absent : lancez `python modeles_ml_dl.py` (TensorFlow requis pour LSTM et CNN 1D).")
        return
    A = json.loads(f.read_text(encoding="utf-8"))
    st.caption("Fenêtre d'entrée des réseaux séquentiels : 24 h × 5 mesures (température, vibration, pression, "
               "puissance, heures de fonctionnement), normalisées. Sortie : probabilité de panne dans les 24 h (pour l’autoencodeur : score d’anomalie issu de l’erreur de reconstruction).")
    noms = [n for n in ("LSTM", "CNN 1D", "Autoencodeur", "MLP") if n in A]
    for tab, nom in zip(st.tabs(noms), noms):
        with tab:
            L = A[nom]
            total = sum(l["paramètres"] for l in L)
            a, b, c = st.columns(3)
            a.metric("Couches", len(L) - 1)
            b.metric("Paramètres entraînables", f"{total:,}".replace(",", " "))
            c.metric("Entrée", L[0]["forme"])
            st.plotly_chart(schema(L, f"Architecture {nom}"), width="stretch")
            st.dataframe(pd.DataFrame(L).rename(columns={"forme": "forme de sortie"}), hide_index=True, width="stretch")
    st.caption("LSTM : mémoire des dépendances temporelles. CNN 1D : convolutions causales (dilatation 2) qui repèrent "
               "des motifs locaux. MLP : variables agrégées (moyennes, écarts-types et deltas glissants), sans séquence.")


# ───────────────────────── Courbes d'apprentissage ─────────────────────────
def courbes_historique(H, titre="", key="hist"):
    """H : colonnes époque, loss, val_loss, pr_auc, val_pr_auc, val_accuracy (certaines peuvent être vides)."""
    gauche = H[["loss", "val_loss"]].notna().any().any()
    droite = "val_pr_auc" if H["val_pr_auc"].notna().any() else "val_accuracy" if H["val_accuracy"].notna().any() else None
    best = int(H["meilleure_époque"].iloc[0]) if "meilleure_époque" in H and H["meilleure_époque"].notna().any() else None
    fig = make_subplots(rows=1, cols=2 if droite else 1,
                        subplot_titles=["Loss (entropie croisée)", "PR-AUC" if droite == "val_pr_auc" else "Exactitude (validation)"][:2 if droite else 1])
    if gauche:
        fig.add_scatter(x=H["époque"], y=H["loss"], name="Entraînement", mode="lines+markers", line=dict(color="#0f5c4d"), row=1, col=1)
        if H["val_loss"].notna().any():
            fig.add_scatter(x=H["époque"], y=H["val_loss"], name="Validation", mode="lines+markers", line=dict(color="#b4570f"), row=1, col=1)
    if droite == "val_pr_auc":
        fig.add_scatter(x=H["époque"], y=H["pr_auc"], name="Entraînement", mode="lines+markers", showlegend=False, line=dict(color="#0f5c4d"), row=1, col=2)
        fig.add_scatter(x=H["époque"], y=H["val_pr_auc"], name="Validation", mode="lines+markers", showlegend=False, line=dict(color="#b4570f"), row=1, col=2)
    elif droite:
        fig.add_scatter(x=H["époque"], y=H["val_accuracy"], name="Validation", mode="lines+markers", showlegend=False, line=dict(color="#b4570f"), row=1, col=2)
    if best:
        for c in range(1, 3 if droite else 2):
            fig.add_vline(x=best, line_dash="dash", line_color="#1e7e34", row=1, col=c,
                          **({"annotation_text": f"meilleure époque : {best}", "annotation_position": "top"} if c == 1 else {}))
    fig.update_xaxes(title_text="Époque", dtick=max(1, len(H) // 10))
    fig.update_layout(height=420, title=dict(text=titre, y=0.97), margin=dict(l=10, r=10, t=90, b=10), legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, width="stretch", key=key)


def apprentissage():
    H = _csv("historique_entrainement.csv")
    if H is None:
        return
    noms = [n for n in ("LSTM", "CNN 1D", "MLP") if n in set(H["modèle"])]
    if not {"LSTM", "CNN 1D"} <= set(noms):
        st.warning("LSTM et CNN 1D absents de l'historique : installez TensorFlow puis relancez modeles_ml_dl.py.")
    nom = st.radio("Réseau", noms, horizontal=True, key="hist_nom")
    h = H[H["modèle"] == nom].reset_index(drop=True)
    courbes_historique(h, f"Apprentissage — {nom}", key="hist_fig")
    best = int(h["meilleure_époque"].iloc[0])
    if nom == "MLP":
        st.caption(f"{len(h)} époques ; arrêt anticipé de scikit-learn (10 % du train mis de côté, exactitude). "
                   f"Meilleure époque : {best}.")
    else:
        st.caption(f"{len(h)} époques exécutées sur 30 ; early stopping sur la PR-AUC de validation (patience 5), "
                   f"poids de l'époque {best} restaurés. Un écart croissant entraînement/validation indique du surapprentissage.")
    S = H[H["modèle"].isin(["LSTM", "CNN 1D"])]
    if len(S):
        fig = go.Figure()
        for m, g in S.groupby("modèle"):
            fig.add_scatter(x=g["époque"], y=g["val_pr_auc"], name=m, mode="lines+markers", line=dict(color=COUL[m], dash=DASH.get(m, "solid")))
        fig.update_layout(title="PR-AUC de validation : LSTM contre CNN 1D", height=340,
                          xaxis_title="Époque", yaxis_title="PR-AUC validation", margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig, width="stretch", key="hist_cmp")
    with st.expander("Historique complet"):
        st.dataframe(h.round(4), hide_index=True, width="stretch")


# ───────────────────────── ROC et Précision-Rappel ─────────────────────────
def roc_pr(modeles, key):
    P = _csv("predictions.csv")
    if P is None:
        return
    T = P[P["periode"] == "test"]
    y = T["failure_next_24h"].to_numpy()
    ms = [m for m in modeles if m in T]
    manque = [m for m in modeles if m not in T]
    if manque:
        st.warning("Absents de predictions.csv : " + ", ".join(manque))
    logx = st.checkbox("Taux de faux positifs en échelle logarithmique (zoom sur les faibles taux)", False, key=f"{key}_log")
    fig = make_subplots(rows=1, cols=2, subplot_titles=["Courbe ROC (test)", "Courbe Précision-Rappel (test)"])
    for m in ms:
        p = T[m].to_numpy()
        fpr, tpr, _ = roc_curve(y, p)
        pr, rc, _ = precision_recall_curve(y, p)
        fig.add_scatter(x=np.maximum(fpr, 1e-4) if logx else fpr, y=tpr, mode="lines", line=dict(color=COUL.get(m), width=2, dash=DASH.get(m, "solid")),
                        name=f"{m} (AUC {roc_auc_score(y, p):.3f})", legendgroup=m, row=1, col=1)
        fig.add_scatter(x=rc, y=pr, mode="lines", line=dict(color=COUL.get(m), width=2, dash=DASH.get(m, "solid")),
                        name=f"{m} (AP {average_precision_score(y, p):.3f})", legendgroup=m, showlegend=False, row=1, col=2)
    fig.add_scatter(x=[1e-4 if logx else 0, 1], y=[0, 1], mode="lines", line=dict(color="#a7a89c", dash="dash"),
                    name="Hasard", row=1, col=1)
    fig.add_hline(y=float(y.mean()), line_dash="dash", line_color="#a7a89c", row=1, col=2,
                  annotation_text=f"hasard = prévalence {y.mean():.1%}")
    fig.update_xaxes(title_text="Taux de faux positifs", row=1, col=1, **({"type": "log"} if logx else {}))
    fig.update_yaxes(title_text="Taux de vrais positifs (rappel)", row=1, col=1)
    fig.update_xaxes(title_text="Rappel", row=1, col=2)
    fig.update_yaxes(title_text="Précision", row=1, col=2)
    fig.update_layout(height=470, margin=dict(l=10, r=10, t=60, b=10), legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, width="stretch", key=f"{key}_fig")
    st.caption(f"Période de test : {len(T)} mesures, {int(y.sum())} en « panne < 24 h » ({y.mean():.1%}). "
               "La PR-AUC est plus parlante que la ROC-AUC quand les pannes sont rares.")


# ───────────────────────── Comparaison par métrique ─────────────────────────
def barres(modeles, key):
    T = _csv("comparaison.csv")
    if T is None:
        return
    T = T[T["modèle"].isin(modeles)]
    mets = ["PR-AUC test", "précision", "rappel", "F1"]
    fig = go.Figure()
    for m, c in zip(mets, ["#0f5c4d", "#b4570f", "#1e7e34", "#6b7068"]):
        fig.add_bar(x=T["modèle"], y=T[m], name=m, marker_color=c, text=T[m].round(3), textposition="outside")
    fig.update_layout(barmode="group", height=400, yaxis=dict(range=[0, 1.12]), margin=dict(l=10, r=30, t=95, b=10),
                      title="Métriques sur la période de test", legend=dict(orientation="h", y=1.0, yanchor="bottom", x=0, xanchor="left"))
    st.plotly_chart(fig, width="stretch", key=f"{key}_bar")


# ───────────────────────── Importance et explications ─────────────────────────
def importance():
    I = _csv("importance_variables.csv")
    if I is None:
        return
    I = I.sort_values("importance")
    fig = go.Figure(go.Bar(x=I["importance"], y=I["variable"], orientation="h", marker_color="#0f5c4d",
                           text=I["importance"].round(4), textposition="outside"))
    fig.update_layout(height=380, margin=dict(l=10, r=40, t=50, b=10),
                      title=f"Importance par permutation — {_meta().get('nom', 'meilleur modèle')} (validation)",
                      xaxis_title="Baisse de PR-AUC quand la variable est mélangée")
    st.plotly_chart(fig, width="stretch", key="imp_fig")


def explications():
    E = _csv("explications.csv")
    if E is None:
        return
    cols = st.columns(max(len(E), 1))
    for col, (_, r) in zip(cols, E.iterrows()):
        paires = [(v, float(x)) for v, x in re.findall(r"(\w+) \(([+-][\d.]+)\)", str(r["explication"]))][::-1]
        fig = go.Figure(go.Bar(x=[x for _, x in paires], y=[v for v, _ in paires], orientation="h",
                               marker_color=["#dc3545" if x > 0 else "#0f5c4d" for _, x in paires]))
        fig.update_layout(height=300, margin=dict(l=10, r=30, t=95, b=10),
                          title=dict(text=f"{r['cas']} — {r['équipement']}<br><sup>score {r['score']:.3f} · {r['date']}</sup>"),
                          xaxis_title="Contribution au score")
        col.plotly_chart(fig, width="stretch", key=f"exp_{r['cas']}")
    st.caption("Contribution = baisse du score quand la variable est remise à sa médiane (rouge : pousse vers la panne).")


# ───────────────────────── Coût et seuil ─────────────────────────
def cout_seuil(modeles, key):
    P = _csv("predictions.csv")
    T = _csv("comparaison.csv")
    if P is None or T is None:
        return
    ms = [m for m in modeles if m in P and m != "Baseline naïve"]
    m = st.selectbox("Modèle", ms, key=f"{key}_m")
    seuil = float(T.set_index("modèle").loc[m, "seuil"])
    grille = np.linspace(0, 1, 401)
    fig = make_subplots(rows=1, cols=2, subplot_titles=[f"Coût total (FN × {C_FN:g} + FP × {C_FP:g})", "Erreurs sur le test"])
    for periode, coul in (("validation", "#1e7e34"), ("test", "#0f5c4d")):
        Q = P[P["periode"] == periode]
        y, p = Q["failure_next_24h"].to_numpy(), Q[m].to_numpy()
        fn = np.array([((p < t) & (y == 1)).sum() for t in grille])
        fp = np.array([((p >= t) & (y == 0)).sum() for t in grille])
        fig.add_scatter(x=grille, y=C_FN * fn + C_FP * fp, name=f"Coût {periode}", line=dict(color=coul), row=1, col=1)
        if periode == "test":
            fig.add_scatter(x=grille, y=fn, name="Pannes manquées (FN)", line=dict(color="#dc3545"), row=1, col=2)
            fig.add_scatter(x=grille, y=fp, name="Fausses alertes (FP)", line=dict(color="#d39e00"), row=1, col=2)
    for c in (1, 2):
        fig.add_vline(x=seuil, line_dash="dash", line_color="#1d2b27", row=1, col=c,
                      **({"annotation_text": f"seuil retenu {seuil:.3f}"} if c == 1 else {}))
        fig.update_xaxes(title_text="Seuil d'alerte", row=1, col=c)
    fig.update_yaxes(type="log", row=1, col=1, title_text="Coût (échelle log)")
    fig.update_yaxes(type="log", row=1, col=2, title_text="Nombre d'erreurs (échelle log)")
    fig.update_layout(height=430, margin=dict(l=10, r=10, t=60, b=10), legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, width="stretch", key=f"{key}_fig")
    st.caption("Le seuil est choisi sur la validation (courbe verte) puis appliqué tel quel au test (courbe bleue). "
               "Un faux négatif coûte 10 fois plus qu'une fausse alerte (hypothèse du TP).")
