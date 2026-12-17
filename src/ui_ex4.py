"""Exercice 4 dans l'application : graphiques et tableaux de Q1 à Q5 (lus dans resultats_ex4/)."""
import subprocess
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from commun import BASE, SENS, commande

OUT = BASE / "resultats_ex4"
LAB = {"temperature": "Température (°C)", "vibration": "Vibration (mm/s)",
       "pressure": "Pression (bar)", "power": "Puissance (kW)"}


def lire(nom, **kw):
    p = OUT / nom
    return pd.read_csv(p, **kw) if p.exists() else None


def table(df):
    st.dataframe(df, hide_index=True, width="stretch")


def afficher():
    if st.button("Relancer l'analyse de l'exercice 4"):
        with st.spinner("Analyse en cours…"):
            r = subprocess.run(commande("analyse_exercice4.py"), cwd=BASE,
                               capture_output=True, text=True)
        st.success("Analyse terminée") if r.returncode == 0 else st.error(r.stderr[-1500:])
    if not (OUT / "rapport.txt").exists():
        st.info("Lancez analyse_exercice4.py (ou le bouton ci-dessus) pour générer les résultats.")
        return
    q = st.tabs(["Q1 Tendance", "Q2 Corrélations", "Q3 Profils", "Q4 Coûts", "Q5 Période future", "Rapport texte"])

    with q[0]:
        st.caption("Existe-t-il une tendance avant les pannes ? Profil moyen des capteurs, de −72 h à la panne (ligne rouge).")
        P, T = lire("q1_profil.csv"), lire("q1_tendance.csv")
        if P is not None:
            fig = make_subplots(rows=len(SENS), cols=1, shared_xaxes=True, vertical_spacing=0.05,
                                subplot_titles=[LAB[s] for s in SENS])
            for r, s in enumerate(SENS, 1):
                fig.add_scatter(x=P["heures_avant_panne"], y=P[s], showlegend=False, row=r, col=1)
            fig.add_vrect(x0=-24, x1=0, fillcolor="#dc3545", opacity=0.10, line_width=0)
            fig.update_layout(height=820, margin=dict(l=10, r=10, t=40, b=10), hovermode="x unified")
            fig.update_xaxes(title_text="heures avant la panne", row=len(SENS), col=1)
            st.plotly_chart(fig, width="stretch")
        if T is not None:
            f = px.bar(T, x="capteur", y="variation_%", title="Variation moyenne (%) : 24 h avant panne vs référence")
            st.plotly_chart(f, width="stretch")
            table(T)

    with q[1]:
        st.caption("Quelles variables sont les plus corrélées au risque ? (corrélation avec failure_next_24h)")
        C = lire("q2_correlations.csv", index_col=0)
        if C is not None:
            b = C[["pearson", "spearman"]].dropna().sort_values("spearman")
            fig = go.Figure()
            for m in ("pearson", "spearman"):
                fig.add_bar(y=b.index, x=b[m], name=m, orientation="h")
            fig.update_layout(barmode="group", height=320, margin=dict(l=10, r=10, t=30, b=10),
                              xaxis_title="corrélation")
            st.plotly_chart(fig, width="stretch")
            top = C["spearman_derivees"].dropna().sort_values(key=abs, ascending=False).head(15)
            f = px.bar(top[::-1], orientation="h", title="Top 15 variables dérivées (Spearman)")
            f.update_layout(showlegend=False, height=480, xaxis_title="corrélation", yaxis_title="")
            st.plotly_chart(f, width="stretch")
            table(C.round(3).reset_index().rename(columns={"index": "variable"}))

    with q[2]:
        st.caption("Les équipements ont-ils des profils différents ?")
        Pq = lire("q3_profils_equipements.csv")
        if Pq is not None:
            s = st.selectbox("Indicateur", [c for c in Pq.columns if c != "equipment_id"], key="q3sel")
            st.plotly_chart(px.bar(Pq, x="equipment_id", y=s).update_layout(height=380), width="stretch")
            Z = Pq.set_index("equipment_id")[SENS]
            Z = (Z - Z.mean()) / Z.std().replace(0, 1)
            st.plotly_chart(px.imshow(Z.T, aspect="auto", color_continuous_scale="RdBu_r", zmin=-3, zmax=3,
                                      title="Écart au profil moyen (σ) par équipement et capteur"), width="stretch")
            table(Pq)

    with q[3]:
        st.caption("Coût d'un faux négatif par rapport à un faux positif (hypothèse : 1 FN = 10 FP).")
        K, Cv = lire("q4_couts.csv"), lire("q4_courbe_seuil.csv")
        if K is not None:
            st.plotly_chart(px.bar(K, x="stratégie", y="coût_total", text="coût_total",
                                   title="Coût total sur la période de test").update_layout(height=380), width="stretch")
            table(K)
        if Cv is not None:
            fig = go.Figure()
            fig.add_scatter(x=Cv["seuil"], y=Cv["coût_validation"], name="validation")
            fig.add_scatter(x=Cv["seuil"], y=Cv["coût_test"], name="test")
            fig.update_layout(title="Coût selon le seuil d'alerte", xaxis_title="seuil", yaxis_title="coût",
                              height=380, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig, width="stretch")

    with q[4]:
        st.caption("Le modèle reste-t-il performant sur une période future ?")
        M, B, D = lire("q5_metriques.csv", index_col=0), lire("q5_blocs.csv"), lire("q5_derive.csv")
        if M is not None:
            m = M.drop(index=[i for i in M.index if "aléatoire" in i]).reset_index().melt(
                id_vars="index", var_name="période", value_name="valeur")
            st.plotly_chart(px.bar(m, x="index", y="valeur", color="période", barmode="group",
                                   title="Validation vs test (futur)").update_layout(xaxis_title="", height=380),
                            width="stretch")
            table(M.reset_index().rename(columns={"index": "métrique"}))
        c1, c2 = st.columns(2)
        if B is not None:
            c1.plotly_chart(px.bar(B, x="bloc", y="PR-AUC", title="PR-AUC par bloc chronologique du test"),
                            width="stretch")
        if D is not None:
            f = px.bar(D, x="capteur", y="dérive_σ", title="Dérive des capteurs (test − train, en σ)")
            f.add_hline(y=0.5, line_dash="dash", line_color="#dc3545")
            f.add_hline(y=-0.5, line_dash="dash", line_color="#dc3545")
            c2.plotly_chart(f, width="stretch")
            if D["dérive_σ"].abs().max() >= 0.5:
                st.warning("Dérive notable : ré-entraînement conseillé.")

    with q[5]:
        st.code((OUT / "rapport.txt").read_text(encoding="utf-8"), language=None)
