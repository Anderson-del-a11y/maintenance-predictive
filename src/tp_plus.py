"""Compléments : distributions, jointures, flux, dérive, coûts, SHAP, rapport, présentation."""
import io, json, subprocess, sys, time
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from commun import BASE, RES, SENS, add_features, charger_modele_api, commande, predire


def lire(p):
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def jointure(data):
    """Jointure mesures × référentiel équipements (référentiel FICTIF, pour l'exercice)."""
    ids = sorted(data.equipment_id.unique())
    ref = pd.DataFrame({"equipment_id": ids, "atelier": [f"Atelier {'ABC'[i % 3]}" for i in range(len(ids))],
                        "criticite": [["haute", "moyenne", "basse"][i % 3] for i in range(len(ids))]})
    return data.merge(ref, on="equipment_id", how="left")


def rapport():
    q = BASE / "datalake" / "serving" / "qualite.json"
    q = json.loads(q.read_text(encoding="utf-8")) if q.exists() else {}
    t = lire(RES / "comparaison.csv")
    cols = ["modèle", "PR-AUC test", "rappel", "précision", "F1", "FN", "FP", "entraînement_s"]
    table = "\n".join(["| " + " | ".join(cols) + " |", "|---" * len(cols) + "|"] +
                      ["| " + " | ".join(str(round(v, 3) if isinstance(v, float) else v) for v in r) + " |"
                       for r in t[cols].values.tolist()]) if len(t) else "Modèles non entraînés."
    meilleur = t.iloc[0]["modèle"] if len(t) else "—"
    return [
        ("Contexte", "Anticiper les pannes à 24 h à partir de la température, la vibration, la pression, la puissance et les heures de fonctionnement."),
        ("Architecture", "Raw → Clean → Feature → Model → Serving ; Spark (repli pandas), Kafka en option, API FastAPI, tableau Streamlit."),
        ("Qualité des données", f"{q.get('lignes_brutes')} lignes, {q.get('doublons')} doublons, manquants : {q.get('manquants')}."),
        ("Méthode", "Découpage chronologique 60/20/20 avec marge de 24 h ; remplissage par le passé ; seuil choisi en validation (FN = 10 × FP)."),
        ("Résultats", table),
        ("Choix du modèle", f"Meilleur en validation : {meilleur}. À pondérer par l'interprétabilité, le coût et la maintenance."),
        ("Limites", "Scores presque parfaits : données probablement synthétiques ou très séparables. Trois mois seulement, probabilités non calibrées, coûts supposés, pas de déploiement cloud réel validé."),
    ]


def presentation():
    from pptx import Presentation
    p = Presentation()
    for titre, corps in rapport():
        s = p.slides.add_slide(p.slide_layouts[1])
        s.shapes.title.text = titre
        if titre == "Résultats":
            t = lire(RES / "comparaison.csv")
            corps = "\n".join(f"{r['modèle']} : PR-AUC {r['PR-AUC test']:.3f}, rappel {r['rappel']:.3f}"
                              for _, r in t.iterrows())
        s.placeholders[1].text = corps
    b = io.BytesIO(); p.save(b)
    return b.getvalue()


def distributions(data, eq_id):
    s = st.selectbox("Capteur", SENS, key="dist")
    st.plotly_chart(px.histogram(data, x=s, color=data.failure_next_24h.astype(str), barmode="overlay",
                                 histnorm="probability density", labels={"color": "panne < 24 h"}), width="stretch")


def jointures(data, eq_id):
    st.caption("Référentiel atelier / criticité fictif.")
    J = jointure(data).groupby(["atelier", "criticite"])[SENS + ["failure_next_24h"]].mean().reset_index()
    J["taux de panne (%)"] = J["failure_next_24h"] * 100
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.bar(J, x="atelier", y="taux de panne (%)", color="criticite",
                           title="Taux de panne < 24 h par atelier et criticité").update_layout(height=340), width="stretch")
    m = J.melt(id_vars=["atelier", "criticite"], value_vars=SENS, var_name="capteur", value_name="moyenne")
    c2.plotly_chart(px.bar(m, x="capteur", y="moyenne", color="atelier", barmode="group",
                           title="Moyenne des capteurs par atelier").update_layout(height=340), width="stretch")
    st.dataframe(J, hide_index=True, width="stretch")


def flux(data, eq_id):
    st.caption("Rejeu des mesures une à une. Kafka réel : flux.py et docker-compose.yml.")
    g = data[data.equipment_id == eq_id].reset_index(drop=True)
    fin = np.flatnonzero(g.failure_next_24h)
    debut = st.number_input("Point de départ", 24, len(g) - 1, int(max(24, fin[0] - 10)) if len(fin) else 24)
    if st.button("Démarrer le flux", type="primary") and (RES / "modele_api.joblib").exists():
        zone, scores = st.empty(), []
        for i in range(debut, min(debut + 40, len(g))):
            r = predire(g.iloc[max(0, i - 47): i + 1])
            scores.append(r["score"])
            with zone.container():
                st.metric(str(g.timestamp[i]), f"{r['score']:.1%}", "ALERTE" if r["alerte"] else "normal", delta_color="off")
                st.line_chart(scores)
            time.sleep(0.2)


def derive(data, eq_id):
    coupe = data.timestamp.quantile(0.8)
    a, b = data[data.timestamp <= coupe], data[data.timestamp > coupe]
    d = pd.DataFrame({"capteur": SENS, "écart (σ)": [(b[s].mean() - a[s].mean()) / a[s].std() for s in SENS]})
    st.dataframe(d, hide_index=True)
    st.write("Dérive détectée" if d["écart (σ)"].abs().max() >= 0.5 else "Pas de dérive notable (seuil 0,5 σ)")
    if st.button("Réentraîner maintenant"):
        with st.spinner("Orchestration en cours…"):
            r = subprocess.run(commande("orchestrer.py"), cwd=BASE, capture_output=True, text=True)
        st.success("Terminé") if r.returncode == 0 else st.error(r.stderr[-1500:])


def couts(data, eq_id):
    st.caption("Tarifs d'exemple à remplacer par ceux de votre fournisseur.")
    vm = st.number_input("VM (USD/h)", value=0.10)
    cl = st.number_input("Cluster managé (USD/h)", value=1.00)
    sl = st.number_input("Serverless (USD par million d'appels de 1 s)", value=20.0)
    n = st.number_input("Prédictions par mois", value=100000)
    st.table(pd.DataFrame({"solution": ["VM 24/7", "Cluster 24/7", "Serverless"],
                           "USD/mois": [vm * 730, cl * 730, sl * n / 1e6]}))
    c = lire(RES / "comparaison.csv")
    if len(c):
        st.write("Coût d'un entraînement sur la VM (ML vs Deep Learning)")
        st.dataframe(c[["modèle", "entraînement_s"]].assign(USD=c["entraînement_s"] * vm / 3600), hide_index=True)


def shap_tab(data, eq_id):
    if (RES / "modele_api.joblib").exists():
        try:
            import joblib, shap
            m = charger_modele_api()
            D, _ = add_features(data[data.equipment_id == eq_id].tail(48))
            x = D[m["variables"]].tail(1).fillna(m["mediane"])
            v = shap.Explainer(m["modele"])(x).values[0]
            v = v[:, 1] if v.ndim == 2 else v
            st.bar_chart(pd.Series(v, index=m["variables"]).sort_values(key=abs, ascending=False).head(10))
        except Exception as e:
            st.info(f"SHAP indisponible pour ce modèle ou cet environnement : {e}")


def rapport_tab(data, eq_id):
    md = "# Rapport — Maintenance prédictive\n\n" + "\n\n".join(f"## {a}\n\n{b}" for a, b in rapport())
    st.markdown(md)
    st.download_button("Télécharger le rapport", md, "rapport.md")
    try:
        st.download_button("Télécharger la présentation", presentation(), "presentation.pptx")
    except ImportError:
        st.info("Installez python-pptx.")
