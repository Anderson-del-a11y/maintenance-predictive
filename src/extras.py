"""Blocs d'affichage réutilisés par les sections du tableau de bord (un bloc = une vue)."""
import json
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import ui
from commun import BASE, RES, SENS, predire

SERV = BASE / "datalake" / "serving"

ARCHI = """digraph{rankdir=LR;bgcolor="transparent";node[shape=box,style="filled",fillcolor="#fffdf8",color="#0f5c4d",fontcolor="#1f2421",fontname="Helvetica"];edge[color="#b4570f"]
"Capteurs / CSV"->"Ingestion batch (ou Kafka)"->"Data Lake : Raw"->"Spark / pandas"->"Clean + Feature (Parquet)"
->"Modèles ML / DL"->"Zone Model + journal"->"API FastAPI"
"Zone Model + journal"->"Dashboard Streamlit"}"""


def meta():
    f = RES / "meta.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def csv(path, cols=None, filtre=None):
    if not path.exists():
        st.info(f"{path.name} absent : lancez lancer.ps1")
        return None
    d = pd.read_csv(path)
    if filtre is not None:
        d = d[filtre(d)]
    st.dataframe(d[cols] if cols else d, hide_index=True, width="stretch")
    return d


@st.cache_data(show_spinner="Calcul des scores de risque…")
def _table_risques(data, version):
    risques = []
    for e, g in data.groupby("equipment_id"):
        r = predire(g.tail(48))
        tend = r["score"] - predire(g.iloc[:-24].tail(48))["score"] if len(g) > 24 else 0
        risques.append({"Équipement": e, "Score": float(r["score"]), "Tendance 24 h": float(tend),
                        "Dernière mesure": g.timestamp.max(),
                        "Recommandation": "Inspecter sous 24 h" if r["alerte"] else "Surveillance normale"})
    return pd.DataFrame(risques).sort_values("Score", ascending=False)


def globale(data, eq_id=None):
    """Vue globale + risque par équipement + alertes et recommandations."""
    m = meta()
    a, b, c = st.columns(3)
    a.metric("Équipements", data.equipment_id.nunique())
    if not m:
        st.info("Modèles non entraînés : lancez modeles_ml_dl.py")
        return
    t = _table_risques(data, m["version"])
    b.metric("Risques critiques", int(t.Recommandation.str.startswith("Inspecter").sum()))
    c.metric("Mise à jour", f"{data.timestamp.max():%Y-%m-%d %H:%M}")
    st.caption(f"Modèle {m['nom']} · version {m['version']} · seuil d'alerte {m['seuil']:.3f} "
               "(minimise 10×FN + FP sur la validation)")
    st.dataframe(ui.colorer_statuts(t, ["Recommandation"]), hide_index=True, width="stretch", column_config={
        "Score": st.column_config.ProgressColumn("Score de risque", min_value=0.0, max_value=1.0, format="percent"),
        "Tendance 24 h": st.column_config.NumberColumn("Tendance 24 h (points)", format="%+.4f"),
        "Dernière mesure": st.column_config.DatetimeColumn("Dernière mesure", format="DD/MM/YYYY HH:mm")})
    crit = t[t.Recommandation.str.startswith("Inspecter")]
    st.subheader("Alertes")
    st.error(f"{len(crit)} équipement(s) au-dessus du seuil : " + ", ".join(crit["Équipement"])) if len(crit) \
        else st.success("Aucun équipement au-dessus du seuil d'alerte.")


def simulateur(data, eq_id):
    m = meta()
    if not m:
        st.info("Modèles non entraînés.")
        return
    h = data[data.equipment_id == eq_id].tail(48).copy()
    vals = {s: st.number_input(s, value=float(h[s].ffill().fillna(0).iloc[-1]), key=f"sim_{s}_{eq_id}")
            for s in SENS}
    for s, v in vals.items():
        h.loc[h.index[-1], s] = v
    r = predire(h)
    st.metric("Score de risque", f"{r['score']:.1%}", "ALERTE" if r["alerte"] else "normal", delta_color="off")
    st.bar_chart(pd.Series(r["variables_contributrices"], name="contribution"))


def spark_tab():
    q = SERV / "qualite.json"
    if q.exists():
        j = json.loads(q.read_text(encoding="utf-8"))
        a, b, c, d = st.columns(4)
        a.metric("Lignes brutes", j["lignes_brutes"])
        b.metric("Doublons", j["doublons"])
        c.metric("Durée pandas (s)", j["duree_pandas_s"])
        d.metric("Durée Spark (s)", j["duree_spark_s"] if j["duree_spark_s"] is not None else "indisponible")
        st.caption(f"Moteur : {j['moteur']} · mémoire pandas : {j['memoire_pandas_Mo']} Mo")
        g1, g2, g3 = st.columns(3)
        perf = pd.DataFrame({"moteur": ["pandas", "PySpark"], "durée (s)": [j["duree_pandas_s"], j["duree_spark_s"] or 0]})
        f1 = go.Figure(go.Bar(x=perf["moteur"], y=perf["durée (s)"], marker_color=["#0f5c4d", "#b4570f"],
                              text=perf["durée (s)"], textposition="outside"))
        f1.update_layout(title="Durée du traitement", height=320, yaxis_title="secondes")
        g1.plotly_chart(f1, width="stretch")
        mq = pd.Series(j["manquants"])
        f2 = go.Figure(go.Bar(x=mq.index, y=mq.values, marker_color="#6b7068", text=mq.values, textposition="outside"))
        f2.update_layout(title="Valeurs manquantes par capteur", height=320)
        g2.plotly_chart(f2, width="stretch")
        f3 = go.Figure(go.Pie(labels=["Lignes propres", "Doublons supprimés"],
                              values=[j["lignes_propres"], j["doublons"]], hole=0.6,
                              marker_colors=["#b4570f", "#dc3545"]))
        f3.update_layout(title="Qualité des lignes", height=320)
        g3.plotly_chart(f3, width="stretch")
        with st.expander("Rapport de qualité brut (JSON)"):
            st.json(j)
    else:
        st.info("qualite.json absent : lancez pipeline.py")
    st.subheader("Fichiers Parquet du Data Lake")
    lake = BASE / "datalake"
    rows = [{"zone": p.parent.relative_to(lake).as_posix(), "fichier": p.name, "Ko": round(p.stat().st_size / 1024, 1)}
            for p in sorted(lake.rglob("*.parquet"))] if lake.exists() else []
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch") if rows else st.info("Aucun Parquet : lancez pipeline.py")
    st.subheader("Agrégations par équipement (moyenne, max)")
    ag = SERV / "agregations.csv"
    if ag.exists():
        A = pd.read_csv(ag, header=[0, 1], index_col=0)
        cap = st.selectbox("Capteur", SENS, key="spark_cap")
        fa = go.Figure()
        fa.add_bar(x=A.index, y=A[(cap, "mean")], name="moyenne", marker_color="#0f5c4d")
        fa.add_bar(x=A.index, y=A[(cap, "max")], name="maximum", marker_color="#b4570f")
        fa.update_layout(barmode="group", height=380, title=f"{cap} : moyenne et maximum par équipement",
                         legend=dict(orientation="h", y=1.1))
        st.plotly_chart(fa, width="stretch")
        with st.expander("Tableau des agrégations"):
            st.dataframe(A.round(3), width="stretch")
    st.subheader("Fenêtres glissantes 24 h (zone Feature, Parquet)")
    fp = BASE / "datalake" / "feature" / "feature.parquet"
    if fp.exists():
        F = pd.read_parquet(fp)
        eq = st.selectbox("Équipement", sorted(F.equipment_id.unique()), key="spark_eq")
        cap2 = st.selectbox("Capteur ", SENS, key="spark_cap2")
        Fe = F[F.equipment_id == eq]
        fw = go.Figure()
        fw.add_scatter(x=Fe.timestamp, y=Fe[cap2], name="mesure", line=dict(color="#a7a89c", width=1))
        fw.add_scatter(x=Fe.timestamp, y=Fe[f"{cap2}_moy24"], name="moyenne 24 h", line=dict(color="#0f5c4d", width=2))
        fw.add_scatter(x=Fe.timestamp, y=Fe[f"{cap2}_max24"], name="maximum 24 h", line=dict(color="#b4570f", width=1.5))
        fw.update_layout(height=400, title=f"{cap2} — {eq}", hovermode="x unified", legend=dict(orientation="h", y=1.1))
        st.plotly_chart(fw, width="stretch")
    st.subheader("Dépassements de seuil (dernière mesure)")
    dep = SERV / "depassements.csv"
    if dep.exists():
        D = pd.read_csv(dep, index_col=0)
        fd = go.Figure(go.Bar(x=D.index, y=D["nb_depassements"], marker_color="#dc3545"))
        fd.update_layout(height=300, title="Nombre de capteurs au-dessus du seuil (99e percentile) par équipement",
                         yaxis=dict(dtick=1, range=[0, 4]))
        st.plotly_chart(fd, width="stretch")
        with st.expander("Détail"):
            st.dataframe(D, width="stretch")


def confusion(name=None):
    f = RES / "comparaison.csv"
    if not f.exists():
        st.info("comparaison.csv absent")
        return
    T = pd.read_csv(f)
    nom = st.selectbox("Modèle", T["modèle"], key="conf_nom")
    r = T.set_index("modèle").loc[nom]
    z = [[r["VN"], r["FP"]], [r["FN"], r["VP"]]]
    fig = go.Figure(go.Heatmap(z=z, x=["prédit normal", "prédit panne"], y=["réel normal", "réel panne"],
                               text=z, texttemplate="%{text}", colorscale="Blues", showscale=False))
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10), yaxis_autorange="reversed")
    a, b = st.columns([1, 1])
    a.plotly_chart(fig, width="stretch")
    b.metric("F1", f"{r['F1']:.3f}")
    b.metric("Rappel", f"{r['rappel']:.3f}")
    b.metric("PR-AUC test", f"{r['PR-AUC test']:.3f}")
    b.metric("Taux de faux négatifs", f"{r['taux FN']:.1%}")


def ml_vs_dl():
    f = RES / "comparaison.csv"
    if not f.exists():
        st.info("comparaison.csv absent")
        return
    T = pd.read_csv(f)
    T["famille"] = T["modèle"].map(lambda n: "Deep Learning" if n in ("LSTM", "CNN 1D", "MLP", "Autoencodeur") else
                                   "Référence" if "Baseline" in n else "Machine Learning")
    if not T["modèle"].isin(["LSTM", "CNN 1D"]).any():
        st.warning("LSTM et CNN 1D absents : installez TensorFlow (requirements-complet.txt) puis relancez modeles_ml_dl.py.")
    cols = ["modèle", "famille", "PR-AUC test", "rappel", "F1", "taux FN", "entraînement_s", "inférence_µs", "taille_Ko"]
    st.dataframe(T[[c for c in cols if c in T]].round(3), hide_index=True, width="stretch")
    m = st.selectbox("Métrique", ["PR-AUC test", "rappel", "F1", "taux FN", "entraînement_s", "inférence_µs", "taille_Ko"],
                     key="mldl_m")
    fig = go.Figure(go.Bar(x=T["modèle"], y=T[m], marker_color=T["famille"].map(
        {"Deep Learning": "#6b7068", "Machine Learning": "#b4570f", "Référence": "#a7a89c"})))
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=30, b=10), yaxis_title=m)
    st.plotly_chart(fig, width="stretch")


ZONES = [("Raw", BASE / "datalake" / "raw"), ("Clean", BASE / "datalake" / "clean"),
         ("Feature", BASE / "datalake" / "feature"), ("Model", BASE / "datalake" / "model"),
         ("Serving", SERV)]


def architecture():
    st.graphviz_chart(ARCHI)
    st.markdown('<div class="chapo">Les données traversent cinq zones, de la mesure brute jusqu\'au tableau de bord. '
                'Chaque brique ci-dessous a son équivalent cloud (S3, EMR, SageMaker, etc.).</div>', unsafe_allow_html=True)
    briques = [("Stockage", "Dossier datalake/, version locale de S3 ou MinIO, découpé en 5 zones."),
               ("Ingestion", "Fichier CSV par lots, ou flux Kafka (flux.py) pour le temps réel."),
               ("Traitement", "PySpark, avec repli sur pandas : nettoyage, fenêtres glissantes, agrégations, Parquet."),
               ("Machine Learning", "scikit-learn pour la classification binaire de la panne à 24 h."),
               ("Deep Learning", "TensorFlow / Keras : LSTM et CNN 1D sur des séquences de mesures."),
               ("MLOps", "MLflow, journal CSV et Docker pour suivre les essais et versionner."),
               ("API", "FastAPI, point d'entrée POST /predict."),
               ("Visualisation", "Streamlit et Plotly pour le tableau de bord.")]
    for i in range(0, len(briques), 4):
        cols = st.columns(4)
        for col, (t, d) in zip(cols, briques[i:i + 4]):
            col.markdown(f'<div class="carte" style="margin-bottom:12px"><h4>{t}</h4><p>{d}</p></div>', unsafe_allow_html=True)
    st.subheader("Zones du Data Lake")
    st.dataframe(pd.DataFrame([{"zone": n, "dossier": p.relative_to(BASE).as_posix(),
                                "état": "Présent" if p.exists() and any(p.iterdir()) else "Vide"}
                               for n, p in ZONES]), hide_index=True, width="stretch")
    st.markdown("""**Sécurité** : IAM à moindre privilège, secrets en variables d'environnement, réseau privé, stockage chiffré.

**Limites** : données sur 3 mois, probabilités non calibrées, coûts FN/FP supposés (10/1), modèle à réentraîner
en cas de dérive. L'API n'a pas d'authentification (usage local).""")
    c = BASE / "docs" / "DEPLOIEMENT_CLOUD.md"
    if c.exists():
        with st.expander("Déploiement cloud (VM, bucket, IAM) — non exécuté ici"):
            st.markdown(c.read_text(encoding="utf-8"))
