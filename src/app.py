"""Maintenance prédictive — évolution des capteurs (Streamlit + Plotly)
Lancer :  streamlit run app.py
Données : data/maintenance_predictive.csv ou CSV chargé depuis la barre latérale.
Colonnes attendues : timestamp, equipment_id, temperature, vibration, pressure, power,
                     operating_hours, failure_next_24h
"""
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import ui

st.set_page_config(page_title="Maintenance prédictive", page_icon="⚙️", layout="wide", initial_sidebar_state="expanded")
ui.init()

SENSORS = {
    "temperature": ("Température (°C)", "#0f5c4d"),
    "vibration": ("Vibration (mm/s)", "#1d2b27"),
    "pressure": ("Pression (bar)", "#b4570f"),
    "power": ("Puissance (kW)", "#1e7e34"),
}
# Chemins partagés (dans l'exe : à côté du .exe ; sinon à la racine du projet)
from commun import BASE, CSV_DEFAUT as DEFAULT_CSV, RES as RES_DIR  # noqa: E402


# ───────────────────────── Données ─────────────────────────
@st.cache_data(show_spinner="Chargement des données…")
def load(raw: bytes):
    df = pd.read_csv(io.BytesIO(raw), parse_dates=["timestamp"])
    n0 = len(df)
    df = (df.drop_duplicates(["equipment_id", "timestamp"])
            .sort_values(["equipment_id", "timestamp"]).reset_index(drop=True))
    return df, n0 - len(df)


def hampel(s: pd.Series, win: int = 7, k: float = 8.0) -> pd.Series:
    """Masque les points trop éloignés de la médiane locale (valeurs aberrantes)."""
    res = s - s.rolling(win, center=True, min_periods=1).median()
    mad = 1.4826 * res.abs().median()
    return s.where(res.abs() <= max(k * mad, 1e-9))


@st.cache_data
def remove_outliers(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in SENSORS:
        out[c] = out.groupby("equipment_id")[c].transform(hampel)
    return out


def runs(y) -> list[tuple[int, int]]:
    """Séquences consécutives de 1 -> liste de (début, fin) en positions."""
    d = np.diff(np.r_[0, np.asarray(y).astype(int), 0])
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1))


def events(e: pd.DataFrame) -> list[int]:
    """Position (dans e) de la dernière ligne de chaque période à risque = panne."""
    return [b for _, b in runs(e["failure_next_24h"])]


def style(fig: go.Figure, h: int) -> go.Figure:
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=50, b=10), hovermode="x unified",
                      legend=dict(orientation="h", y=1.06))
    fig.update_annotations(font=dict(size=12, color="#1d2b27"))
    return fig


def vline(fig, x, **kw):
    fig.add_shape(type="line", x0=x, x1=x, xref="x", yref="paper", y0=0, y1=1,
                  line=dict(color="#dc3545", width=2, dash="dash"), **kw)


# ───────────────────────── Barre latérale ─────────────────────────
ui.sidebar_brand()
st.sidebar.subheader("Données")
up = st.sidebar.file_uploader("Charger mon CSV", type="csv")
try:
    raw = up.getvalue() if up else DEFAULT_CSV.read_bytes()
except FileNotFoundError:
    st.error(f"Fichier « {DEFAULT_CSV.name} » introuvable : placez-le dans data/ ou chargez un CSV.")
    st.stop()
    raise SystemExit

df, n_dup = load(raw)
mask_on = st.sidebar.checkbox("Masquer les valeurs aberrantes", True)
data = remove_outliers(df) if mask_on else df
eq_id = st.sidebar.selectbox("Équipement", sorted(data["equipment_id"].unique()))
E = data[data["equipment_id"] == eq_id].reset_index(drop=True)
EV = events(E)

import json as _json
_mf = RES_DIR / "meta.json"
_m = _json.loads(_mf.read_text(encoding="utf-8")) if _mf.exists() else {}
import commun as _commun


@st.cache_resource(show_spinner=False)
def _modele_api():
    try:
        return _commun.charger_modele_api(), dict(_commun.REPLI)
    except Exception:
        return None, dict(_commun.REPLI)


_mo, _repli = _modele_api()
if _repli["actif"] and _mo:      # modèle de l'API illisible : on affiche le modèle réellement utilisé
    _m = {**_m, "nom": _mo["nom"], "seuil": _mo["seuil"]}
ui.hero("Maintenance prédictive", "Un tableau de bord pour suivre les machines, estimer le risque de panne dans les 24 prochaines heures "
        "et confronter modèles classiques et réseaux de neurones.",
        [("Données", f"{df['timestamp'].min():%d/%m/%Y} → {df['timestamp'].max():%d/%m/%Y}"),
         ("Modèle", _m.get("nom", "non entraîné")), ("Version", _m.get("version", "—")),
         ("Seuil d'alerte", f"{_m['seuil']:.3f}" if _m else "—")])
if _repli["actif"]:
    st.warning("Le modèle enregistré pour l'API (probablement XGBoost) est illisible avec les versions installées ; "
               f"l'application utilise {_m.get('nom', 'un autre modèle')} à la place. Pour retrouver XGBoost : "
               "`pip install --upgrade xgboost`.")
c = st.columns(6)
c[0].metric("Lignes", f"{len(df):,}".replace(",", " "))
c[1].metric("Équipements", df["equipment_id"].nunique())
c[2].metric("Pannes", sum(len(events(g)) for _, g in data.groupby("equipment_id")))
c[3].metric("Taux « panne < 24 h »", f"{df['failure_next_24h'].mean():.1%}")
c[4].metric("Doublons écartés", n_dup)
c[5].metric("Mesures manquantes", int(df[list(SENSORS)].isna().sum().sum()))


# ───────────────────────── Onglet 1 : évolution ─────────────────────────
def evolution():
    a, b, c1, c2, c3 = st.columns([2, 2, 1.3, 1.3, 1.3])
    sel = a.multiselect("Capteurs", list(SENSORS), default=list(SENSORS),
                        format_func=lambda k: SENSORS[k][0])
    tmin, tmax = E["timestamp"].min().date(), E["timestamp"].max().date()
    rng = b.date_input("Période", (tmin, tmax), min_value=tmin, max_value=tmax)
    d1, d2 = rng if len(rng) == 2 else (tmin, tmax)
    win = c1.selectbox("Moyenne glissante", [1, 6, 12, 24, 48],
                       format_func=lambda w: "aucune" if w == 1 else f"{w} h")
    zones = c2.checkbox("Zones « panne < 24 h »", True)
    norm = c3.checkbox("Superposer (z-score)", False)

    S = E.copy()
    for k in SENSORS:
        S[k + "_s"] = S[k].rolling(win, min_periods=1).mean() if win > 1 else S[k]
    S = S[(S["timestamp"].dt.date >= d1) & (S["timestamp"].dt.date <= d2)].reset_index(drop=True)

    if S.empty or not sel:
        st.info("Aucune donnée pour cette sélection.")
    else:
        shades = runs(S["failure_next_24h"]) if zones else []
        half = pd.Timedelta(minutes=30)

        def shade(fig, **pos):
            for s, e in shades:
                fig.add_vrect(x0=S["timestamp"][s] - half, x1=S["timestamp"][e] + half,
                              fillcolor="#dc3545", opacity=0.12, line_width=0, **pos)

        if norm:
            fig = go.Figure()
            for k in sel:
                z = (S[k + "_s"] - S[k + "_s"].mean()) / (S[k + "_s"].std() or 1)
                fig.add_scatter(x=S["timestamp"], y=z, name=SENSORS[k][0],
                                line=dict(color=SENSORS[k][1], width=1.6))
            shade(fig)
            fig.update_layout(title=f"Capteurs superposés (écarts-types) — {eq_id}")
            st.plotly_chart(style(fig, 450), width="stretch")
        else:
            fig = make_subplots(rows=len(sel), cols=1, shared_xaxes=True, vertical_spacing=0.05,
                                subplot_titles=[SENSORS[k][0] for k in sel])
            for i, k in enumerate(sel, 1):
                col = SENSORS[k][1]
                if win > 1:
                    fig.add_scatter(x=S["timestamp"], y=S[k], name="brut", showlegend=i == 1,
                                    line=dict(color=col, width=1), opacity=0.3, row=i, col=1)
                fig.add_scatter(x=S["timestamp"], y=S[k + "_s"], name=SENSORS[k][0], showlegend=False,
                                line=dict(color=col, width=1.8), row=i, col=1)
                shade(fig, row=i, col=1)
            st.plotly_chart(style(fig, 230 * len(sel) + 60), width="stretch")

# ───────────────────────── Onglet 2 : avant une panne ─────────────────────────
def avant_panne():
    if not EV:
        st.info("Aucune panne détectée pour cet équipement.")
    else:
        a, b = st.columns([2, 3])
        k_ev = a.selectbox("Panne", range(len(EV)), format_func=lambda k:
                           f"Panne {k + 1} · ≈ {E['timestamp'][EV[k]] + pd.Timedelta(hours=1):%Y-%m-%d %H:%M}")
        N = b.slider("Points avant la panne", 10, 168, 48)
        i = EV[k_ev]
        W = E.iloc[max(0, i - N + 1): i + 1].reset_index(drop=True)

        cols = st.columns(4)
        for col, (k, (lab, _)) in zip(cols, SENSORS.items()):
            v = W[k].dropna()
            if len(v) > 1 and v.iloc[0]:
                col.metric(lab, f"{v.iloc[-1]:.2f}", f"{(v.iloc[-1] - v.iloc[0]) / abs(v.iloc[0]):+.1%}",
                           delta_color="off")

        fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.05,
                            subplot_titles=[v[0] for v in SENSORS.values()])
        for r, (k, (lab, col)) in enumerate(SENSORS.items(), 1):
            fig.add_scatter(x=W["timestamp"], y=W[k], showlegend=False, name=lab,
                            mode="lines+markers" if N <= 60 else "lines",
                            line=dict(color=col, width=1.8), marker=dict(size=5), row=r, col=1)
            for s, e in runs(W["failure_next_24h"]):
                fig.add_vrect(x0=W["timestamp"][s] - pd.Timedelta(minutes=30),
                              x1=W["timestamp"][e] + pd.Timedelta(minutes=30),
                              fillcolor="#dc3545", opacity=0.12, line_width=0, row=r, col=1)
        vline(fig, W["timestamp"].iloc[-1])
        fig.update_layout(title=f"Évolution avant la panne — {eq_id} (ligne rouge : panne)")
        st.plotly_chart(style(fig, 820), width="stretch")

# ───────────────────────── Onglet 3 : profil moyen ─────────────────────────
def profil_moyen():
    a, b, c3_ = st.columns([2, 3, 1.5])
    k3 = a.selectbox("Capteur", list(SENSORS), format_func=lambda k: SENSORS[k][0])
    H = b.slider("Heures avant la panne", 12, 120, 72)
    indiv = c3_.checkbox("Afficher chaque panne", True)

    curves = []
    for _, g in data.groupby("equipment_id"):
        g = g.reset_index(drop=True)
        v = g[k3].to_numpy(float)
        for i in events(g):
            idx = np.arange(i - H, i + 1)
            curves.append(np.where(idx >= 0, v[np.clip(idx, 0, None)], np.nan))
    if not curves:
        st.info("Aucune panne dans les données.")
    else:
        M = np.vstack(curves)
        with np.errstate(all="ignore"):
            mean = np.nanmean(M, axis=0)
        x = [f"−{h} h" for h in range(H, -1, -1)]
        lab, col = SENSORS[k3]
        fig = go.Figure()
        if indiv:
            for r in M:
                fig.add_scatter(x=x, y=r, mode="lines", showlegend=False, hoverinfo="skip",
                                line=dict(color=col, width=1), opacity=0.2)
        fig.add_scatter(x=x, y=mean, name=f"Moyenne ({len(M)} pannes)", line=dict(color=col, width=3.5))
        vline(fig, x[-1])
        fig.update_layout(title=f"{lab} — profil avant panne")
        st.plotly_chart(style(fig, 520), width="stretch")
        if mean[0]:
            st.caption(f"{len(M)} pannes alignées · variation moyenne entre −{H} h et la panne : "
                       f"{(mean[-1] - mean[0]) / abs(mean[0]):+.1%}")

# ───────────────────────── Onglet 4 : prédiction IA ─────────────────────────
def prediction():
    RES = RES_DIR
    if not (RES / "predictions.csv").exists():
        st.info("Lancez d'abord : python modeles_ml_dl.py")
    else:
        T = pd.read_csv(RES / "comparaison.csv")
        P = pd.read_csv(RES / "predictions.csv", parse_dates=["timestamp"])
        if up:
            st.warning("Ces prédictions viennent du CSV utilisé à l'entraînement, pas forcément du fichier chargé.")
        st.subheader("Comparaison des modèles")
        st.dataframe(T.round(3), hide_index=True, width="stretch")
        name = st.selectbox("Modèle", T["modèle"])   # premier = meilleur en validation
        thr = st.slider("Seuil d'alerte", 0.0, 1.0, float(T.set_index("modèle").loc[name, "seuil"]), 0.001,
                        format="%.3f", key=f"seuil_{name}")

        st.subheader("Risque à la dernière mesure")
        last = P.sort_values("timestamp").groupby("equipment_id").tail(1).sort_values(name, ascending=False)
        st.dataframe(pd.DataFrame({
            "Équipement": last["equipment_id"], "Date": last["timestamp"],
            "Score de risque": last[name].round(4),
            "État": np.where(last[name] >= thr, "Alerte", "Normal")}),
            hide_index=True, width="stretch")

        st.subheader(f"Évolution du risque — {eq_id}")
        Q = P[P["equipment_id"] == eq_id].reset_index(drop=True)
        fig = go.Figure(go.Scatter(x=Q["timestamp"], y=Q[name], name="Score"))
        for s, e in runs(Q["failure_next_24h"]):
            fig.add_vrect(x0=Q["timestamp"][s], x1=Q["timestamp"][e], fillcolor="#dc3545",
                          opacity=0.15, line_width=0)
        fig.add_hline(y=thr, line_dash="dash", line_color="#dc3545")
        st.plotly_chart(style(fig, 420), width="stretch")
        test = Q.loc[Q["periode"] == "test", "timestamp"]
        if len(test):
            st.caption(f"Zones rouges : « panne < 24 h » réelle. La période de test (jamais apprise) "
                       f"commence le {test.min():%Y-%m-%d}.")


# ───────────────────────── Sections du TP, dans l'ordre de l'énoncé ─────────────────────────
import extras
import graphiques as gr
import labo
import sections as sec
import tp_plus
import ui_ex4

ML = ["Régression logistique", "Random Forest", "Gradient Boosting", "XGBoost"]
DL = ["MLP", "LSTM", "CNN 1D", "Autoencodeur"]

T = st.tabs(["1 Enjeux", "2 Architecture", "3 Compétences visées", "4 Données et analyse", "5 Étapes du projet",
             "6 Big Data (Spark)", "7 Machine Learning", "8 Deep Learning", "9 API et suivi",
             "10 À rendre", "11 Pour aller plus loin"])

with T[0]:
    st.header("1. Enjeux et problématique")
    sec.contexte()

with T[1]:
    st.header("2. Architecture technique")
    extras.architecture()

with T[2]:
    st.header("3. Compétences visées")
    sec.objectifs()

with T[3]:
    st.header("4. Données et exploration")
    st.markdown('<div class="chapo">Avant de modéliser, on regarde les données : ce qu\'elles contiennent, comment les capteurs évoluent et ce qui se passe juste avant une panne.</div>', unsafe_allow_html=True)
    s = st.tabs(["Aperçu des données", "Courbes des capteurs", "Juste avant une panne", "Profil type avant panne",
                 "Répartitions", "Questions Q1 à Q5"])
    with s[0]:
        sec.dataset(df, n_dup)
    with s[1]:
        evolution()
    with s[2]:
        avant_panne()
    with s[3]:
        profil_moyen()
    with s[4]:
        tp_plus.distributions(data, eq_id)
    with s[5]:
        ui_ex4.afficher()

with T[4]:
    st.header("5. Étapes du projet")
    sec.deroulement()

with T[5]:
    st.header("6. Traitement Big Data")
    st.markdown('<div class="chapo">Comment les données sont nettoyées, stockées en Parquet et agrégées à grande échelle.</div>', unsafe_allow_html=True)
    s = st.tabs(["Qualité et agrégations", "Croisement des tables"])
    with s[0]:
        extras.spark_tab()
    with s[1]:
        tp_plus.jointures(data, eq_id)

with T[6]:
    st.header("7. Apprentissage automatique")
    st.markdown('<div class="chapo">Trois algorithmes classiques sont comparés à une référence naïve, avec des métriques adaptées aux pannes rares.</div>', unsafe_allow_html=True)
    s = st.tabs(["Classement des modèles", "Courbes ROC et PR", "Coût et seuil d'alerte", "Variables clés et explications",
                 "Anomalies et régression", "Historique des essais", "Atelier ML"])
    with s[0]:
        extras.csv(RES_DIR / "comparaison.csv", filtre=lambda d: ~d["modèle"].isin(["LSTM", "CNN 1D", "Autoencodeur"]))
        gr.barres(ML + ["Baseline naïve"], "ml")
    with s[1]:
        gr.roc_pr(ML + ["Baseline naïve"], "ml_roc")
    with s[2]:
        gr.cout_seuil(ML, "ml_cout")
    with s[3]:
        st.subheader("Importance des variables")
        gr.importance()
        extras.csv(RES_DIR / "importance_variables.csv")
        st.subheader("Trois prédictions expliquées")
        gr.explications()
        extras.csv(RES_DIR / "explications.csv")
    with s[4]:
        extras.csv(RES_DIR / "anomalies_et_regression.csv")
    with s[5]:
        extras.csv(RES_DIR / "journal_experiences.csv")
        st.caption("MLflow : `mlflow ui --backend-store-uri sqlite:///mlflow.db`")
    with s[6]:
        labo.afficher(data, eq_id, ML + ["MLP"], "labo_ml")

with T[7]:
    st.header("8. Apprentissage profond")
    st.markdown('<div class="chapo">Des réseaux de neurones sont testés sur les mêmes données, puis mis face aux modèles classiques.</div>', unsafe_allow_html=True)
    s = st.tabs(["Neurone et activations", "Schémas des réseaux", "Courbes d'apprentissage", "ML face au Deep Learning",
                 "ROC et PR : duel ML / DL", "Coût et seuil d'alerte", "Atelier Deep Learning"])
    best_ml = _m.get("nom", "Gradient Boosting")
    with s[0]:
        import activations
        activations.afficher(data, eq_id)
    with s[1]:
        gr.architectures()
    with s[2]:
        gr.apprentissage()
    with s[3]:
        extras.ml_vs_dl()
        gr.barres([best_ml, "MLP", "LSTM", "CNN 1D", "Autoencodeur"], "dl")
    with s[4]:
        gr.roc_pr([best_ml, "MLP", "LSTM", "CNN 1D", "Autoencodeur", "Baseline naïve"], "dl_roc")
    with s[5]:
        gr.cout_seuil(["LSTM", "CNN 1D", "Autoencodeur", "MLP", best_ml], "dl_cout")
    with s[6]:
        labo.afficher(data, eq_id, ["LSTM", "CNN 1D", "MLP"], "labo_dl")

with T[8]:
    st.header("9. API et suivi en production")
    s = st.tabs(["Alertes en cours", "Risque d'une machine", "Simulateur", "Fiabilité du modèle", "API"])
    with s[0]:
        extras.globale(data, eq_id)
    with s[1]:
        prediction()
    with s[2]:
        extras.simulateur(data, eq_id)
    with s[3]:
        extras.confusion()
    with s[4]:
        st.markdown("Lancer : `uvicorn api:app` puis ouvrir http://127.0.0.1:8000/docs")
        st.code("POST /predict\n{\"equipment_id\": \"MTR-001\", \"mesures\": [{\"timestamp\": \"2026-03-31T23:00:00\", "
                "\"temperature\": 70.8, \"vibration\": 0.43, \"pressure\": 4.2, \"power\": 13.4, \"operating_hours\": 3926}]}",
                language="json")
        st.caption("Réponse : score, alerte, seuil, modèle, version, variables_contributrices. Capteurs : section 4.")

with T[9]:
    st.header("10. Pièces à rendre")
    sec.livrables()
    sec.bareme()
    st.subheader("Rapport et soutenance")
    tp_plus.rapport_tab(data, eq_id)

with T[10]:
    st.header("11. Pour aller plus loin")
    s = st.tabs(["Panorama", "Flux temps réel", "Dérive du modèle", "Coûts cloud", "SHAP"])
    with s[0]:
        sec.extensions_infra()
    with s[1]:
        tp_plus.flux(data, eq_id)
    with s[2]:
        tp_plus.derive(data, eq_id)
    with s[3]:
        tp_plus.couts(data, eq_id)
    with s[4]:
        tp_plus.shap_tab(data, eq_id)
