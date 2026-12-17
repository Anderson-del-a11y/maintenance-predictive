"""Réseau de neurones pédagogique et fonctions d'activation (Sigmoïde, Tanh, ReLU, Leaky ReLU, Softmax).

Deux volets :
  * démonstration pas à pas (graphe du réseau, équations Z1 et Z2, courbes, tableau, interprétation) ;
  * comparaison des 5 fonctions sur les données du projet (réseau NumPy identique pour toutes, sans TensorFlow),
    choix du meilleur modèle sur le PR-AUC de validation, résultats dans resultats_modeles/activations*.csv.
"""
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import average_precision_score

from commun import RES, SENS, add_features

ALPHA = 0.01                                           # pente négative du Leaky ReLU
NOMS = ["Sigmoïde", "Tanh", "ReLU", "Leaky ReLU", "Softmax"]
AUTO = "Meilleur modèle (automatique)"
COUL = {"Sigmoïde": "#0f5c4d", "Tanh": "#1e7e34", "ReLU": "#b4570f", "Leaky ReLU": "#6b7068", "Softmax": "#1d2b27"}
# Valeurs de l'exemple : Z1 = 6,11 et Z2 = 13,95
DEMO = {"x": [0.3, 0.4, 0.5], "w": [0.1, 2.2, 3.2], "b1": 3.6, "h": [3.5, 4.5], "y": [0.2, 1.5], "b2": 6.5}
FICHIER = RES / "activations.csv"
FICHIER_HIST = RES / "activations_historique.csv"


# ───────────────────────── Fonctions d'activation ─────────────────────────
def sigmoide(z):
    return 1 / (1 + np.exp(-np.clip(z, -60, 60)))


def leaky(z):
    return np.where(z > 0, z, ALPHA * z)


def softmax(v):
    v = np.asarray(v, float)
    e = np.exp(v - v.max())
    return e / e.sum()


FONCTIONS = {"Sigmoïde": sigmoide, "Tanh": np.tanh, "ReLU": lambda z: np.maximum(0, z), "Leaky ReLU": leaky}


def appliquer(nom, z1, z2):
    """(f(Z1), f(Z2)). Softmax porte sur le couple (Z1, Z2) : les deux sorties somment à 1."""
    if nom == "Softmax":
        p = softmax([z1, z2])
        return float(p[0]), float(p[1])
    f = FONCTIONS[nom]
    return float(f(z1)), float(f(z2))


def derivees(nom, z1, z2):
    """(f'(Z1), f'(Z2)) : proche de 0 = saturation, le gradient disparaît."""
    if nom == "Softmax":
        p1, p2 = appliquer(nom, z1, z2)
        return p1 * (1 - p1), p2 * (1 - p2)
    d = {"Sigmoïde": lambda z: sigmoide(z) * (1 - sigmoide(z)), "Tanh": lambda z: 1 - np.tanh(z) ** 2,
         "ReLU": lambda z: float(z > 0), "Leaky ReLU": lambda z: 1.0 if z > 0 else ALPHA}[nom]
    return float(d(z1)), float(d(z2))


def g(v):
    return f"{v:.5g}"


# ───────────────────────── Réseau NumPy (comparaison sur les données) ─────────────────────────
class _Reseau:
    """Perceptron multicouche (n → 32 → 16 → sortie). Sortie : sigmoïde, ou softmax à 2 neurones pour « Softmax »."""

    def __init__(self, n_in, act, sortie_softmax, rng, cachees=(32, 16)):
        self.act, self.sm = act, sortie_softmax
        tailles = [n_in, *cachees, 2 if sortie_softmax else 1]
        he = act in ("ReLU", "Leaky ReLU")             # initialisation de He pour les ReLU, Xavier sinon
        self.W = [rng.normal(0, np.sqrt((2 if he else 1) / a), (a, b)) for a, b in zip(tailles[:-1], tailles[1:])]
        self.b = [np.zeros(b) for b in tailles[1:]]
        self.m = [np.zeros_like(p) for p in self.W + self.b]
        self.v = [np.zeros_like(p) for p in self.W + self.b]
        self.t = 0

    def _f(self, z):
        return FONCTIONS[self.act](z)

    def _df(self, a):                                  # dérivée exprimée avec la sortie a = f(z)
        return {"Sigmoïde": lambda: a * (1 - a), "Tanh": lambda: 1 - a * a,
                "ReLU": lambda: (a > 0) * 1.0, "Leaky ReLU": lambda: np.where(a > 0, 1.0, ALPHA)}[self.act]()

    def avant(self, X):
        A = [X]
        for W, b in zip(self.W[:-1], self.b[:-1]):
            A.append(self._f(A[-1] @ W + b))
        z = A[-1] @ self.W[-1] + self.b[-1]
        if self.sm:
            e = np.exp(z - z.max(axis=1, keepdims=True))
            A.append(e / e.sum(axis=1, keepdims=True))
        else:
            A.append(sigmoide(z))
        return A

    def proba(self, X):
        out = self.avant(X)[-1]
        return out[:, 1] if self.sm else out[:, 0]

    def pas(self, X, y, w, lr=1e-3):
        A = self.avant(X)
        n = len(X)
        d = ((A[-1] - np.eye(2)[y]) if self.sm else (A[-1][:, 0] - y)[:, None]) * w[:, None] / n
        gW, gb = [], []
        for i in range(len(self.W) - 1, -1, -1):
            gW.insert(0, A[i].T @ d)
            gb.insert(0, d.sum(axis=0))
            if i > 0:
                d = (d @ self.W[i].T) * self._df(A[i])
        self.t += 1
        for k, (p, gr) in enumerate(zip(self.W + self.b, gW + gb)):      # Adam
            self.m[k] = 0.9 * self.m[k] + 0.1 * gr
            self.v[k] = 0.999 * self.v[k] + 0.001 * gr * gr
            p -= lr * (self.m[k] / (1 - 0.9 ** self.t)) / (np.sqrt(self.v[k] / (1 - 0.999 ** self.t)) + 1e-8)

    def parametres(self):
        return [p.copy() for p in self.W + self.b]

    def charger(self, ps):
        n = len(self.W)
        self.W, self.b = [p.copy() for p in ps[:n]], [p.copy() for p in ps[n:]]


def _preparer(data):
    import modeles_ml_dl as M
    df = data.sort_values(["equipment_id", "timestamp"]).reset_index(drop=True)
    df[SENS] = df.groupby("equipment_id")[SENS].ffill()
    tr, va, te = M.split_masks(df.timestamp)
    D, feats = add_features(df)
    X = D[feats].fillna(D.loc[tr, feats].median())
    mu, sd = X[tr].mean(), X[tr].std().replace(0, 1)
    return df, ((X - mu) / sd).to_numpy(float), df["failure_next_24h"].to_numpy(int), (tr, va, te), M


def entrainer_une(nom, X, y, tr, va, epochs=25, patience=5, seed=42, batch=256):
    """Entraîne un réseau avec la fonction d'activation `nom` ; garde l'époque au meilleur PR-AUC de validation."""
    rng = np.random.default_rng(seed)
    net = _Reseau(X.shape[1], "ReLU" if nom == "Softmax" else nom, nom == "Softmax", rng)
    poids = np.where(y[tr] == 1, (y[tr] == 0).sum() / max(int(y[tr].sum()), 1), 1.0)   # classes déséquilibrées
    Xt, yt = X[tr], y[tr]
    meilleur, params, hist, depuis = -1.0, net.parametres(), [], 0
    for _ in range(epochs):
        ordre = rng.permutation(len(Xt))
        for i in range(0, len(ordre), batch):
            k = ordre[i:i + batch]
            net.pas(Xt[k], yt[k], poids[k])
        ap = float(average_precision_score(y[va], net.proba(X[va])))
        hist.append(ap)
        if ap > meilleur:
            meilleur, params, depuis = ap, net.parametres(), 0
        else:
            depuis += 1
            if depuis >= patience:
                break
    net.charger(params)
    return net, hist


def comparer(data, epochs=25):
    """Entraîne les 5 variantes, évalue comme les autres modèles du projet, enregistre les CSV."""
    df, X, y, (tr, va, te), M = _preparer(data)
    lignes, hists = [], []
    for nom in NOMS:
        t0 = time.perf_counter()
        net, h = entrainer_une(nom, X, y, tr, va, epochs)
        p = net.proba(X)
        r = M.evaluate(nom, p[va], p[te], y[va], y[te], df[te])
        r.update({"époques": len(h), "durée_s": round(time.perf_counter() - t0, 1)})
        lignes.append(r)
        hists += [{"activation": nom, "époque": i + 1, "PR-AUC validation": v} for i, v in enumerate(h)]
    T, H = pd.DataFrame(lignes), pd.DataFrame(hists)
    RES.mkdir(exist_ok=True)
    T.to_csv(FICHIER, index=False, encoding="utf-8-sig")
    H.to_csv(FICHIER_HIST, index=False, encoding="utf-8-sig")
    return T, H


def charger():
    if FICHIER.exists():
        return pd.read_csv(FICHIER), (pd.read_csv(FICHIER_HIST) if FICHIER_HIST.exists() else None)
    return None, None


def meilleure(T):
    """Meilleur modèle : PR-AUC de validation le plus élevé (le test n'intervient pas dans le choix)."""
    return None if T is None else str(T.loc[T["PR-AUC val"].idxmax(), "modèle"])


# ───────────────────────── Graphiques ─────────────────────────
def _fleche(fig, x0, y0, x1, y1, couleur="#4a4f49", raccourci=0.28):
    d = np.hypot(x1 - x0, y1 - y0) or 1
    u = (x1 - x0) / d, (y1 - y0) / d
    fig.add_annotation(x=x1 - u[0] * raccourci, y=y1 - u[1] * raccourci, ax=x0 + u[0] * raccourci, ay=y0 + u[1] * raccourci,
                       xref="x", yref="y", axref="x", ayref="y", showarrow=True, arrowhead=2, arrowsize=1.1,
                       arrowwidth=1.6, arrowcolor=couleur, text="")


def graphe(p, z1, z2, nom, sortie, complet=True):
    """Graphe du réseau : entrées X, couche cachée H, sortie Y, biais b1 et b2."""
    fig = go.Figure()
    xs = [(0, 2.0), (0, 1.0), (0, 0.0)]
    hs = [(3.6, 1.5), (3.6, 0.5)]
    ys = (7.2, 1.0)
    for i, (x0, y0) in enumerate(xs):
        for (x1, y1) in hs:
            _fleche(fig, x0, y0, x1, y1)
        if complet:
            fig.add_annotation(x=x0 + 1.25, y=y0 + (hs[0][1] - y0) * 0.30 + (0.13 if i < 2 else -0.13), showarrow=False,
                               text=f"W{i + 1}={g(p['w'][i])}", font=dict(size=11, color="#0f5c4d"), bgcolor="rgba(255,255,255,.85)")
    for j, (x0, y0) in enumerate(hs):
        _fleche(fig, x0, y0, *ys)
        if complet:
            fig.add_annotation(x=(x0 + ys[0]) / 2, y=(y0 + ys[1]) / 2 + (0.2 if j == 0 else -0.2), showarrow=False,
                               text=f"Y{j + 1}={g(p['y'][j])}", font=dict(size=11, color="#0f5c4d"), bgcolor="rgba(255,255,255,.85)")
    for (bx, by, cible) in ((2.4, 3.0, hs), (7.2, 3.0, [ys])):
        for (x1, y1) in cible:
            _fleche(fig, bx, by, x1, y1, "#b4570f", raccourci=0.3)

    def noeuds(pts, labels, couleur, bord):
        fig.add_trace(go.Scatter(x=[a for a, _ in pts], y=[b for _, b in pts], mode="markers+text", text=labels,
                                 textfont=dict(size=11, color="#1f2421"), textposition="middle center",
                                 marker=dict(size=56, color=couleur, line=dict(color=bord, width=2)),
                                 hoverinfo="text", showlegend=False))
    noeuds(xs, [f"<b>X{i + 1}</b><br>{g(v)}" for i, v in enumerate(p["x"])], "#a9d3c6", "#0f5c4d")
    noeuds(hs, [f"<b>H{j + 1}</b><br>{g(v)}" for j, v in enumerate(p["h"])], "#c3e6cb", "#1e7e34")
    noeuds([ys], [f"<b>Y</b><br>{g(sortie)}"], "#e4f1ed", "#0f5c4d")
    noeuds([(2.4, 3.0)], [f"<b>b1</b><br>{g(p['b1'])}"], "#fbeedb", "#b4570f")
    noeuds([(7.2, 3.0)], [f"<b>b2</b><br>{g(p['b2'])}"], "#fbeedb", "#b4570f")
    fig.add_annotation(x=7.2, y=0.35, showarrow=False, text=nom, font=dict(size=12, color="#6b7068"))
    for x, t in ((0, "Couche d'entrée"), (3.6, "Couche cachée"), (7.2, "Couche de sortie")):
        fig.add_annotation(x=x, y=-0.75, showarrow=False, text=f"<b>{t}</b>", font=dict(size=13))
    fig.update_xaxes(visible=False, range=[-0.9, 8.1])
    fig.update_yaxes(visible=False, range=[-1.1, 3.6])
    fig.update_layout(height=420, margin=dict(l=0, r=0, t=10, b=0), plot_bgcolor="rgba(0,0,0,0)")
    return fig


def courbes(z1, z2, nom):
    zs = np.linspace(-10, 16, 400)
    fig = go.Figure()
    for n, f in FONCTIONS.items():
        fig.add_trace(go.Scatter(x=zs, y=f(zs), name=n, mode="lines", line=dict(color=COUL[n], width=3 if n == nom else 1.8,
                                 dash="dash" if n == "ReLU" else "solid"), opacity=1 if n == nom or nom == "Softmax" else .55))
    if nom == "Softmax":                     # softmax à 2 classes : softmax(z, 0) = sigmoïde(z)
        fig.add_trace(go.Scatter(x=zs, y=sigmoide(zs), name="Softmax (2 classes)", line=dict(color=COUL["Softmax"], width=3, dash="dot")))
    for z, lab in ((z1, "Z1"), (z2, "Z2")):
        fig.add_vline(x=z, line_dash="dot", line_color="#6b7068", annotation_text=f"{lab}={g(z)}", annotation_position="top")
    fig.update_yaxes(range=[-3, 16], title="f(z)")
    fig.update_xaxes(title="z")
    fig.update_layout(height=360, margin=dict(l=0, r=0, t=30, b=0), legend=dict(orientation="h", y=-0.2))
    return fig


def barres(z1, z2):
    v1 = [appliquer(n, z1, z2)[0] for n in NOMS]
    v2 = [appliquer(n, z1, z2)[1] for n in NOMS]
    fig = go.Figure([go.Bar(x=NOMS, y=v1, name="Z1 → f(Z1)", marker_color="#b4570f"),
                     go.Bar(x=NOMS, y=v2, name="Z2 → f(Z2)", marker_color="#b4570f")])
    if min(v1 + v2) > 0:
        fig.update_yaxes(type="log")
    fig.update_layout(barmode="group", height=360, margin=dict(l=0, r=0, t=30, b=0), legend=dict(orientation="h", y=-0.2),
                      title="Sorties f(Z1) et f(Z2)")
    return fig


# ───────────────────────── Valeurs réelles du projet ─────────────────────────
ENTREES = ["temperature", "vibration", "pressure"]
SOURCE_REELLE = "Mesures réelles du projet (équipement choisi)"
SOURCE_EXERCICE = "Valeurs de l'exercice (fixes)"


def _regression(X, y, tr):
    """Régression logistique équilibrée sur variables centrées-réduites ; coefficients ramenés aux unités d'origine."""
    from sklearn.linear_model import LogisticRegression
    mu, sd = X[tr].mean(), X[tr].std().replace(0, 1)
    m = LogisticRegression(class_weight="balanced", max_iter=2000).fit(((X - mu) / sd)[tr], y[tr])
    w = m.coef_[0] / sd.to_numpy()
    return w, float(m.intercept_[0] - np.sum(w * mu.to_numpy()))


@st.cache_data(show_spinner=False)
def valeurs_reelles(data, eq_id):
    """Remplit le réseau de l'exercice avec les données du projet (causal, appris sur la période d'entraînement) :
    X = dernières mesures de l'équipement ; W, b1 = régression logistique sur ces 3 mesures (Z1 = score de risque) ;
    H1, H2 = moyenne et maximum de Z1 sur 24 h (comme moy24/max24 du pipeline) ; Y1, Y2, b2 = 2e régression sur (H1, H2)."""
    import modeles_ml_dl as M
    df = data.sort_values(["equipment_id", "timestamp"]).reset_index(drop=True)
    df[SENS] = df.groupby("equipment_id")[SENS].ffill()
    tr, _, _ = M.split_masks(df.timestamp)
    y = df["failure_next_24h"].to_numpy(int)
    X = df[ENTREES].astype(float)
    X = X.fillna(X[tr].median())
    w, b1 = _regression(X, y, tr)
    z = pd.Series(X.to_numpy() @ w + b1, index=df.index)
    g24 = z.groupby(df["equipment_id"])
    H = pd.DataFrame({"moy": g24.transform(lambda v: v.rolling(24, min_periods=1).mean()),
                      "max": g24.transform(lambda v: v.rolling(24, min_periods=1).max())})
    wy, b2 = _regression(H, y, tr)
    i = df.index[df["equipment_id"] == eq_id][-1]
    return {"x": [float(X.loc[i, c]) for c in ENTREES], "w": [float(v) for v in w], "b1": b1,
            "h": [float(H.loc[i, "moy"]), float(H.loc[i, "max"])], "y": [float(v) for v in wy], "b2": b2,
            "date": str(df.loc[i, "timestamp"])}


# ───────────────────────── Affichage ─────────────────────────
def _parametres(defauts, cle):
    """Champs modifiables ; la clé change avec la source et l'équipement pour que les valeurs par défaut se rafraîchissent."""
    f = "%.4f"
    with st.expander("Modifier les valeurs du réseau", expanded=False):
        c = st.columns(4)
        x = [c[i].number_input(f"X{i + 1}", value=defauts["x"][i], key=f"act_{cle}_x{i}", format=f) for i in range(3)]
        w = [c[i].number_input(f"W{i + 1}", value=defauts["w"][i], key=f"act_{cle}_w{i}", format=f) for i in range(3)]
        b1 = c[3].number_input("b1", value=defauts["b1"], key=f"act_{cle}_b1", format=f)
        c = st.columns(5)
        h = [c[j].number_input(f"H{j + 1}", value=defauts["h"][j], key=f"act_{cle}_h{j}", format=f) for j in range(2)]
        y = [c[2 + j].number_input(f"Y{j + 1} (poids)", value=defauts["y"][j], key=f"act_{cle}_y{j}", format=f) for j in range(2)]
        b2 = c[4].number_input("b2", value=defauts["b2"], key=f"act_{cle}_b2", format=f)
    return {"x": x, "w": w, "b1": b1, "h": h, "y": y, "b2": b2}


def _interpretation(nom, z1, z2, T):
    f1, f2 = appliquer(nom, z1, z2)
    d1, d2 = derivees(nom, z1, z2)
    st.markdown(f"**Activation affichée : {nom}** — Z1 = {g(z1)}, Z2 = {g(z2)} → f(Z1) = {g(f1)}, f(Z2) = {g(f2)}.")
    if nom in ("Sigmoïde", "Tanh"):
        sat = max(d1, d2) < 0.05
        st.markdown(f"- La sortie est **bornée** ({'0 à 1' if nom == 'Sigmoïde' else '−1 à 1'}). "
                    f"Ici f'(Z1) = {g(d1)} et f'(Z2) = {g(d2)} : "
                    + ("la fonction est **saturée**, le gradient quasi nul freine l'apprentissage (gradient évanescent)."
                       if sat else "la fonction n'est pas saturée."))
        st.markdown("- Sigmoïde : adaptée à la **sortie** d'un problème à 2 classes (probabilité de panne). Tanh : centrée sur 0, "
                    "préférable à la sigmoïde dans les couches cachées.")
    elif nom in ("ReLU", "Leaky ReLU"):
        if min(z1, z2) > 0:
            st.markdown(f"- Z1 et Z2 sont positifs : la sortie vaut Z (f'(Z) = 1), **aucune saturation**, l'amplitude du signal "
                        f"est conservée ({g(f1)} et {g(f2)}). ReLU et Leaky ReLU donnent alors le même résultat.")
        else:
            neg = ", ".join(f"Z{i} = {g(z)}" for i, z in ((1, z1), (2, z2)) if z <= 0)
            st.markdown(f"- {neg} : négatif. **ReLU** renvoie 0 (dérivée 0 : le neurone est « éteint » et n'apprend plus), "
                        f"**Leaky ReLU** renvoie {ALPHA} × Z et garde un petit gradient. Ici f(Z1) = {g(f1)}, f(Z2) = {g(f2)}.")
        st.markdown("- ReLU met à 0 tout Z négatif (neurone « mort » possible) ; Leaky ReLU garde une pente "
                    f"de {ALPHA} pour les Z négatifs, ce qui évite ce risque. Choix courant pour les **couches cachées**.")
    else:
        st.markdown(f"- Softmax transforme (Z1, Z2) en **probabilités qui somment à 1** : {g(f1)} + {g(f2)} = {g(f1 + f2)}. "
                    f"La seconde valeur domine ({f2:.2%}) car Z2 est bien plus grand que Z1.")
        st.markdown("- Softmax sert en **sortie** quand il y a plusieurs classes ; pour une seule probabilité (panne oui/non) "
                    "la sigmoïde est équivalente.")
    st.markdown("**Quelle fonction choisir ?** Cachées : ReLU ou Leaky ReLU (simples, sans saturation) ou Tanh. "
                "Sortie : Sigmoïde (2 classes) ou Softmax (≥ 3 classes).")
    if T is not None:
        b = meilleure(T)
        ligne = T[T["modèle"] == b].iloc[0]
        st.success(f"Sur les données du projet, le meilleur modèle est **{b}** "
                   f"(PR-AUC validation {ligne['PR-AUC val']:.3f}, test {ligne['PR-AUC test']:.3f}).")


def afficher(data, eq_id):
    st.subheader("Réseau de neurones et fonctions d'activation")
    T, H = charger()
    b = meilleure(T)
    choix = st.selectbox("Fonction d'activation", [AUTO, *NOMS], key="act_choix",
                         help="« Meilleur modèle » : la fonction au meilleur PR-AUC de validation sur les données du projet.")
    if choix == AUTO:
        nom = b or "ReLU"
        st.caption(f"Choix automatique : **{nom}**" + ("" if b else " (comparaison pas encore lancée : voir l'onglet « 5) Meilleur modèle »)"))
    else:
        nom = choix
    source = st.radio("Valeurs du réseau", [SOURCE_REELLE, SOURCE_EXERCICE], horizontal=True, key="act_source")
    if source == SOURCE_REELLE:
        try:
            defauts, cle = valeurs_reelles(data, eq_id), f"r_{eq_id}"
            st.caption(f"{eq_id}, dernière mesure {defauts['date']} : X = température, vibration, pression · W, b1 = régression "
                       "logistique sur ces mesures (Z1 = score de risque) · H1, H2 = moyenne et maximum de Z1 sur 24 h · "
                       "Y1, Y2, b2 = régression sur (H1, H2). Appris sur la période d'entraînement.")
        except Exception as e:                           # noqa: BLE001
            st.warning(f"Valeurs réelles indisponibles ({e}) : valeurs de l'exercice utilisées.")
            defauts, cle = DEMO, "exercice"
    else:
        defauts, cle = DEMO, "exercice"
    p = _parametres(defauts, cle)
    z1 = float(np.dot(p["w"], p["x"]) + p["b1"])
    z2 = float(np.dot(p["h"], p["y"]) + p["b2"])
    f1, f2 = appliquer(nom, z1, z2)
    onglets = st.tabs(["Graphe complet", "1) Architecture", "2) Équations Z1 et Z2", "3) Fonctions d'activation",
                       "4) Interprétation", "5) Meilleur modèle"])

    with onglets[0]:
        st.markdown(f"##### Graphe complet du réseau — activation choisie : {nom}")
        st.plotly_chart(graphe(p, z1, z2, nom, f2), use_container_width=True, key="act_g0")
        st.latex(r"Z_1=\sum_i W_i X_i + b_1 \qquad Z_2=\sum_j H_j Y_j + b_2 \qquad Y=f(Z_2)")
        c = st.columns(4)
        c[0].metric("Z1", g(z1))
        c[1].metric("Z2", g(z2))
        c[2].metric(f"f(Z1) · {nom}", g(f1))
        c[3].metric(f"f(Z2) · {nom}", g(f2))
        st.plotly_chart(courbes(z1, z2, nom), use_container_width=True, key="act_c0")

    with onglets[1]:
        st.plotly_chart(graphe(p, z1, z2, nom, f2, complet=False), use_container_width=True, key="act_g1")
        st.table(pd.DataFrame([["Entrée", 3, "X1, X2, X3", "—"], ["Cachée", 2, "H1, H2", "poids W1..W3, biais b1"],
                               ["Sortie", 1, "Y", "poids Y1, Y2, biais b2, activation f"]],
                              columns=["Couche", "Neurones", "Valeurs", "Paramètres"]).set_index("Couche"))

    with onglets[2]:
        st.latex(r"Z_1=\sum_i W_i X_i + b_1 \qquad Z_2=\sum_j H_j Y_j + b_2")
        termes1 = " + ".join(f"{g(w)}×{g(x)}" for w, x in zip(p["w"], p["x"]))
        termes2 = " + ".join(f"{g(h)}×{g(y)}" for h, y in zip(p["h"], p["y"]))
        st.markdown(f"**Z1** = {termes1} + {g(p['b1'])} = **{g(z1)}**")
        st.markdown(f"**Z2** = {termes2} + {g(p['b2'])} = **{g(z2)}**")
        st.latex(rf"Y=f(Z_2)=\text{{{nom}}}({g(z2)})={g(f2)}")

    with onglets[3]:
        a, b_ = st.columns(2)
        a.plotly_chart(courbes(z1, z2, nom), use_container_width=True, key="act_c3")
        b_.plotly_chart(barres(z1, z2), use_container_width=True, key="act_b3")
        lignes = []
        for n in NOMS:
            r1, r2 = appliquer(n, z1, z2)
            d1, d2 = derivees(n, z1, z2)
            lignes.append({"Fonction": n, "Z1 → f": g(r1), "Z2 → f": g(r2), "f'(Z1)": g(d1), "f'(Z2)": g(d2)})
        st.markdown(f"**Tableau (Z1 = {g(z1)}, Z2 = {g(z2)})**")
        st.dataframe(pd.DataFrame(lignes), hide_index=True, use_container_width=True)

    with onglets[4]:
        _interpretation(nom, z1, z2, T)

    with onglets[5]:
        st.markdown("Les cinq fonctions sont comparées sur les **données du projet** avec le même réseau "
                    "(25 variables → 32 → 16 → sortie), les mêmes données, le même découpage chronologique et la même "
                    "graine. Pour *Softmax*, les couches cachées utilisent ReLU et la sortie est un softmax à 2 neurones. "
                    "Le meilleur modèle est choisi sur le **PR-AUC de validation** (le test ne sert qu'à contrôler).")
        epo = st.slider("Époques maximum", 5, 40, 25, key="act_epo")
        if st.button("Comparer les 5 fonctions d'activation", type="primary", key="act_btn"):
            with st.spinner("Entraînement des 5 réseaux…"):
                try:
                    T, H = comparer(data, epo)
                except Exception as e:                       # noqa: BLE001
                    st.error(f"Échec : {e}")
        if T is None:
            st.info("Aucun résultat : lancez la comparaison.")
            return
        b = meilleure(T)
        st.success(f"Meilleur modèle : **{b}**")
        fig = go.Figure([go.Bar(x=T["modèle"], y=T["PR-AUC val"], name="PR-AUC validation",
                                marker_color=[COUL[n] if n == b else "#cfc9b9" for n in T["modèle"]]),
                         go.Bar(x=T["modèle"], y=T["PR-AUC test"], name="PR-AUC test", marker_color="#a7a89c")])
        fig.update_layout(barmode="group", height=330, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=-0.2))
        fig.update_yaxes(range=[max(0, float(T[["PR-AUC val", "PR-AUC test"]].min().min()) - 0.05), 1])
        st.plotly_chart(fig, use_container_width=True, key="act_best")
        st.dataframe(T.round(4), hide_index=True, use_container_width=True)
        if H is not None:
            lc = go.Figure([go.Scatter(x=d["époque"], y=d["PR-AUC validation"], name=n, mode="lines+markers",
                                       line=dict(color=COUL[n])) for n, d in H.groupby("activation", sort=False)])
            lc.update_layout(height=320, title="PR-AUC de validation par époque", margin=dict(l=0, r=0, t=40, b=0),
                             legend=dict(orientation="h", y=-0.2))
            st.plotly_chart(lc, use_container_width=True, key="act_hist")
