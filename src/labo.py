"""Entraîner et tester en direct n'importe quel modèle, LSTM et CNN compris."""
import time
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import graphiques
import modeles_ml_dl as M
from commun import SENS, add_features

NOMS = ["Régression logistique", "Random Forest", "Gradient Boosting", "XGBoost", "MLP", "LSTM", "CNN 1D"]


def entrainer(data, nom, epochs=5):
    df = data.sort_values(["equipment_id", "timestamp"]).reset_index(drop=True)
    df[SENS] = df.groupby("equipment_id")[SENS].ffill()
    tr, va, te = M.split_masks(df.timestamp)
    y = df.failure_next_24h.to_numpy()
    t0 = time.perf_counter()
    if nom in ("LSTM", "CNN 1D"):
        import tensorflow as tf
        tf.keras.utils.set_random_seed(42)
        raw = df[M.RAW]
        raw = raw.fillna(raw[tr].median())
        S = M.sequences(df, StandardScaler().fit(raw[tr]).transform(raw).astype("float32"))
        model = (M.build_lstm if nom == "LSTM" else M.build_cnn)(len(M.RAW))
        model.compile(optimizer="adam", loss="binary_crossentropy",
                      metrics=[tf.keras.metrics.AUC(curve="PR", name="pr_auc")])
        h = model.fit(S[tr], y[tr], validation_data=(S[va], y[va]), epochs=epochs, batch_size=256, verbose=0,
                  class_weight={0: 1.0, 1: float((y[tr] == 0).sum() / y[tr].sum())})
        p = model.predict(S, batch_size=1024, verbose=0).ravel()
        hist = pd.DataFrame(M.hist_keras(nom, h))
    else:
        D, feats = add_features(df)
        X = D[feats].fillna(D.loc[tr, feats].median())
        model = {"Régression logistique": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced")),
                 "Random Forest": lambda: RandomForestClassifier(100, min_samples_leaf=10, class_weight="balanced", random_state=42),
                 "Gradient Boosting": lambda: HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, class_weight="balanced", early_stopping=False),
                 "XGBoost": lambda: __import__("xgboost").XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.05, scale_pos_weight=float((y[tr] == 0).sum() / max(y[tr].sum(), 1)), eval_metric="aucpr", random_state=42),
                 "MLP": lambda: make_pipeline(StandardScaler(), MLPClassifier((32, 16), alpha=0.01, early_stopping=True, random_state=42))}[nom]()
        model.fit(X[tr], y[tr])
        p = model.predict_proba(X)[:, 1]
        hist = pd.DataFrame(M.hist_mlp(model)) if nom == "MLP" else None
    res = M.evaluate(nom, p[va], p[te], y[va], y[te], df[te])
    res["durée_s"] = round(time.perf_counter() - t0, 1)
    return res, df[["equipment_id", "timestamp"]].assign(score=p, période=np.select([tr, va, te], ["train", "validation", "test"], "marge")), hist


def afficher(data, eq_id, noms=None, cle="labo"):
    """noms : sous-ensemble de NOMS proposé ; cle : préfixe des clés de widgets (un labo par section)."""
    noms = noms or NOMS
    nom = st.selectbox("Modèle à exécuter", noms, key=f"{cle}_nom")
    epochs = st.slider("Époques (LSTM / CNN)", 1, 30, 5, key=f"{cle}_ep")
    if st.button("Entraîner et tester", key=f"{cle}_btn", type="primary"):
        with st.spinner(f"Entraînement de {nom}…"):
            try:
                st.session_state[cle] = entrainer(data, nom, epochs)
            except Exception as e:
                st.error(f"Échec : {e}")
    if cle in st.session_state:
        res, P, hist = st.session_state[cle]
        st.write(f"**Résultat : {res['modèle']}** (seuil {res['seuil']:.3f})")
        st.dataframe(pd.DataFrame([res]), hide_index=True)
        st.line_chart(P[P.equipment_id == eq_id].set_index("timestamp").score)
        if hist is not None:
            graphiques.courbes_historique(hist, f"Courbes d'apprentissage — {res['modèle']}", key=f"{cle}_hist")
