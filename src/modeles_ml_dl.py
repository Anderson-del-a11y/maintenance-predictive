"""Maintenance prédictive : prédire « panne dans les 24 h » (Machine Learning + Deep Learning)

Installer :  pip install pandas numpy scikit-learn tensorflow joblib
Lancer    :  python modeles_ml_dl.py [chemin_du_csv]

Résultats dans resultats_modeles/ :
  comparaison.csv, risque_actuel.csv, et les modèles sauvegardés.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import json, time
from sklearn.ensemble import IsolationForest
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import confusion_matrix, mean_absolute_error
from sklearn.neural_network import MLPClassifier
from commun import BASE, CSV_DEFAUT, add_features, predire
try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None
try:
    import tensorflow as tf
    from tensorflow.keras import Sequential, layers
    from tensorflow.keras.callbacks import EarlyStopping
except ImportError:
    tf = None

SEED = 42
if tf:
    tf.keras.utils.set_random_seed(SEED)

CSV = Path(sys.argv[1]) if len(sys.argv) > 1 else CSV_DEFAUT
OUT = BASE / "resultats_modeles"
OUT.mkdir(exist_ok=True)

SENS = ["temperature", "vibration", "pressure", "power"]
RAW = SENS + ["operating_hours"]
TARGET = "failure_next_24h"
WINDOW = 24                 # heures d'historique vues par les réseaux
C_FN, C_FP = 10.0, 1.0      # coût d'une panne manquée / d'une fausse alerte


# ───────────────────────── Préparation ─────────────────────────
def load():
    df = pd.read_csv(CSV, parse_dates=["timestamp"])
    df = (df.drop_duplicates(["equipment_id", "timestamp"])
            .sort_values(["equipment_id", "timestamp"]).reset_index(drop=True))
    # remplissage par le passé uniquement (aucune information future)
    df[SENS] = df.groupby("equipment_id")[SENS].ffill()
    return df


def split_masks(t):
    """Découpage chronologique 60/20/20, avec 24 h de marge entre les périodes
    (la cible regarde 24 h en avant)."""
    c1, c2 = t.quantile(0.6), t.quantile(0.8)
    gap = pd.Timedelta(hours=24)
    return ((t <= c1 - gap).to_numpy(),
            ((t > c1) & (t <= c2 - gap)).to_numpy(),
            (t > c2).to_numpy())


def sequences(df, X):
    """Pour chaque ligne : les WINDOW dernières heures du même équipement."""
    S = np.zeros((len(df), WINDOW, X.shape[1]), dtype="float32")
    for idx in df.groupby("equipment_id").indices.values():
        V = X[idx]
        padded = np.vstack([np.repeat(V[:1], WINDOW - 1, axis=0), V])
        windows = np.lib.stride_tricks.sliding_window_view(padded, WINDOW, axis=0)
        S[idx] = windows.transpose(0, 2, 1)
    return S


# ───────────────────────── Évaluation ─────────────────────────
def cost(y, p, thr):
    alert = p >= thr
    return C_FN * np.sum((y == 1) & ~alert) + C_FP * np.sum((y == 0) & alert)


def best_threshold(y, p):
    grid = np.unique(np.quantile(p, np.linspace(0, 1, 201)))
    return float(grid[np.argmin([cost(y, p, t) for t in grid])])


def detected_failures(df, p, thr):
    """Nombre de pannes avec au moins une alerte dans les 24 h qui précèdent."""
    found = total = 0
    for idx in df.reset_index(drop=True).groupby("equipment_id").indices.values():
        y = df[TARGET].to_numpy()[idx]
        d = np.diff(np.r_[0, y, 0])
        for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
            total += 1
            found += int((p[idx][a:b] >= thr).any())
    return f"{found}/{total}"


def evaluate(name, p_va, p_te, y_va, y_te, df_te):
    thr = best_threshold(y_va, p_va)          # seuil choisi sur la validation seulement
    yhat = (p_te >= thr).astype(int)
    return {"modèle": name,
            "PR-AUC val": average_precision_score(y_va, p_va),
            "PR-AUC test": average_precision_score(y_te, p_te),
            "ROC-AUC test": roc_auc_score(y_te, p_te),
            "précision": precision_score(y_te, yhat, zero_division=0),
            "rappel": recall_score(y_te, yhat, zero_division=0),
            "F1": f1_score(y_te, yhat, zero_division=0),
            "coût": cost(y_te, p_te, thr),
            "pannes détectées": detected_failures(df_te, p_te, thr),
            "seuil": thr}


# ───────────────────────── Réseaux de neurones ─────────────────────────
def build_lstm(n):
    return Sequential([layers.Input((WINDOW, n)),
                       layers.LSTM(32),
                       layers.Dropout(0.3),
                       layers.Dense(16, activation="relu"),
                       layers.Dense(1, activation="sigmoid")])


def build_cnn(n):
    return Sequential([layers.Input((WINDOW, n)),
                       layers.Conv1D(32, 5, padding="causal", activation="relu"),
                       layers.Conv1D(32, 5, padding="causal", dilation_rate=2, activation="relu"),
                       layers.GlobalMaxPooling1D(),
                       layers.Dropout(0.3),
                       layers.Dense(16, activation="relu"),
                       layers.Dense(1, activation="sigmoid")])


def build_autoencoder(n):
    """Autoencodeur LSTM : apprend à reconstruire les séquences normales ; une erreur élevée = comportement inhabituel."""
    return Sequential([layers.Input((WINDOW, n)),
                       layers.LSTM(16),
                       layers.RepeatVector(WINDOW),
                       layers.LSTM(16, return_sequences=True),
                       layers.TimeDistributed(layers.Dense(n))])


def score_autoencodeur(model, S, ref):
    """Erreur de reconstruction par séquence, ramenée dans [0, 1[ (0 = normal, proche de 1 = très inhabituel)."""
    err = np.concatenate([np.mean((model.predict(S[i:i + 4096], verbose=0) - S[i:i + 4096]) ** 2, axis=(1, 2))
                          for i in range(0, len(S), 4096)])
    return 1.0 - np.exp(-err / ref)


def arch_keras(model):
    """Description des couches d'un réseau Keras (pour le schéma de l'application)."""
    lignes = [{"couche": "Entrée", "type": "Input", "forme": "×".join(str(d) for d in model.input_shape[1:]),
               "paramètres": 0, "détail": f"{WINDOW} h × {len(RAW)} capteurs"}]
    for l in model.layers:
        c = l.get_config()
        det = (f"{c['units']} unités" if "units" in c and l.__class__.__name__ in ("LSTM", "Dense") else
               f"{c['filters']} filtres, noyau {c['kernel_size'][0]}, dilatation {c['dilation_rate'][0]}"
               if l.__class__.__name__ == "Conv1D" else f"taux {c['rate']}" if "rate" in c else "")
        if l.__class__.__name__ == "Dense":
            det += f", {c['activation']}"
        lignes.append({"couche": l.name, "type": l.__class__.__name__,
                       "forme": "×".join(str(d) for d in l.output.shape[1:]),
                       "paramètres": int(l.count_params()), "détail": det})
    return lignes


def arch_mlp(pipe, n_in):
    """Couches du MLP scikit-learn."""
    m = pipe[-1]
    tailles = [n_in, *m.hidden_layer_sizes, 1]
    lignes = [{"couche": "Entrée", "type": "Input", "forme": str(n_in), "paramètres": 0,
               "détail": "variables agrégées (fenêtres 6 h / 24 h)"}]
    for i, (a, b) in enumerate(zip(tailles[:-1], tailles[1:])):
        sortie = i == len(tailles) - 2
        lignes.append({"couche": f"dense_{i + 1}", "type": "Dense", "forme": str(b), "paramètres": a * b + b,
                       "détail": f"{b} unités, {'sigmoid' if sortie else m.activation}"})
    return lignes


def hist_keras(name, h):
    n = len(h.history["loss"])
    best = int(np.argmax(h.history["val_pr_auc"])) + 1
    return [{"modèle": name, "époque": i + 1, "loss": h.history["loss"][i], "val_loss": h.history["val_loss"][i],
             "pr_auc": h.history["pr_auc"][i], "val_pr_auc": h.history["val_pr_auc"][i],
             "val_accuracy": np.nan, "meilleure_époque": best} for i in range(n)]


def hist_mlp(pipe):
    m = pipe[-1]
    n = len(m.loss_curve_)
    best = int(np.argmax(m.validation_scores_)) + 1
    return [{"modèle": "MLP", "époque": i + 1, "loss": m.loss_curve_[i], "val_loss": np.nan, "pr_auc": np.nan,
             "val_pr_auc": np.nan, "val_accuracy": m.validation_scores_[i], "meilleure_époque": best}
            for i in range(n)]


def main():
    df = load()
    D, feats = add_features(df)
    tr, va, te = split_masks(df["timestamp"])
    y = df[TARGET].to_numpy()
    for name, m in (("train", tr), ("validation", va), ("test", te)):
        print(f"{name:<10} : {m.sum():>6} lignes, {y[m].mean():.2%} de cas à risque")

    results, probas, infos = [], {}, {}
    historique, architectures = [], {}

    # ── Machine Learning ──
    med = D.loc[tr, feats].median()             # imputation apprise sur le train
    X = D[feats].fillna(med)
    ml = {
        "Régression logistique": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced")),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=10, class_weight="balanced_subsample",
            n_jobs=-1, random_state=SEED),
        "Gradient Boosting": HistGradientBoostingClassifier(
            max_depth=4, learning_rate=0.05, max_iter=200, l2_regularization=1.0,
            class_weight="balanced", early_stopping=False, random_state=SEED),
    }
    if XGBClassifier:
        ml["XGBoost"] = XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=float((y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1)),
            eval_metric="aucpr", n_jobs=-1, random_state=SEED)
    for name, model in ml.items():
        print(f"\nEntraînement : {name}")
        t0 = time.perf_counter(); model.fit(X[tr], y[tr]); t1 = time.perf_counter()
        probas[name] = model.predict_proba(X)[:, 1]
        infos[name] = [t1 - t0, (time.perf_counter() - t1) / len(X) * 1e6]
        joblib.dump({"modele": model, "variables": feats, "mediane": med},
                    OUT / f"{name.replace(' ', '_')}.joblib")

    mlp = make_pipeline(StandardScaler(), MLPClassifier((32, 16), alpha=0.01, early_stopping=True, random_state=SEED))
    t0 = time.perf_counter(); mlp.fit(X[tr], y[tr]); t1 = time.perf_counter()
    probas["MLP"] = mlp.predict_proba(X)[:, 1]
    infos["MLP"] = [t1 - t0, (time.perf_counter() - t1) / len(X) * 1e6]
    historique += hist_mlp(mlp)
    architectures["MLP"] = arch_mlp(mlp, len(feats))
    joblib.dump({"modele": mlp, "variables": feats, "mediane": med}, OUT / "MLP.joblib")
    # baseline naïve : risque constant égal à la prévalence du train
    probas["Baseline naïve"] = np.full(len(y), y[tr].mean())
    infos["Baseline naïve"] = [0, 0]

    # ── Deep Learning ──
    raw = D[RAW].fillna(D.loc[tr, RAW].median())
    scaler = StandardScaler().fit(raw[tr])
    S = sequences(df, scaler.transform(raw).astype("float32"))
    joblib.dump(scaler, OUT / "scaler_dl.joblib")
    weights = {0: 1.0, 1: float((y[tr] == 0).sum() / (y[tr] == 1).sum())}
    for name, builder in ((("LSTM", build_lstm), ("CNN 1D", build_cnn)) if tf else ()):
        t0 = time.perf_counter()
        print(f"\nEntraînement : {name}")
        model = builder(len(RAW))
        model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy",
                      metrics=[tf.keras.metrics.AUC(curve="PR", name="pr_auc")])
        h = model.fit(S[tr], y[tr], validation_data=(S[va], y[va]), epochs=30, batch_size=256,
                  class_weight=weights, verbose=2,
                  callbacks=[EarlyStopping(monitor="val_pr_auc", mode="max", patience=5,
                                           restore_best_weights=True)])
        t1 = time.perf_counter()
        historique += hist_keras(name, h)
        architectures[name] = arch_keras(model)
        probas[name] = model.predict(S, batch_size=1024, verbose=0).ravel()
        infos[name] = [t1 - t0, (time.perf_counter() - t1) / len(S) * 1e6]
        model.save(OUT / f"{name.replace(' ', '_')}.keras")

    if tf:      # autoencodeur : entraîné sur les séquences SANS risque uniquement (non supervisé)
        name = "Autoencodeur"
        print(f"\nEntraînement : {name}")
        t0 = time.perf_counter()
        normal = tr & (y == 0)
        ae = build_autoencoder(len(RAW))
        ae.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")
        ae.fit(S[normal], S[normal], validation_data=(S[va & (y == 0)], S[va & (y == 0)]), epochs=15, batch_size=256,
               verbose=2, callbacks=[EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)])
        t1 = time.perf_counter()
        ref = float(np.median(np.mean((ae.predict(S[normal][:20000], verbose=0) - S[normal][:20000]) ** 2, axis=(1, 2))))
        probas[name] = score_autoencodeur(ae, S, ref)
        infos[name] = [t1 - t0, (time.perf_counter() - t1) / len(S) * 1e6]
        architectures[name] = arch_keras(ae)
        ae.save(OUT / "Autoencodeur.keras")

    pd.DataFrame(historique).to_csv(OUT / "historique_entrainement.csv", index=False, encoding="utf-8-sig")
    (OUT / "architectures.json").write_text(json.dumps(architectures, ensure_ascii=False, indent=1), encoding="utf-8")

    # ── Comparaison ──
    for name, p in probas.items():
        results.append(evaluate(name, p[va], p[te], y[va], y[te], df[te]))
    for r in results:
        n = r["modèle"]
        tn, fp, fn, tp = confusion_matrix(y[te], probas[n][te] >= r["seuil"], labels=[0, 1]).ravel()
        f = OUT / (n.replace(" ", "_") + (".keras" if n in ("LSTM", "CNN 1D", "Autoencodeur") else ".joblib"))
        r.update({"VN": tn, "FP": fp, "FN": fn, "VP": tp, "taux FN": fn / max(fn + tp, 1),
                  "entraînement_s": infos[n][0], "inférence_µs": infos[n][1],
                  "taille_Ko": f.stat().st_size / 1024 if f.exists() else 0})
    table = pd.DataFrame(results).sort_values("PR-AUC val", ascending=False)
    table.to_csv(OUT / "comparaison.csv", index=False, encoding="utf-8-sig")
    print("\n" + table.round(3).to_string(index=False))
    df[["equipment_id", "timestamp", TARGET]].assign(
        periode=np.select([tr, va, te], ["entraînement", "validation", "test"], "marge"),
        **probas).to_csv(OUT / "predictions.csv", index=False)
    print(f"\nPrévalence sur le test (PR-AUC d'un modèle au hasard) : {y[te].mean():.3f}")

    version = time.strftime("%Y%m%d-%H%M")
    # API / simulateur : meilleur modèle scikit-learn selon la validation
    nom = table[table["modèle"].isin([*ml, "MLP"])].iloc[0]["modèle"]
    pack = joblib.load(OUT / f"{nom.replace(' ', '_')}.joblib")
    meta = {"nom": nom, "version": version, "seuil": float(table.set_index("modèle").loc[nom, "seuil"])}
    joblib.dump({**pack, **meta}, OUT / "modele_api.joblib")
    (OUT / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    imp = permutation_importance(pack["modele"], X[va], y[va], scoring="average_precision",
                                 n_repeats=3, random_state=SEED)
    pd.DataFrame({"variable": feats, "importance": imp.importances_mean}).nlargest(10, "importance").to_csv(
        OUT / "importance_variables.csv", index=False)
    # trois prédictions expliquées : vraie alerte, panne manquée, fausse alerte si disponibles
    p, a, lignes = probas[nom], probas[nom] >= meta["seuil"], []
    for cas, masque in (("vraie alerte", a & (y == 1)), ("panne manquée", ~a & (y == 1)), ("fausse alerte", a & (y == 0))):
        idx = np.flatnonzero(masque & te)
        if len(idx):
            i = idx[np.argmax(p[idx])]
            g = df.iloc[:i + 1]
            r = predire(g[g.equipment_id == df.equipment_id[i]].tail(48))
            lignes.append({"cas": cas, "équipement": df.equipment_id[i], "date": df.timestamp[i], "score": r["score"],
                           "explication": ", ".join(f"{k} ({v:+.2f})" for k, v in r["variables_contributrices"].items())})
    pd.DataFrame(lignes).to_csv(OUT / "explications.csv", index=False)
    # Isolation Forest (sans étiquette) et régression linéaire (température à +1 h)
    iso = IsolationForest(random_state=SEED).fit(X[tr])
    ap = average_precision_score(y[te], -iso.score_samples(X[te]))
    suiv = df.groupby("equipment_id")["temperature"].shift(-1)
    ok = suiv.notna().to_numpy()
    reg = LinearRegression().fit(X[tr & ok], suiv[tr & ok])
    pd.DataFrame([{"méthode": "Isolation Forest", "métrique": "PR-AUC test", "valeur": ap},
                  {"méthode": "Régression linéaire (température +1 h)", "métrique": "MAE test",
                   "valeur": mean_absolute_error(suiv[te & ok], reg.predict(X[te & ok]))}]).to_csv(
        OUT / "anomalies_et_regression.csv", index=False)
    # journal des expériences (+ MLflow s'il est installé)
    j = OUT / "journal_experiences.csv"
    table.assign(version=version).to_csv(j, mode="a", header=not j.exists(), index=False)
    try:
        import mlflow
        mlflow.set_tracking_uri("sqlite:///" + (OUT.parent / "mlflow.db").as_posix())
        mlflow.set_experiment("maintenance_predictive")
        for r in table.to_dict("records"):
            with mlflow.start_run(run_name=f"{r['modèle']}-{version}"):
                mlflow.set_tag("version", version)
                mlflow.log_param("modele", r["modèle"])
                mlflow.log_param("seuil", float(r["seuil"]))
                mlflow.log_metrics({k: float(r[c]) for k, c in
                                    (("pr_auc_test", "PR-AUC test"), ("rappel", "rappel"), ("f1", "F1"),
                                     ("taux_fn", "taux FN"), ("entrainement_s", "entraînement_s"),
                                     ("inference_us", "inférence_µs"), ("taille_ko", "taille_Ko"))})
                f = OUT / (r["modèle"].replace(" ", "_") + (".keras" if r["modèle"] in ("LSTM", "CNN 1D", "Autoencodeur") else ".joblib"))
                if f.exists():
                    mlflow.log_artifact(str(f), artifact_path="modele")   # modèle sauvegardé dans MLflow
        # meilleur modèle scikit-learn : enregistré dans le registre MLflow
        import mlflow.sklearn
        with mlflow.start_run(run_name=f"meilleur-{nom}-{version}"):
            mlflow.log_params({"modele": nom, "seuil": meta["seuil"], "version": version})
            mlflow.sklearn.log_model(pack["modele"], artifact_path="modele", serialization_format="cloudpickle",
                                     registered_model_name="maintenance_predictive")
    except Exception as e:
        print("MLflow ignoré :", e)

    # Meilleur modèle choisi sur la validation (jamais sur le test)
    best = table.iloc[0]
    now = df[["equipment_id", "timestamp"]].assign(score=probas[best["modèle"]])
    now = now.groupby("equipment_id").tail(1).sort_values("score", ascending=False)
    now["alerte"] = now["score"] >= best_threshold(y[va], probas[best["modèle"]][va])
    now.to_csv(OUT / "risque_actuel.csv", index=False)
    print(f"\nModèle retenu : {best['modèle']}")
    print("\nÉquipements les plus à risque à la dernière mesure :")
    print(now.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
