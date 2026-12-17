"""Variables et prédiction partagées par l'entraînement, l'API et l'application."""
import sqlite3
import sys
from pathlib import Path
import joblib
import pandas as pd

BASE = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent.parent
EXE = getattr(sys, "frozen", False)
CSV_DEFAUT = BASE / "data" / "maintenance_predictive.csv"
RES = BASE / "resultats_modeles"
SENS = ["temperature", "vibration", "pressure", "power"]


def relocaliser_mlflow():
    """mlflow.db enregistre des chemins absolus : on les ramène au dossier courant du projet."""
    db = BASE / "mlflow.db"
    if not db.exists():
        return
    racine = (BASE / "mlruns").as_uri()
    try:
        con = sqlite3.connect(db)
        with con:
            for table, col in (("experiments", "artifact_location"), ("runs", "artifact_uri"),
                               ("logged_models", "artifact_location"), ("model_versions", "storage_location")):
                try:
                    lignes = con.execute(f"SELECT rowid, {col} FROM {table}").fetchall()
                except sqlite3.OperationalError:
                    continue
                for rowid, v in lignes:
                    if v and "/mlruns/" in v:
                        neuf = racine + "/" + v.split("/mlruns/", 1)[1]
                        if neuf != v:
                            con.execute(f"UPDATE {table} SET {col}=? WHERE rowid=?", (neuf, rowid))
        con.close()
    except sqlite3.Error as e:
        print("Chemins MLflow non mis à jour :", e)


relocaliser_mlflow()


def commande(script, *args):
    """Commande pour lancer un script du projet : `python src/x.py` en source, `exe --run x.py` une fois packagé."""
    if EXE:
        return [sys.executable, "--run", script, *args]
    return [sys.executable, str(BASE / "src" / script), *args]


def add_features(df):
    d = df.copy()
    g = d.groupby("equipment_id")
    for s in SENS:
        for w in (6, 24):
            d[f"{s}_moy{w}"] = g[s].transform(lambda v: v.rolling(w, min_periods=1).mean())
            d[f"{s}_std{w}"] = g[s].transform(lambda v: v.rolling(w, min_periods=2).std())
        d[f"{s}_delta24"] = d[s] - g[s].shift(24)
    return d, [c for c in d.columns if c not in ("timestamp", "equipment_id", "failure_next_24h")]


REPLI = {"actif": False, "raison": ""}


def charger_modele_api() -> dict:
    """Charge le modèle de l'API. Si le fichier est illisible (par ex. modèle XGBoost enregistré avec une version
    plus récente de XGBoost que celle installée), se rabat sur le meilleur modèle scikit-learn disponible."""
    try:
        return joblib.load(RES / "modele_api.joblib")
    except Exception as e:                                    # noqa: BLE001 : toute erreur de lecture déclenche le repli
        REPLI.update(actif=True, raison=f"{type(e).__name__} : {e}")
        import json
        table = pd.read_csv(RES / "comparaison.csv").set_index("modèle")
        meta = json.loads((RES / "meta.json").read_text(encoding="utf-8")) if (RES / "meta.json").exists() else {}
        for nom in ("Gradient Boosting", "Random Forest", "Régression logistique"):
            f = RES / f"{nom.replace(' ', '_')}.joblib"
            if nom in table.index and f.exists():
                try:
                    pack = joblib.load(f)
                except Exception:                              # noqa: BLE001
                    continue
                return {**pack, "nom": nom, "version": meta.get("version", "repli"), "seuil": float(table.loc[nom, "seuil"])}
        raise

def predire(historique: pd.DataFrame) -> dict:
    """historique : mesures d'UN équipement, triées par date ; score de la dernière."""
    m = charger_modele_api()
    h = historique.copy()
    h[SENS] = h[SENS].astype(float).ffill()
    D, _ = add_features(h)
    x = D[m["variables"]].tail(1).astype(float).fillna(m["mediane"])
    score = float(m["modele"].predict_proba(x)[0, 1])
    # contribution = baisse du score quand la variable est remise à sa médiane
    contrib = {}
    for v in m["variables"]:
        x2 = x.copy()
        x2[v] = m["mediane"][v]
        contrib[v] = score - float(m["modele"].predict_proba(x2)[0, 1])
    top = sorted(contrib.items(), key=lambda kv: -abs(kv[1]))[:5]
    return {"score": score, "alerte": score >= m["seuil"], "seuil": m["seuil"], "modele": m["nom"],
            "version": m["version"], "variables_contributrices": dict(top)}
