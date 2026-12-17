"""Tests automatiques : python -m pytest -q   (depuis la racine du projet)."""
import numpy as np
import pandas as pd
import pytest

import activations as A
from commun import BASE, RES, SENS, add_features


def _donnees(n=60, equipements=("A", "B")):
    t = pd.date_range("2026-01-01", periods=n, freq="h")
    rng = np.random.default_rng(0)
    return pd.concat([pd.DataFrame({"timestamp": t, "equipment_id": e, "temperature": 70 + rng.normal(size=n),
                                    "vibration": 0.5 + rng.normal(size=n) * .01, "pressure": 4 + rng.normal(size=n) * .1,
                                    "power": 13 + rng.normal(size=n), "operating_hours": np.arange(n),
                                    "failure_next_24h": 0}) for e in equipements], ignore_index=True)


# ── Fonctions d'activation (exercice : Z1 = 6,11 ; Z2 = 13,95) ──
Z1 = 0.1 * 0.3 + 2.2 * 0.4 + 3.2 * 0.5 + 3.6
Z2 = 3.5 * 0.2 + 4.5 * 1.5 + 6.5


def test_z_de_l_exercice():
    assert Z1 == pytest.approx(6.11) and Z2 == pytest.approx(13.95)


@pytest.mark.parametrize("nom,attendu", [("Sigmoïde", (0.99778, 1.0)), ("Tanh", (0.99999, 1.0)),
                                         ("ReLU", (6.11, 13.95)), ("Leaky ReLU", (6.11, 13.95)),
                                         ("Softmax", (0.00039351, 0.99961))])
def test_tableau_de_l_exercice(nom, attendu):
    assert A.appliquer(nom, Z1, Z2) == pytest.approx(attendu, abs=1e-5)


def test_relu_et_leaky_differents_si_negatif():
    assert A.appliquer("ReLU", -2, -3) == (0.0, 0.0)
    assert A.appliquer("Leaky ReLU", -2, -3) == pytest.approx((-0.02, -0.03))


def test_softmax_somme_a_un():
    assert sum(A.appliquer("Softmax", -1.5, 4.0)) == pytest.approx(1.0)


@pytest.mark.parametrize("nom", A.NOMS)
def test_reseau_numpy_apprend(nom):
    rng = np.random.default_rng(1)
    X = rng.normal(size=(6000, 5))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    tr = np.arange(6000) < 4000
    va = ~tr
    net, hist = A.entrainer_une(nom, X, y, tr, va, epochs=15)
    assert hist and max(hist) > 0.9
    assert net.proba(X).shape == (6000,)


# ── Variables et prédiction ──
def test_variables_sans_information_future():
    d = _donnees()
    f1, cols = add_features(d)
    d2 = d.copy()
    d2.loc[d2.index[-1], "temperature"] = 1e6                     # on modifie seulement la dernière mesure
    f2, _ = add_features(d2)
    a = f1[(f1.equipment_id == "A")].iloc[:-1][cols].fillna(-1)
    b = f2[(f2.equipment_id == "A")].iloc[:-1][cols].fillna(-1)
    assert np.allclose(a.to_numpy(), b.to_numpy())               # le passé de l'équipement A est inchangé


def test_decoupage_chronologique():
    import modeles_ml_dl as M
    t = pd.Series(pd.date_range("2026-01-01", periods=1000, freq="h"))
    tr, va, te = M.split_masks(t)
    assert not (tr & va).any() and not (va & te).any() and not (tr & te).any()
    assert t[tr].max() < t[va].min() and t[va].max() < t[te].min()
    assert (t[va].min() - t[tr].max()) >= pd.Timedelta(hours=24)  # marge de 24 h (la cible regarde 24 h en avant)


def test_pipeline_pandas():
    import pipeline
    d = _donnees(30, ("A",))
    d = pd.concat([d, d.iloc[[5]]], ignore_index=True)           # un doublon
    d.loc[3, "temperature"] = np.nan
    c, f, _ = pipeline.avec_pandas(d)
    assert len(c) == 30 and not c["temperature"].isna().any()
    assert {"temperature_moy24", "power_max24"} <= set(f.columns)


# ── API ──
@pytest.fixture(scope="module")
def client():
    if not (RES / "modele_api.joblib").exists():
        pytest.skip("modele_api.joblib absent : lancez src/modeles_ml_dl.py")
    from fastapi.testclient import TestClient
    import api
    return TestClient(api.app)


def _corps(n=25, manquant=False):
    d = pd.read_csv(BASE / "data" / "maintenance_predictive.csv").query("equipment_id == 'MTR-001'").head(n)
    mesures = []
    for i, r in enumerate(d.to_dict("records")):
        m = {k: r[k] for k in ("timestamp", *SENS, "operating_hours")}
        if manquant and i == n - 1:
            m["temperature"] = None                               # capteur en panne sur la dernière mesure
        mesures.append({k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in m.items()})
    return {"equipment_id": "MTR-001", "mesures": mesures}


def test_api_predict(client):
    r = client.post("/predict", json=_corps())
    assert r.status_code == 200
    j = r.json()
    assert 0 <= j["score"] <= 1 and isinstance(j["alerte"], bool)


def test_api_mesure_manquante(client):
    assert client.post("/predict", json=_corps(manquant=True)).status_code == 200


def test_api_sans_mesure(client):
    assert client.post("/predict", json={"equipment_id": "x", "mesures": []}).status_code == 422
