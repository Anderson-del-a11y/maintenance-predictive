# Maintenance prédictive

Application de maintenance prédictive : pipeline Data Lake (raw → clean → feature → serving),
modèles ML/DL, API de prédiction (FastAPI) et tableau de bord (Streamlit).

## Structure du dépôt

```
.
├── src/                    Code source Python
│   ├── app.py              Tableau de bord Streamlit (point d'entrée)
│   ├── api.py              API de prédiction (FastAPI)
│   ├── commun.py           Chemins, variables et prédiction partagés
│   ├── pipeline.py         Data Lake + traitement Spark (repli pandas)
│   ├── orchestrer.py       Enchaîne pipeline → exercice 4 → modèles
│   ├── generate_data.py    Générateur du jeu de données réaliste (capteurs, pannes, maintenance)
│   ├── modeles_ml_dl.py    Entraînement ML/DL + suivi MLflow
│   ├── analyse_exercice4.py
│   ├── flux.py · spark_streaming.py   Temps réel (Kafka / Spark)
│   ├── activations.py      Réseau pédagogique + comparaison Sigmoïde/Tanh/ReLU/Leaky ReLU/Softmax (meilleur modèle)
│   ├── ui.py · ui_ex4.py · sections.py · extras.py · graphiques.py · labo.py · tp_plus.py
│   └── run_app.py          Point d'entrée PyInstaller (.exe)
├── tests/                  Tests automatiques (pytest) : activations, variables, découpage, pipeline, API
├── data/                   maintenance_predictive.csv (30 équipements, 6 mois) · equipements.csv · evenements_maintenance.csv
├── datalake/               Zones clean / feature / serving (générées)
├── resultats_modeles/      Modèles entraînés et métriques (générés)
├── resultats_ex4/          Résultats de l'exercice 4 (générés)
├── scripts/                lancer.ps1 · build.ps1 (-Lite) · build-lite.ps1
├── deploy/                 k8s.yaml
├── docs/                   BUILD_EXE.md · DEPLOIEMENT_CLOUD.md
├── .github/workflows/      CI : tests (tests.yml) + build de l'exécutable Windows (build.yml : zip + Release sur tag v*)
├── .streamlit/config.toml  Thème Streamlit
├── Dockerfile · docker-compose.yml
└── requirements.txt · requirements-lite.txt · requirements-complet.txt · requirements-dev.txt (tests)
```

## Démarrage rapide

```powershell
.\scripts\lancer.ps1             # essentiel
.\scripts\lancer.ps1 -Complet    # + TensorFlow, PySpark, MLflow
.\scripts\build.ps1             # construit l'exécutable (-Lite : sans TensorFlow)
```

Ou manuellement (Python 3.12) :

```bash
pip install -r requirements.txt
python src/pipeline.py
python src/analyse_exercice4.py
python src/modeles_ml_dl.py
streamlit run src/app.py
```

Régénérer les données : `python src/generate_data.py [--equip 30 --jours 181 --graine 42]`, puis `python src/orchestrer.py`.

Tests : `pip install -r requirements-dev.txt && python -m pytest -q` (exécutés aussi par GitHub Actions : `.github/workflows/tests.yml`)

API : `uvicorn api:app --app-dir src` · Docker : `docker compose up -d --build`

## Documentation

- [Construire l'application PC (.exe) et GitHub Actions](docs/BUILD_EXE.md)
- [Déploiement sur une VM cloud](docs/DEPLOIEMENT_CLOUD.md)

## Notes

- Tous les scripts se lancent **depuis la racine du dépôt** ; les chemins sont calculés à partir de `src/`.
- `mlflow.db`, `datalake/raw` et les résultats sont versionnés car embarqués dans l'exécutable ; `datalake/model/` et `datalake/checkpoint/` sont recréés par `src/orchestrer.py`.
- L'exécutable Windows contient tout le projet (tableau de bord, API, pipeline, modèles, Kafka/Spark, MLflow, thème) : voir [docs/BUILD_EXE.md](docs/BUILD_EXE.md).
