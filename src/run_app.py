"""Point d'entrée unique (PyInstaller et développement) : tableau de bord, API, pipeline, modèles, flux…

    MaintenancePredictive.exe                       tableau de bord (par défaut)
    MaintenancePredictive.exe --api [port]          API de prédiction (http://127.0.0.1:8000/docs)
    MaintenancePredictive.exe --pipeline            Data Lake (raw/clean/feature/serving)
    MaintenancePredictive.exe --analyse             exercice 4
    MaintenancePredictive.exe --modeles             entraînement ML/DL + MLflow
    MaintenancePredictive.exe --orchestrer [h]      pipeline + exercice 4 + modèles (+ registre)
    MaintenancePredictive.exe --flux produire|consommer     Kafka
    MaintenancePredictive.exe --spark-streaming     Spark Structured Streaming (Java + Kafka requis)
    MaintenancePredictive.exe --run script.py [...] n'importe quel script du projet
    MaintenancePredictive.exe --verifier            contrôle des modules et bibliothèques embarqués
    MaintenancePredictive.exe --test                entraîne les modèles du labo (contrôle)
"""
import os
import runpy
import sys
from pathlib import Path


def resource_path(rel: str) -> str:
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, rel)


ALIAS = {"--pipeline": "pipeline.py", "--analyse": "analyse_exercice4.py", "--modeles": "modeles_ml_dl.py",
         "--orchestrer": "orchestrer.py", "--flux": "flux.py", "--spark-streaming": "spark_streaming.py"}
MODULES = ["commun", "api", "ui", "ui_ex4", "sections", "extras", "graphiques", "labo", "tp_plus", "modeles_ml_dl", "activations"]
BIBLIOTHEQUES = ["streamlit", "plotly", "sklearn", "joblib", "pyarrow", "shap", "pptx", "fastapi", "uvicorn",
                 "kafka", "pyspark", "mlflow", "tensorflow"]      # tensorflow : absent de la version « lite »

# Fichiers et dossiers livrés à côté de l'exécutable (copiés par scripts/build.ps1)
ATTENDUS = ["data/maintenance_predictive.csv", "datalake/raw", "datalake/clean", "datalake/feature",
            "datalake/serving/qualite.json", "datalake/model",
            "resultats_modeles/comparaison.csv", "resultats_modeles/modele_api.joblib",
            "resultats_modeles/meta.json", "resultats_modeles/activations.csv", "resultats_ex4/rapport.txt",
            "mlflow.db", "mlruns", "docs/DEPLOIEMENT_CLOUD.md", "docs/BUILD_EXE.md", "deploy/k8s.yaml",
            "docker-compose.yml", "Dockerfile", "README.md", ".streamlit/config.toml",
            "requirements.txt", "requirements-lite.txt", "requirements-complet.txt", "src"]


def lancer_script(nom, args):
    """Exécute un script du projet dans ce processus, comme `python nom args`."""
    chemin = resource_path(nom)
    if not os.path.exists(chemin):
        sys.exit(f"Script introuvable : {nom}")
    sys.path.insert(0, resource_path("."))
    sys.argv = [chemin, *args]
    runpy.run_path(chemin, run_name="__main__")


def lancer_api(args):
    import uvicorn
    sys.path.insert(0, resource_path("."))
    from api import app
    uvicorn.run(app, host="127.0.0.1", port=int(args[0]) if args else 8000)


def lancer_spark_streaming(args):
    """Spark télécharge le connecteur Kafka correspondant à sa version (accès réseau au premier lancement)."""
    import pyspark
    scala = "2.13" if int(pyspark.__version__.split(".")[0]) >= 4 else "2.12"
    os.environ.setdefault("PYSPARK_SUBMIT_ARGS",
                          f"--packages org.apache.spark:spark-sql-kafka-0-10_{scala}:{pyspark.__version__} pyspark-shell")
    lancer_script("spark_streaming.py", args)


def verifier():
    import importlib
    sys.path.insert(0, resource_path("."))
    bad = 0
    for m in MODULES + BIBLIOTHEQUES:
        try:
            importlib.import_module(m)
            etat = "OK"
        except Exception as e:                       # noqa: BLE001
            etat = f"ABSENT ({type(e).__name__})"
            bad += m != "tensorflow"
        print(f"{m:16s}{etat}", flush=True)
    for s in ("app.py", *ALIAS.values()):
        ok = os.path.exists(resource_path(s))
        print(f"{s:24s}{'OK' if ok else 'ABSENT'}", flush=True)
        bad += not ok
    if getattr(sys, "frozen", False):        # fichiers livrés à côté de l'exécutable
        for f in ATTENDUS:
            ok = (Path(sys.executable).parent / f).exists()
            print(f"{f:40s}{'OK' if ok else 'ABSENT'}", flush=True)
            bad += not ok
        cfg = os.path.exists(resource_path(".streamlit/config.toml"))  # thème embarqué dans l'exe
        print(f"{'.streamlit/config.toml (embarqué)':40s}{'OK' if cfg else 'ABSENT'}", flush=True)
        bad += not cfg
    sys.exit(1 if bad else 0)


def tester_modeles():
    sys.path.insert(0, resource_path("."))
    import pandas as pd
    import labo
    from commun import BASE
    d = pd.read_csv(os.path.join(BASE, "data", "maintenance_predictive.csv"), parse_dates=["timestamp"])
    d = d.drop_duplicates(["equipment_id", "timestamp"])
    for nom in labo.NOMS:
        print(nom, "OK", round(labo.entrainer(d, nom, 1)[0]["PR-AUC test"], 3), flush=True)
    sys.exit(0)


def drapeaux_theme():
    """Lit .streamlit/config.toml (embarqué dans l'exe) et le transmet à Streamlit sous forme d'options."""
    import tomllib
    for c in (Path(resource_path(".streamlit/config.toml")),
              Path(__file__).resolve().parent.parent / ".streamlit" / "config.toml"):
        if c.exists():
            theme = tomllib.loads(c.read_text(encoding="utf-8")).get("theme", {})
            return [f"--theme.{k}={v}" for k, v in theme.items()]
    return []


def lancer_dashboard():
    from streamlit.web import cli as stcli
    sys.argv = [
        "streamlit", "run", resource_path("app.py"),
        "--global.developmentMode=false",
        "--server.headless=false",
        "--browser.gatherUsageStats=false",
        *drapeaux_theme(),
    ]
    sys.exit(stcli.main())


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] in ("-h", "--help", "--aide"):
        print(__doc__)
    elif a[:1] == ["--test"]:
        tester_modeles()
    elif a[:1] == ["--verifier"]:
        verifier()
    elif a[:1] == ["--api"]:
        lancer_api(a[1:])
    elif a[:1] == ["--spark-streaming"]:
        lancer_spark_streaming(a[1:])
    elif a[:1] == ["--run"] and len(a) > 1:
        lancer_script(a[1], a[2:])
    elif a and a[0] in ALIAS:
        lancer_script(ALIAS[a[0]], a[1:])
    else:
        lancer_dashboard()
