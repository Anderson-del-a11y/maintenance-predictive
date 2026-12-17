# Transformer le projet en application PC (.exe)

## En local (PowerShell, Python 3.12 64 bits)
    Set-ExecutionPolicy -Scope Process Bypass
    .\scripts\build.ps1          # avec TensorFlow (LSTM / CNN 1D)
    .\scripts\build.ps1 -Lite    # sans TensorFlow  (équivalent : .\scripts\build-lite.ps1)

Résultat : `dist\MaintenancePredictive\MaintenancePredictive.exe`
Distribuer le dossier entier, pas seulement le .exe.

## Ce que contient l'exécutable
- **Tableau de bord** (par défaut) avec le thème de `.streamlit/config.toml`, appliqué au lancement.
- **Tous les scripts** de `src/` : API, pipeline, exercice 4, modèles, orchestration, Kafka, Spark Streaming.
- **Bibliothèques** : Streamlit, Plotly, scikit-learn, SHAP, python-pptx, FastAPI, Uvicorn, Kafka, PySpark, MLflow
  (+ TensorFlow/Keras hors version « Lite »).
- **À côté de l'exe** : `data/`, `datalake/`, `resultats_modeles/`, `resultats_ex4/`, `mlflow.db`, `docs/`, `deploy/`, `README.md`.
  Les scripts écrivent leurs résultats dans ce même dossier.

## Utilisation en ligne de commande
    MaintenancePredictive.exe                      tableau de bord
    MaintenancePredictive.exe --api [port]         API  -> http://127.0.0.1:8000/docs
    MaintenancePredictive.exe --pipeline           Data Lake
    MaintenancePredictive.exe --analyse            exercice 4
    MaintenancePredictive.exe --modeles            entraînement ML/DL + MLflow
    MaintenancePredictive.exe --orchestrer [h]     enchaîne les trois étapes (+ registre de modèles)
    MaintenancePredictive.exe --flux produire|consommer     Kafka (serveur Kafka requis)
    MaintenancePredictive.exe --spark-streaming    Spark Streaming (Java + Kafka requis)
    MaintenancePredictive.exe --run script.py      n'importe quel script de src/
    MaintenancePredictive.exe --verifier           contrôle des modules/bibliothèques embarqués
    MaintenancePredictive.exe --test               entraîne les modèles du labo (contrôle)
    MaintenancePredictive.exe --help

Les boutons « Relancer l'analyse » et « Réentraîner maintenant » du tableau de bord fonctionnent aussi dans l'exe.

## Prérequis externes (non embarquables)
- Java pour Spark (sinon repli automatique sur pandas dans `--pipeline`).
- Un serveur Kafka pour `--flux` et `--spark-streaming` (`docker compose up -d kafka`).

## Avec GitHub (build automatique, rien à installer chez vous)
    git init
    git add .
    git commit -m "Projet maintenance prédictive"
    git branch -M main
    git remote add origin https://github.com/VOTRE_NOM/VOTRE_DEPOT.git
    git push -u origin main

**Build manuel** : onglet Actions -> « Build application Windows (exe) » -> Run workflow -> choisir `complet`, `lite` ou `les-deux`.
Le `.zip` prêt à l'emploi est dans « Artifacts » en bas de la page du run (conservé 30 jours).

**Release publique** (le `.zip` est attaché à la page Releases du dépôt) :

    git tag v1.0.0
    git push origin v1.0.0

Le workflow construit l'exe sur un serveur Windows, puis le contrôle (`--verifier`, `--analyse`, et `--test` pour la
version complète) avant de produire le `.zip`. Dézipper puis lancer `MaintenancePredictive.exe` : rien à installer.
Version complète : plusieurs Go (TensorFlow, PySpark) ; la version `lite` est nettement plus légère.
