# Construit MaintenancePredictive.exe avec TOUS les éléments du projet :
# tableau de bord, API, pipeline, modèles, exercice 4, Kafka/Spark, MLflow, thème, données et résultats.
# Usage :  .\scripts\build.ps1          (avec TensorFlow : LSTM et CNN 1D)
#          .\scripts\build.ps1 -Lite    (sans TensorFlow)
param([switch]$Lite)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
function Verifier { if ($LASTEXITCODE -ne 0) { throw "Étape en échec (voir le message ci-dessus)" } }

if (-not (Test-Path "venv")) { py -3.12 -m venv venv; Verifier }
& .\venv\Scripts\Activate.ps1
$req = if ($Lite) { "requirements-lite.txt" } else { "requirements-complet.txt" }
pip install -r $req; Verifier

# Paquets dont les métadonnées doivent être embarquées (si installés)
function Installe($nom) {
    python -c "import importlib.metadata as m,sys; sys.exit(0 if any((d.metadata['Name'] or '').lower()==sys.argv[1] for d in m.distributions()) else 1)" $nom
    return ($LASTEXITCODE -eq 0)
}

$opts = @("--noconfirm", "--name", "MaintenancePredictive", "--paths", "src",
          "--collect-all", "streamlit", "--collect-all", "plotly", "--collect-all", "sklearn",
          "--collect-all", "shap", "--collect-all", "pptx",
          "--collect-all", "fastapi", "--collect-all", "uvicorn",
          "--collect-all", "kafka", "--collect-all", "pyspark", "--collect-all", "mlflow",
          "--hidden-import", "joblib", "--hidden-import", "pyarrow",
          "--add-data", ".streamlit;.streamlit")          # thème de l'application
if (-not $Lite) { $opts += @("--collect-all", "tensorflow", "--collect-all", "keras") }
foreach ($p in "streamlit", "plotly", "mlflow", "mlflow-skinny", "mlflow-tracing", "pyspark", "fastapi", "uvicorn", "kafka-python") {
    if (Installe $p) { $opts += @("--copy-metadata", $p) }
}
# Tous les scripts de src/ : embarqués comme fichiers (streamlit run, --run) ET comme modules importables
foreach ($f in Get-ChildItem "src\*.py") {
    if ($f.Name -ne "run_app.py") { $opts += @("--add-data", "src\$($f.Name);.", "--hidden-import", $f.BaseName) }
}
$opts += "src\run_app.py"

pyinstaller @opts; Verifier

# Données, résultats et documentation à côté de l'exécutable
$dist = "dist\MaintenancePredictive"
foreach ($d in "data", "resultats_modeles", "resultats_ex4", "datalake", "docs", "deploy", "mlruns", "src", ".streamlit") {
    if (Test-Path $d) { Copy-Item $d "$dist\" -Recurse -Force } else { Write-Host "Absent (ignoré) : $d" }
}
foreach ($f in "mlflow.db", "README.md", "docker-compose.yml", "Dockerfile",
               "requirements.txt", "requirements-lite.txt", "requirements-complet.txt") {
    if (Test-Path $f) { Copy-Item $f "$dist\" -Force } else { Write-Host "Absent (ignoré) : $f" }
}
Get-ChildItem $dist -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force
Write-Host "Terminé : $dist\MaintenancePredictive.exe   (aide : MaintenancePredictive.exe --help)"
