# Usage : .\lancer.ps1            (essentiel)
#         .\lancer.ps1 -Complet   (+ TensorFlow, PySpark, MLflow)
param([switch]$Complet)
Set-Location (Split-Path $PSScriptRoot -Parent)
function Verifier { if ($LASTEXITCODE -ne 0) { throw "Étape en échec (voir le message ci-dessus)" } }
if (-not (Test-Path "venv")) { py -3.12 -m venv venv; Verifier }
$py = ".\venv\Scripts\python.exe"
$req = if ($Complet) { "requirements-complet.txt" } else { "requirements.txt" }
& $py -m pip install -r $req; Verifier
& $py src\pipeline.py; Verifier
& $py src\analyse_exercice4.py; Verifier
if ($Complet -or -not (Test-Path "resultats_modeles\modele_api.joblib")) { & $py src\modeles_ml_dl.py; Verifier }
& $py -m streamlit run src\app.py
