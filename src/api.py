"""API : uvicorn api:app  -> http://127.0.0.1:8000/docs"""
from datetime import datetime
from typing import Optional
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from commun import RES, predire

app = FastAPI(title="Maintenance prédictive")


class Mesure(BaseModel):
    timestamp: datetime
    temperature: Optional[float] = None   # capteur en panne / mesure manquante : repris de la mesure précédente
    vibration: Optional[float] = None
    pressure: Optional[float] = None
    power: Optional[float] = None
    operating_hours: Optional[int] = None


class Demande(BaseModel):
    equipment_id: str
    mesures: list[Mesure]   # idéalement les 25 dernières heures


@app.post("/predict")
def predict(d: Demande):
    if not (RES / "modele_api.joblib").exists():
        raise HTTPException(503, "Lancez d'abord modeles_ml_dl.py")
    if not d.mesures:
        raise HTTPException(422, "Aucune mesure")
    h = pd.DataFrame([m.model_dump() for m in d.mesures]).sort_values("timestamp")
    return predire(h.assign(equipment_id=d.equipment_id))
