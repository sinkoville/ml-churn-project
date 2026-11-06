
from pathlib import Path

import joblib
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel, Field
from prometheus_fastapi_instrumentator import Instrumentator


# Chemins du projet
PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_DIR / "models" / "model.pkl"

# Chargement du modèle
model = joblib.load(MODEL_PATH)

# Initialisation de l'API
app = FastAPI(
    title="API de prédiction du churn",
    description="API de prédiction de résiliation des clients télécoms",
    version="1.0.0"
)

# Instrumentation pour Prometheus
Instrumentator().instrument(app).expose(app)


# Structure des données reçues
class ClientData(BaseModel):
    age: int = Field(ge=18, le=100)
    anciennete: int = Field(ge=1, le=120)
    revenu: float = Field(ge=0)
    nb_reclamations: int = Field(ge=0)
    montant_mensuel: float = Field(ge=0)
    retards_paiement: int = Field(ge=0)


# Colonnes attendues par le modèle
FEATURES = [
    "age",
    "anciennete",
    "revenu",
    "nb_reclamations",
    "montant_mensuel",
    "retards_paiement"
]


@app.get("/")
def accueil():
    return {
        "message": "Bienvenue sur l'API de prédiction du churn",
        "statut": "operationnel"
    }


@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": True}


@app.post("/predict")
def predict(data: ClientData):
    client = pd.DataFrame(
        [data.model_dump()],
        columns=FEATURES
    )

    prediction = int(model.predict(client)[0])
    probabilite = float(model.predict_proba(client)[0][1])

    return {
        "prediction": prediction,
        "interpretation": (
            "Risque de résiliation"
            if prediction == 1
            else "Client susceptible de rester"
        ),
        "probabilite_churn": round(probabilite, 4)
    }

