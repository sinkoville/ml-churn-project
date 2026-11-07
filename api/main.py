
from pathlib import Path
import logging
import time

import joblib
import pandas as pd

from fastapi import FastAPI, Request
from pydantic import BaseModel, Field
from prometheus_fastapi_instrumentator import Instrumentator


# Chemins du projet
PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_DIR / "models" / "model.pkl"
LOG_DIR = PROJECT_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

# Configuration de la journalisation
LOG_FILE = LOG_DIR / "api.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler()
    ],
    force=True
)

logger = logging.getLogger("ml_churn_api")

logger.info("Initialisation de l'API de prédiction du churn")

# Chargement du modèle
model = joblib.load(MODEL_PATH)
logger.info("Modèle ML chargé avec succès")

# Initialisation de l'API
app = FastAPI(
    title="API de prédiction du churn",
    description="API de prédiction de résiliation des clients télécoms",
    version="1.0.0"
)

# Instrumentation pour Prometheus
Instrumentator().instrument(app).expose(app)


# Middleware de journalisation des requêtes
@app.middleware("http")
async def log_requests(request: Request, call_next):
    start_time = time.perf_counter()

    try:
        response = await call_next(request)
        duration = time.perf_counter() - start_time

        logger.info(
            "%s %s | status=%s | duration=%.3fs",
            request.method,
            request.url.path,
            response.status_code,
            duration
        )

        return response

    except Exception:
        duration = time.perf_counter() - start_time

        logger.exception(
            "%s %s | erreur | duration=%.3fs",
            request.method,
            request.url.path,
            duration
        )
        raise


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
    logger.info("Demande de prédiction reçue")

    client = pd.DataFrame(
        [data.model_dump()],
        columns=FEATURES
    )

    prediction = int(model.predict(client)[0])
    probabilite = float(model.predict_proba(client)[0][1])

    logger.info(
        "Prédiction réalisée | prediction=%s | probabilite_churn=%.4f",
        prediction,
        probabilite
    )

    return {
        "prediction": prediction,
        "interpretation": (
            "Risque de résiliation"
            if prediction == 1
            else "Client susceptible de rester"
        ),
        "probabilite_churn": round(probabilite, 4)
    }

