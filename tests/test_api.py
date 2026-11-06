from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_accueil():
    response = client.get("/")
    assert response.status_code == 200


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is True


def test_prediction():
    data = {
        "age": 35,
        "anciennete": 8,
        "revenu": 4500000,
        "nb_reclamations": 4,
        "montant_mensuel": 250000,
        "retards_paiement": 3
    }

    response = client.post("/predict", json=data)

    assert response.status_code == 200
    result = response.json()

    assert result["prediction"] in [0, 1]
    assert 0 <= result["probabilite_churn"] <= 1


def test_donnees_invalides():
    data = {
        "age": 10,
        "anciennete": 8,
        "revenu": 4500000,
        "nb_reclamations": 4,
        "montant_mensuel": 250000,
        "retards_paiement": 3
    }

    response = client.post("/predict", json=data)

    assert response.status_code == 422

