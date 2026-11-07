# ML Churn Prediction - Par Falikou KEITA

## 1. Présentation
Projet de Machine Learning permettant de prédire le risque de résiliation (churn) des clients d'un opérateur télécom.

## 2. Technologies
- Python 3.12
- Pandas, NumPy, Scikit-learn
- FastAPI et Uvicorn
- Docker et Docker Compose
- GitHub Actions
- Selenium et JMeter
- Elasticsearch, Logstash et Kibana
- Prometheus et Grafana

## 3. Architecture
- `data/raw` : données brutes
- `data/processed` : résultats et graphiques
- `src` : génération des données et entraînement
- `notebooks` : exploration des données
- `models` : modèle entraîné
- `api` : API de prédiction
- `tests` : tests automatisés
- `monitoring` : supervision
- `docker` : configuration Logstash

## 4. Installation
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 5. Génération et entraînement
```bash
python src/generate_data.py
python src/train.py
```

## 6. Déploiement
```bash
docker compose up -d --build
docker compose ps
```

## 7. Services
| Service | Adresse |
|---|---|
| API | http://localhost:8002 |
| Swagger | http://localhost:8002/docs |
| Elasticsearch | http://localhost:9200 |
| Kibana | http://localhost:5601 |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 |

## 8. Tests
```bash
pytest tests/test_api.py -v
```

## 9. Dépôt GitHub
https://github.com/sinkoville/ml-churn-project
