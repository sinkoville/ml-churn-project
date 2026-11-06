import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)

# 1. Définition des chemins
PROJECT_DIR = Path(__file__).resolve().parents[1]

DATA_FILE = PROJECT_DIR / "data" / "raw" / "churn.csv"
MODEL_DIR = PROJECT_DIR / "models"
RESULT_DIR = PROJECT_DIR / "data" / "processed"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

# 2. Chargement des données
df = pd.read_csv(DATA_FILE)

X = df.drop("churn", axis=1)
y = df["churn"]

# 3. Séparation train / test
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("REPARTITION DES DONNEES")
print("-----------------------")
print(f"Entrainement : {len(X_train)} clients")
print(f"Test : {len(X_test)} clients")

# 4. Définition des modèles
models = {

    "logistic_regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=1000,
            random_state=42,
            class_weight="balanced"
        ))
    ]),

    "decision_tree": DecisionTreeClassifier(
        max_depth=5,
        random_state=42,
        class_weight="balanced"
    ),

    "random_forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    )
}

# 5. Entrainement et évaluation
results = []

for name, model in models.items():

    print(f"\nENTRAINEMENT : {name}")
    print("-" * 40)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "model": name,
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "f1_score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_test, probabilities),
        "balanced_accuracy": balanced_accuracy_score(
            y_test, predictions
        )
    }

    results.append(metrics)

    for metric, value in metrics.items():
        if metric != "model":
            print(f"{metric}: {value:.4f}")

    print("\nMatrice de confusion :")
    print(confusion_matrix(y_test, predictions))

    print("\nRapport de classification :")
    print(classification_report(
        y_test, predictions, zero_division=0
    ))

# 6. Comparaison des modèles
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="f1_score",
    ascending=False
)

print("\nCOMPARAISON DES MODELES")
print("-----------------------")
print(results_df.to_string(index=False))

# 7. Sauvegarde des résultats
results_df.to_csv(
    RESULT_DIR / "model_comparison.csv",
    index=False
)

# 8. Sauvegarde du Random Forest pour la suite du TP
joblib.dump(
    models["random_forest"],
    MODEL_DIR / "model.pkl"
)

print("\nMODELE RANDOM FOREST SAUVEGARDE")
print(MODEL_DIR / "model.pkl")

print("\nENTRAINEMENT TERMINE AVEC SUCCES")

