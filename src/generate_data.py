
import pandas as pd
import numpy as np
from pathlib import Path

# Reproductibilité des résultats
np.random.seed(42)

# Nombre de clients
n = 2000

# Génération des caractéristiques clients
age = np.random.randint(18, 70, n)
anciennete = np.random.randint(1, 120, n)
revenu = np.random.randint(150000, 1000000, n)
nb_reclamations = np.random.poisson(2, n)
montant_mensuel = np.random.randint(5000, 75000, n)
retards_paiement = np.random.poisson(1, n)

# Calcul du score de risque de départ
score = (
    0.04 * nb_reclamations
    + 0.08 * retards_paiement
    - 0.015 * anciennete
    + 0.00001 * montant_mensuel
)

# Conversion du score en probabilité
probabilite = 1 / (1 + np.exp(-score))

# Génération de la variable cible
churn = (
    np.random.random(n) < probabilite
).astype(int)

# Construction du dataset
df = pd.DataFrame({
    "age": age,
    "anciennete": anciennete,
    "revenu": revenu,
    "nb_reclamations": nb_reclamations,
    "montant_mensuel": montant_mensuel,
    "retards_paiement": retards_paiement,
    "churn": churn
})

# Détermination du chemin du projet
project_dir = Path(__file__).resolve().parents[1]
output_file = project_dir / "data" / "raw" / "churn.csv"

# Sauvegarde
df.to_csv(output_file, index=False)

# Affichage des résultats
print("DATASET TELECOM GENERE AVEC SUCCES")
print("-----------------------------------")
print(f"Nombre de clients : {len(df)}")
print(f"Nombre de variables : {len(df.columns)}")
print(f"Fichier : {output_file}")

print("\nAperçu des données :")
print(df.head())

print("\nRépartition du churn :")
print(df["churn"].value_counts())

print("\nTaux de churn :")
print(f"{df['churn'].mean() * 100:.2f}%")
