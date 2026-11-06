import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Définition des chemins
PROJECT_DIR = Path(__file__).resolve().parents[1]

DATA_FILE = PROJECT_DIR / "data" / "raw" / "churn.csv"
OUTPUT_DIR = PROJECT_DIR / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Chargement du dataset
df = pd.read_csv(DATA_FILE)

# Configuration graphique
sns.set_theme(style="whitegrid")

print("=" * 50)
print("EXPLORATION DU DATASET TELECOM")
print("=" * 50)

# 1. Aperçu
print("\n1. APERCU DES DONNEES")
print(df.head())

# 2. Dimensions
print("\n2. DIMENSIONS")
print(f"Nombre de lignes : {df.shape[0]}")
print(f"Nombre de colonnes : {df.shape[1]}")

# 3. Types de données
print("\n3. TYPES DE DONNEES")
print(df.dtypes)

# 4. Valeurs manquantes
print("\n4. VALEURS MANQUANTES")
print(df.isnull().sum())

# 5. Statistiques descriptives
print("\n5. STATISTIQUES DESCRIPTIVES")
print(df.describe())

# 6. Répartition du churn
print("\n6. REPARTITION DU CHURN")
print(df["churn"].value_counts())

print("\nTaux de churn :")
print(f"{df['churn'].mean() * 100:.2f}%")

# 7. Graphique de répartition du churn
plt.figure(figsize=(8, 5))

sns.countplot(data=df, x="churn")

plt.title("Répartition des clients selon le churn")
plt.xlabel("Churn (0 = Fidèle, 1 = Départ)")
plt.ylabel("Nombre de clients")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "churn_distribution.png")
plt.close()

# 8. Matrice de corrélation
plt.figure(figsize=(10, 7))

sns.heatmap(
            df.corr(numeric_only=True),
                annot=True,
                    cmap="coolwarm",
                        fmt=".2f"
                        )

plt.title("Matrice de corrélation des variables")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "correlation.png")
plt.close()

# 9. Comparaison de quelques variables selon le churn
plt.figure(figsize=(12, 5))

sns.boxplot(
            data=df,
                x="churn",
                    y="anciennete"
                    )

plt.title("Ancienneté des clients selon le churn")
plt.xlabel("Churn (0 = Fidèle, 1 = Départ)")
plt.ylabel("Ancienneté en mois")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "anciennete_churn.png")
plt.close()

print("\nGRAPHIQUES GENERES AVEC SUCCES")
print(f"Emplacement : {OUTPUT_DIR}")
