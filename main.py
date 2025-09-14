
# Imports
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# ============================
# Task 1: Load and Explore Dataset
# ============================

print("Welcome to the Ubuntu Data Explorer 🌍")
print("A mindful journey of data analysis\n")

try:
    # Load the Iris dataset from sklearn
    iris_data = load_iris(as_frame=True)
    df = iris_data.frame

    print("✓ Dataset successfully loaded!\n")
    print("First five rows of the dataset:")
    print(df.head())

    # Check structure
    print("\nDataset Info:")
    print(df.info())

    # Check for missing values
    print("\nMissing Values per Column:")
    print(df.isnull().sum())

    # Cleaning: drop missing values (though Iris has none)
    df = df.dropna()

except FileNotFoundError:
    print("✗ File not found. Please check your dataset path.")
except Exception as e:
    print(f"✗ An error occurred: {e}")

# ============================
# Task 2: Basic Data Analysis
# ============================

print("\nBasic Statistics:")
print(df.describe())

# Grouping by species and taking mean of numerical features
grouped = df.groupby("target").mean()
print("\nAverage measurements per species (grouped by target):")
print(grouped)

# Map target numbers to species names for clarity
df["species"] = df["target"].map(dict(zip(range(3), iris_data.target_names)))

# ============================
# Task 3: Data Visualization
# ============================

plt.style.use("seaborn-v0_8")  # prettier style

# 1. Line Chart – trend of sepal length across samples
plt.figure(figsize=(8,5))
plt.plot(df.index, df["sepal length (cm)"], label="Sepal Length")
plt.title("Line Chart: Sepal Length across Samples")
plt.xlabel("Sample Index")
plt.ylabel("Sepal Length (cm)")
plt.legend()
plt.show()

# 2. Bar Chart – average petal length per species
plt.figure(figsize=(8,5))
sns.barplot(x="species", y="petal length (cm)", data=df, ci=None, palette="viridis")
plt.title("Bar Chart: Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Avg Petal Length (cm)")
plt.show()

# 3. Histogram – distribution of sepal width
plt.figure(figsize=(8,5))
plt.hist(df["sepal width (cm)"], bins=15, color="skyblue", edgecolor="black")
plt.title("Histogram: Distribution of Sepal Width")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter Plot – Sepal length vs Petal length
plt.figure(figsize=(8,5))
sns.scatterplot(
    x="sepal length (cm)", 
    y="petal length (cm)", 
    hue="species", 
    data=df, 
    palette="deep"
)
plt.title("Scatter Plot: Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()

# ============================
# Observations
# ============================

print("\nFindings and Observations:")
print("- Iris setosa generally has smaller petal length compared to other species.")
print("- Sepal length shows variation but overlaps across species.")
print("- Histograms reveal that sepal width has a fairly balanced spread.")
print("- Scatter plot shows clear clustering by species, useful for classification.")

print("\nAnalysis complete – Community strengthened through shared insights!")
