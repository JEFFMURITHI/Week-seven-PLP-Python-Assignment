# ==========================================
# Assignment: Data Analysis & Visualization
# Author: Jeff
# ==========================================

# Import required libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# ------------------------------
# Task 1: Load and Explore Dataset
# ------------------------------
try:
    # Load the Iris dataset from sklearn
    iris_data = load_iris(as_frame=True)
    df = iris_data.frame  # Convert to pandas DataFrame

    print("✅ Dataset loaded successfully!\n")
except FileNotFoundError:
    print("❌ Error: File not found. Please check the dataset path.")
    exit()
except Exception as e:
    print(f"❌ An error occurred: {e}")
    exit()

# Display first 5 rows
print("First 5 rows of the dataset:")
print(df.head(), "\n")

# Check dataset info
print("Dataset Information:")
print(df.info(), "\n")

# Check for missing values
print("Missing values in dataset:")
print(df.isnull().sum(), "\n")

# Clean dataset (if missing values exist)
df = df.dropna()  # Drop missing values
# df.fillna(df.mean(), inplace=True)  # Alternative: fill with mean

# ------------------------------
# Task 2: Basic Data Analysis
# ------------------------------

# Summary statistics
print("Basic Statistics:")
print(df.describe(), "\n")

# Group by species and compute mean values
group_means = df.groupby("target").mean()
print("Mean values grouped by species (target):")
print(group_means, "\n")

# Findings/Observations
print("Observation: Petal length and width differ significantly between species.\n")

# ------------------------------
# Task 3: Data Visualization
# ------------------------------

# Set seaborn style
sns.set(style="whitegrid")

# 1. Line Chart: Petal length over sample index
plt.figure(figsize=(8,5))
plt.plot(df.index, df["petal length (cm)"], label="Petal Length", color="blue")
plt.title("Line Chart - Petal Length Over Samples")
plt.xlabel("Sample Index")
plt.ylabel("Petal Length (cm)")
plt.legend()
plt.show()

# 2. Bar Chart: Average petal length per species
plt.figure(figsize=(8,5))
sns.barplot(x="target", y="petal length (cm)", data=df, estimator="mean", palette="viridis")
plt.title("Bar Chart - Average Petal Length per Species")
plt.xlabel("Species (0=setosa, 1=versicolor, 2=virginica)")
plt.ylabel("Average Petal Length (cm)")
plt.show()

# 3. Histogram: Sepal length distribution
plt.figure(figsize=(8,5))
plt.hist(df["sepal length (cm)"], bins=20, color="orange", edgecolor="black")
plt.title("Histogram - Sepal Length Distribution")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter Plot: Sepal length vs Petal length
plt.figure(figsize=(8,5))
sns.scatterplot(x="sepal length (cm)", y="petal length (cm)", hue="target", data=df, palette="deep")
plt.title("Scatter Plot - Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()

# ------------------------------
# Final Notes
# ------------------------------
print("✅ Data analysis and visualization complete!")
