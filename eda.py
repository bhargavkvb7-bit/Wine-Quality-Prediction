
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load cleaned dataset
data = pd.read_csv("dataset/cleaned_winequality_red.csv")

# 1. Wine Quality Distribution
plt.figure(figsize=(8, 5))
sns.countplot(data=data, x="quality")
plt.title("Wine Quality Distribution")
plt.xlabel("Quality Score")
plt.ylabel("Number of Wines")
plt.show()

# 2. Alcohol vs Wine Quality
plt.figure(figsize=(8, 5))
sns.boxplot(data=data, x="quality", y="alcohol")
plt.title("Alcohol vs Wine Quality")
plt.show()

# 3. Volatile Acidity vs Wine Quality
plt.figure(figsize=(8, 5))
sns.boxplot(data=data, x="quality", y="volatile acidity")
plt.title("Volatile Acidity vs Wine Quality")
plt.show()

# 4. Correlation Heatmap
plt.figure(figsize=(12, 8))
sns.heatmap(data.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Between Wine Properties")
plt.show()

print("EDA Completed!")
