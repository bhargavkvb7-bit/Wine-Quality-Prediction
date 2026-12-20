
import pandas as pd

# Load dataset
data = pd.read_csv("dataset/winequality-red.csv")

print("Original Dataset Shape:", data.shape)

# Check missing values
print("\nMissing Values:")
print(data.isnull().sum())

# Remove duplicate records
data = data.drop_duplicates()

# Check again
print("\nDataset Shape After Removing Duplicates:")
print(data.shape)

# Check missing values again
print("\nMissing Values After Cleaning:")
print(data.isnull().sum())

# Display cleaned dataset
print("\nCleaned Dataset:")
print(data.head())

# Save cleaned dataset
data.to_csv("dataset/cleaned_winequality_red.csv", index=False)

print("\nCleaned dataset saved successfully!")
