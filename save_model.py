
import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

# Load dataset
data = pd.read_csv("dataset/cleaned_winequality_red.csv")

# Separate features and target

X = data.drop(columns=["quality", "Id"], errors="ignore")
y = data["quality"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Random Forest
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Save model
with open("wine_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("Random Forest model saved successfully!")
