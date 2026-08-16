import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

# Load and clean dataset
df = pd.read_csv("winequality-red.csv")
df.drop_duplicates(inplace=True)

X = df.drop("quality", axis=1)
y = df["quality"]

# Fit scaler and model
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = LinearRegression()
model.fit(X_scaled, y)

# Save both scaler and model artifacts
joblib.dump(scaler, "scaler.pkl")
joblib.dump(model, "model.pkl")

print("Model and Scaler saved successfully.")