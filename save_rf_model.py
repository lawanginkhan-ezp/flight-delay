"""
Script to save the Random Forest model from the notebook
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import joblib

print("Loading and preparing data...")

# Read the flights data
df = pd.read_csv('data/flights.csv')

# Remove rows with missing values
df = df.dropna(subset=['Carrier', 'OriginAirportID', 'DestAirportID'])

# Prepare features for the model
X = df[['Month', 'DayofMonth', 'DayOfWeek', 'OriginAirportID', 'DestAirportID', 'CRSDepTime']]
y = df['DepDel15']

# Remove any rows with missing target values
X = X[y.notna()]
y = y[y.notna()]

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training set size: {len(X_train)}")
print(f"Test set size: {len(X_test)}")

# Train Random Forest model
print("\nTraining Random Forest model...")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10, n_jobs=-1)
rf_model.fit(X_train, y_train)

# Evaluate
from sklearn.metrics import accuracy_score
y_pred = rf_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Random Forest Accuracy: {accuracy:.4f}")

# Save the model
print("\nSaving Random Forest model...")
joblib.dump(rf_model, 'flight_delay_model_rf.pkl')
print(f"✓ Random Forest model saved to 'flight_delay_model_rf.pkl' (Accuracy: {accuracy:.4f})")

print("\nDone!")
