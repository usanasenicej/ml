import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import tensorflow as tf
from tensorflow import keras
import joblib

# Load the preprocessed data
df = pd.read_csv("../processed_vulnerabilities.csv")

# Feature Engineering
from sklearn.preprocessing import LabelEncoder
encoder = LabelEncoder()
df["Description_Encoded"] = encoder.fit_transform(df["Description"])

# Define features and labels
X = df[["Description_Encoded"]]
y = df["Severity"]

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Random Forest
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
y_pred = rf_model.predict(X_test)
print("Random Forest Accuracy:", accuracy_score(y_test, y_pred))

# Save Random Forest model
joblib.dump(rf_model, "../models/random_forest_model.pkl")

# Train Neural Network
nn_model = keras.Sequential([
    keras.layers.Dense(64, activation='relu', input_shape=(1,)),
    keras.layers.Dense(32, activation='relu'),
    keras.layers.Dense(1, activation='linear')
])
nn_model.compile(optimizer='adam', loss='mse', metrics=['mae'])
nn_model.fit(X_train, y_train, epochs=10, batch_size=32)

# Save Neural Network model
nn_model.save("../models/neural_network_model.h5")

# Evaluate Neural Network
loss, mae = nn_model.evaluate(X_test, y_test)
print("Neural Network MAE:", mae)
