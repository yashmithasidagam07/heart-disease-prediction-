import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import pickle

print("Loading dataset...")
df = pd.read_csv("heart.csv")

X = df.drop("target", axis=1)
y = df["target"]

print("Training model...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

print("Saving model...")
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ model.pkl created successfully!")

import matplotlib.pyplot as plt

importances = model.feature_importances_
plt.barh(X.columns, importances)
plt.title("Feature Importance")
plt.show()