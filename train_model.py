import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import pickle

df = pd.read_csv("data/accidents.csv")

le = LabelEncoder()
df["severity"] = le.fit_transform(df["severity"])

X = df[["latitude", "longitude", "hour", "day"]]
y = df["severity"]

model = RandomForestClassifier()
model.fit(X, y)

pickle.dump(model, open("model.pkl", "wb"))
print("Model trained successfully")