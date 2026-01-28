import pickle
import pandas as pd

model = pickle.load(open("model.pkl", "rb"))

# Build a DataFrame with the same feature names used when training the model
# Training used: ['latitude', 'longitude', 'hour', 'day']
sample = pd.DataFrame([[12.97, 77.59, 19, 5]], columns=["latitude", "longitude", "hour", "day"])
prediction = model.predict(sample)

levels = ["Low", "Medium", "High"]
print("Predicted Risk:", levels[prediction[0]])