import numpy as np
import pickle

# Load model
model = pickle.load(open("model.pkl", "rb"))

wh = model["wh"]
bh = model["bh"]
wout = model["wout"]
bout = model["bout"]

def sigmoid(x):
    return 1/(1+np.exp(-x))

# User input
rainfall = float(input("Enter rainfall (mm): "))
fertilizer = float(input("Enter fertilizer (kg/acre): "))

# Normalize using same scale
user = np.array([[rainfall, fertilizer]])
user = user / [420, 95]   # max values from dataset

# Prediction
hidden = sigmoid(np.dot(user, wh) + bh)
output = sigmoid(np.dot(hidden, wout) + bout)

result = output * 5

print(f"🌱 Predicted Crop Yield: {result[0][0]:.2f} tons/hectare")