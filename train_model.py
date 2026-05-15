import numpy as np
import pandas as pd
import pickle

# Load dataset
data = pd.read_csv("dataset/crop_yield_dataset_100.csv")

X = data.iloc[:, 0:2].values
y = data.iloc[:, 2:3].values

# Normalize
X = X / np.amax(X, axis=0)
y = y / 5

# Activation functions
def sigmoid(x):
    return 1/(1+np.exp(-x))

def derivatives_sigmoid(x):
    return x*(1-x)

# Parameters
epoch = 8000
lr = 0.1
input_neurons = 2
hidden_neurons = 4
output_neurons = 1

# Initialize weights
wh = np.random.uniform(size=(input_neurons, hidden_neurons))
bh = np.random.uniform(size=(1, hidden_neurons))
wout = np.random.uniform(size=(hidden_neurons, output_neurons))
bout = np.random.uniform(size=(1, output_neurons))

# Training
for i in range(epoch):

    # Forward
    hidden_input = np.dot(X, wh) + bh
    hidden_output = sigmoid(hidden_input)

    final_input = np.dot(hidden_output, wout) + bout
    output = sigmoid(final_input)

    # Backprop
    error = y - output
    d_output = error * derivatives_sigmoid(output)

    error_hidden = d_output.dot(wout.T)
    d_hidden = error_hidden * derivatives_sigmoid(hidden_output)

    # Update weights
    wout += hidden_output.T.dot(d_output) * lr
    bout += np.sum(d_output, axis=0, keepdims=True) * lr
    wh += X.T.dot(d_hidden) * lr
    bh += np.sum(d_hidden, axis=0, keepdims=True) * lr

    # Print loss
    if i % 1000 == 0:
        loss = np.mean(np.square(error))
        print(f"Epoch {i}, Loss: {loss}")

# Save model
model = {"wh": wh, "bh": bh, "wout": wout, "bout": bout}
pickle.dump(model, open("model.pkl", "wb"))

print("✅ Model trained and saved!")