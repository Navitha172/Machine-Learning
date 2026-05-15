from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

# Load model
model = pickle.load(open("model.pkl", "rb"))

wh = model["wh"]
bh = model["bh"]
wout = model["wout"]
bout = model["bout"]

def sigmoid(x):
    return 1/(1+np.exp(-x))

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    rainfall = ""
    fertilizer = ""

    if request.method == "POST":
        rainfall = request.form["rainfall"]
        fertilizer = request.form["fertilizer"]

        user = np.array([[float(rainfall), float(fertilizer)]])
        user = user / [420, 95]

        hidden = sigmoid(np.dot(user, wh) + bh)
        output = sigmoid(np.dot(hidden, wout) + bout)

        result = output * 5
        prediction = round(result[0][0], 2)

    return render_template(
        "index.html",
        prediction=prediction,
        rainfall=rainfall,
        fertilizer=fertilizer
    )
if __name__ == "__main__":
    app.run(debug=True)