import os
import pickle
from flask import Flask, request, render_template

app = Flask(__name__)

# Load Ridge Regression model and StandardScaler using absolute paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ridge_model = pickle.load(open(os.path.join(BASE_DIR, 'models', 'ridge_reg.pickle'), 'rb'))
standard_scaler = pickle.load(open(os.path.join(BASE_DIR, 'models', 'scaler.pickle'), 'rb'))


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predictdata", methods=['GET', 'POST'])
def predict_data():
    if request.method == 'POST':
        Temperature = float(request.form.get('Temperature'))
        RH = float(request.form.get('RH'))
        Ws = float(request.form.get('Ws'))
        Rain = float(request.form.get('Rain'))
        FFMC = float(request.form.get('FFMC'))
        DMC = float(request.form.get('DMC'))
        ISI = float(request.form.get('ISI'))
        Classes = float(request.form.get('Classes'))
        Region = float(request.form.get('Region'))

        new_data_scaled = standard_scaler.transform([[Temperature, RH, Ws, Rain, FFMC, DMC, ISI, Classes, Region]])
        result = ridge_model.predict(new_data_scaled)

        return render_template('home.html', results=round(float(result[0]), 2), form_data=request.form)
    else:
        return render_template("home.html")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)