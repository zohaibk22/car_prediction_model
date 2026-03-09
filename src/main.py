import joblib
import pandas as pd
from flask import Flask, request, jsonify

model = joblib.load('model.pkl')

app = Flask(__name__)


@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    df = pd.DataFrame([data])
    prediction =model.predict(df)
    pred = prediction[0]
    return jsonify({'prediction': pred})

if __name__ == "__main__":
    print("Starting the Flask application...")
    app.run(debug=True)