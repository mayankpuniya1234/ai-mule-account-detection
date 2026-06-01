from flask import Flask, request, jsonify
from flask_cors import CORS

import numpy as np
import pandas as pd
import joblib
import os

from sklearn.preprocessing import LabelEncoder

app = Flask(__name__)

CORS(app)

# LOAD MODEL
model = joblib.load("model.pkl")

# LOAD SCALER
scaler = joblib.load("scaler.pkl")

# IMPORTANT FEATURES
features = [
    'F115',
    'F321',
    'F527',
    'F531',
    'F670',
    'F1692',
    'F2082',
    'F2122',
    'F2582',
    'F2678',
    'F2737',
    'F2956',
    'F3043',
    'F3836',
    'F3887',
    'F3889',
    'F3891',
    'F3894'
]


# SINGLE ACCOUNT PREDICTION


@app.route('/predict', methods=['POST'])

def predict():

    data = request.json

    input_data = []

    for feature in features:

        value = data.get(feature, 0)

        input_data.append(float(value))

    input_array = np.array(input_data).reshape(1, -1)

    input_scaled = scaler.transform(input_array)

    prediction = model.predict(input_scaled)[0]

    probability = model.predict_proba(input_scaled)[0]

    risk_score = round(max(probability) * 100, 2)

    if prediction == 1:

        status = "Suspicious Mule Account"

        alert = "HIGH RISK"

    else:

        status = "Legitimate Account"

        alert = "LOW RISK"

    return jsonify({

        "prediction": int(prediction),

        "status": status,

        "risk_score": risk_score,

        "alert": alert
    })


# CSV UPLOAD + BULK ANALYSIS


@app.route('/upload', methods=['POST'])

def upload_file():

    try:

        # RECEIVE FILE
        file = request.files['file']

        # READ CSV
        df = pd.read_csv(file)

        # SELECT IMPORTANT FEATURES
        X = df[features]

        # HANDLE NULL VALUES
        X = X.fillna(0)

        # CONVERT CATEGORICAL TO NUMERIC
        for col in X.columns:

            try:

                X[col] = pd.to_numeric(X[col])

            except:

                le = LabelEncoder()

                X[col] = le.fit_transform(
                    X[col].astype(str)
                )

        # SCALE DATA
        X_scaled = scaler.transform(X)

        # PREDICTIONS
        predictions = model.predict(X_scaled)

        probabilities = model.predict_proba(X_scaled)

        results = []

        suspicious_count = 0

        high_risk = 0

        # LOOP THROUGH ALL ROWS
        for i in range(len(predictions)):

            risk_score = round(
                max(probabilities[i]) * 100,
                2
            )

            if predictions[i] == 1:

                status = "Suspicious"

                alert = "HIGH"

                suspicious_count += 1

                if risk_score > 90:

                    high_risk += 1

            else:

                status = "Legitimate"

                alert = "LOW"

            results.append({

                "account_id": f"AC{i+1000}",

                "risk_score": risk_score,

                "status": status,

                "alert": alert
            })

        # FRAUD PERCENTAGE
        fraud_probability = round(
            (suspicious_count / len(predictions)) * 100,
            2
        )

        return jsonify({

            "total_transactions": len(predictions),

            "suspicious_accounts": suspicious_count,

            "high_risk": high_risk,

            "fraud_probability": fraud_probability,

            "results": results
        })

    except Exception as e:

        return jsonify({

            "error": str(e)

        })


# RUN SERVER


if __name__ == '__main__':

    app.run(debug=True)