from flask import Flask, render_template, request
import numpy as np
import pandas as pd
import pickle
import os

app = Flask(__name__)

# ------------------------------
# Load Model & Preprocessor
# ------------------------------

MODEL_PATH = os.path.join("src", "artifacts", "model.pkl")
PREPROCESSOR_PATH = os.path.join("src", "artifacts", "preprocessor.pkl")

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

with open(PREPROCESSOR_PATH, "rb") as f:
    preprocessor = pickle.load(f)


# ------------------------------
# Home route
# ------------------------------
@app.route("/")
def index():
    return render_template("index.html")


# ------------------------------
# Prediction route
# ------------------------------
@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Collect data from form
        data = {
            "gender": request.form.get("gender"),
            "SeniorCitizen": request.form.get("SeniorCitizen"),
            "Partner": request.form.get("Partner"),
            "Dependents": request.form.get("Dependents"),
            "tenure": request.form.get("tenure"),
            "PhoneService": request.form.get("PhoneService"),
            "MultipleLines": request.form.get("MultipleLines"),
            "InternetService": request.form.get("InternetService"),
            "OnlineSecurity": request.form.get("OnlineSecurity"),
            "OnlineBackup": request.form.get("OnlineBackup"),
            "DeviceProtection": request.form.get("DeviceProtection"),
            "TechSupport": request.form.get("TechSupport"),
            "StreamingTV": request.form.get("StreamingTV"),
            "StreamingMovies": request.form.get("StreamingMovies"),
            "Contract": request.form.get("Contract"),
            "PaperlessBilling": request.form.get("PaperlessBilling"),
            "PaymentMethod": request.form.get("PaymentMethod"),
            "MonthlyCharges": request.form.get("MonthlyCharges"),
            "TotalCharges": request.form.get("TotalCharges")
        }

        # Convert to DataFrame
        df = pd.DataFrame([data])

        # Transform input using preprocessor
        transformed_data = preprocessor.transform(df)

        # Predict churn (0 or 1)
        prediction = model.predict(transformed_data)[0]

        result = "Customer Will Churn ❌" if prediction == 1 else "Customer Will Not Churn ✔"

        return render_template("home.html", result=result)

    except Exception as e:
        return render_template("home.html", result=f"Error: {e}")


# ------------------------------
# Run App
# ------------------------------
if __name__ == "__main__":
    app.run(debug=True)
