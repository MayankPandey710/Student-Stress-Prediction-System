import pandas as pd
import joblib
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

# 1. Load the saved models and column structure
artifacts = joblib.load("student_models.pkl")
lr_model = artifacts["lr_model"]
rf_model = artifacts["rf_model"]
rf_features = artifacts["rf_features"]  # The exact columns the RF model expects

# 2. Define the Input Format (Pydantic)
class StudentData(BaseModel):
    Sleep_Hours_Per_Day: float
    Physical_Activity_Hours_Per_Day: float
    Social_Hours_Per_Day: float
    Study_Hours_Per_Day: float
    CGPA: float             # Required for the X dataframe structure
    CGPA_Category: str      # e.g., "High", "Medium", "Low"

# 3. Endpoint for CGPA Prediction (Linear Regression)
@app.post("/predict_cgpa")
def predict_cgpa(data: StudentData):
    # Prepare input for Linear Regression (only numeric features)
    features = [[
        data.Sleep_Hours_Per_Day,
        data.Physical_Activity_Hours_Per_Day,
        data.Social_Hours_Per_Day,
        data.Study_Hours_Per_Day
    ]]
    prediction = lr_model.predict(features)
    return {"predicted_cgpa": float(prediction[0])}

# 4. Endpoint for Stress Prediction (Random Forest)
@app.post("/predict_stress")
def predict_stress(data: StudentData):
    # A. Convert input to DataFrame
    input_data = pd.DataFrame([data.dict()])
    
    # B. Drop columns not needed for X (like 'Stress_Level' if it was there, but here input is clean)
    # Note: Your RF training used everything in X_train. 
    # If 'CGPA' was in X_train, we keep it. If not, we drop it.
    # Based on your script, X included 'CGPA', so we keep it.

    # C. Handle One-Hot Encoding exactly like training
    # This turns "CGPA_Category" into numeric columns
    input_encoded = pd.get_dummies(input_data, columns=["CGPA_Category"], drop_first=True)

    # D. Align with Training Columns (CRITICAL STEP)
    # This ensures the API doesn't crash if a category (like "Low") is missing in the single input
    # It fills missing columns with 0 and sorts them to match training order.
    input_encoded = input_encoded.reindex(columns=rf_features, fill_value=0)

    # E. Predict
    prediction = rf_model.predict(input_encoded)
    return {"predicted_stress_level": str(prediction[0])}