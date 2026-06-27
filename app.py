from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np

# 1. Initialize FastAPI app
app = FastAPI(title="Credit Card Default Prediction API")

# 2. Load the saved model artifact when the API starts
try:
    artifact = joblib.load('credit_model.pkl')
    model = artifact['model']
    model_features = artifact['features']
    print("Model loaded successfully.")
except Exception as e:
    raise RuntimeError(f"Error loading model: {e}")

# 3. Define the data structure for incoming requests using Pydantic
# This dynamically matches all 23 expected features from the dataset
class ClientData(BaseModel):
    LIMIT_BAL: float
    SEX: int
    EDUCATION: int
    MARRIAGE: int
    AGE: int
    PAY_0: int
    PAY_2: int
    PAY_3: int
    PAY_4: int
    PAY_5: int
    PAY_6: int
    BILL_AMT1: float
    BILL_AMT2: float
    BILL_AMT3: float
    BILL_AMT4: float
    BILL_AMT5: float
    BILL_AMT6: float
    PAY_AMT1: float
    PAY_AMT2: float
    PAY_AMT3: float
    PAY_AMT4: float
    PAY_AMT5: float
    PAY_AMT6: float

# 4. Define the prediction endpoint
@app.post("/predict")
def predict_default(data: ClientData):
    try:
        # Convert incoming JSON data into a DataFrame format matching training
        input_dict = data.model_dump()
        input_df = pd.DataFrame([input_dict])
        
        # Ensure correct column ordering
        input_df = input_df[model_features]
        
        # Run prediction
        prediction = int(model.predict(input_df)[0])
        probability = float(model.predict_proba(input_df)[0][1])
        
        # Return response payload
        return {
            "default_prediction": prediction,
            "default_probability": round(probability, 4),
            "status": "High Risk of Default" if prediction == 1 else "Low Risk / Safe"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

# 5. Optional Health check endpoint
@app.get("/")
def home():
    return {"message": "Credit Default API is active and healthy."}