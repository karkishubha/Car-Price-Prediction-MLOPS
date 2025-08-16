from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Dict
import pandas as pd
import redis
from io import StringIO, BytesIO
import json
import xgboost as xgb
import tempfile

app = FastAPI(title="Car Price Prediction API")

# Redis config
REDIS_HOST = "localhost"
REDIS_PORT = 6379
REDIS_DB = 0

# Redis keys
MODEL_KEY = "car_price_model_pkl"
PROCESSED_DATA_KEY = "processed_car_data"
ORIGINAL_DATA_KEY = "car_data"
FEATURE_COLS_KEY = "processed_car_features"

# Connect to Redis
r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, db=REDIS_DB)

# Load feature columns from Redis
feature_columns_json = r.get(FEATURE_COLS_KEY)
if feature_columns_json is None:
    raise RuntimeError(f"Feature columns not found in Redis under key '{FEATURE_COLS_KEY}'")
feature_columns = json.loads(feature_columns_json)

# Load model Booster bytes from Redis and load into Booster object
model_bytes = r.get(MODEL_KEY)
if model_bytes is None:
    raise RuntimeError(f"Model not found in Redis under key '{MODEL_KEY}'")

with tempfile.NamedTemporaryFile(delete=True) as tmp_file:
    tmp_file.write(model_bytes)
    tmp_file.flush()
    model = xgb.Booster()
    model.load_model(tmp_file.name)

# Optionally load scaling info (if you saved it somewhere)
# For now, assume model predicts price directly

# Input schema for prediction
class CarFeatures(BaseModel):
    features: Dict[str, float] = Field(
        ...,
        example={
            "Mileage": 0,
            "Horsepower": 50,
            "Avg_MPG": 10,
            "Transmission_Manual": 0,
            "Engine_Size": 0
        }
    )

@app.post("/predict")
def predict(car: CarFeatures):
    try:
        # Prepare feature vector aligned with expected columns, fill missing with 0
        data = {col: car.features.get(col, 0) for col in feature_columns}
        df = pd.DataFrame([data], columns=feature_columns)

        # Convert to DMatrix for Booster prediction
        dmatrix = xgb.DMatrix(df)

        # Predict price
        pred_price = model.predict(dmatrix)[0]

        # Return prediction
        return {"predicted_price": float(pred_price)}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

