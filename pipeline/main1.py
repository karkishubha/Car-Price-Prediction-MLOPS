from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Dict
import pandas as pd
import joblib
from sklearn.preprocessing import MinMaxScaler

app = FastAPI(title="Car Price Prediction API")

# Load model and features
model = joblib.load("../models/xgb_car_price_model.pkl")
with open("../data/feature_columns.txt", "r") as f:
    feature_columns = [line.strip() for line in f]

# Load processed and original price data
processed_df = pd.read_csv("../data/processed_data.csv")  # Standardized & MinMax scaled
original_df = pd.read_csv("../data/extracted_data.csv")  # Original 'Price' values

# Compute standardization stats
price_mean = processed_df['Price'].mean()
price_std = processed_df['Price'].std()

# Fit MinMax scaler on original 'Price'
scaler = MinMaxScaler()
scaler.fit(original_df[['primaly_price']])
price_min = scaler.data_min_[0]
price_max = scaler.data_max_[0]

# Pydantic input model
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
    input_features = car.features
    data = {col: input_features.get(col, 0) for col in feature_columns}
    df = pd.DataFrame([data], columns=feature_columns)

    try:
        
        pred_scaled = model.predict(df)[0]

        
        pred_minmax = pred_scaled * price_std + price_mean

        
        pred_actual = pred_minmax * (price_max - price_min) + price_min

        
        return {"predicted_price": round(abs(pred_actual), 2)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


