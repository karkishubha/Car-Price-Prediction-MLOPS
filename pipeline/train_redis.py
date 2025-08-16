import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
import joblib
import os
import tempfile
import great_expectations as ge
import redis
import json
from io import BytesIO

def train_model(
    redis_host="localhost",
    redis_port=6379,
    redis_db=0,
    redis_data_key="processed_car_data",
    redis_feature_key="processed_car_features",
    redis_model_key="car_price_model_pkl",   # Redis key for model bytes
    model_path="models/xgb_car_price_model_redis.pkl",
):
    """
    Trains an XGBoost Regressor model on preprocessed car data loaded from Redis.
    Logs the model to MLflow and saves a local .pkl file.
    Also stores the serialized model in Redis.
    """
    try:
        # Connect to Redis
        r = redis.Redis(host=redis_host, port=redis_port, db=redis_db)

        # Retrieve processed data from Redis and load into DataFrame
        csv_data = r.get(redis_data_key)
        if csv_data is None:
            raise ValueError(f"No data found in Redis for key: {redis_data_key}")
        json_data = json.loads(csv_data.decode("utf-8"))
        df = pd.DataFrame(json_data)

        # Retrieve feature columns from Redis and parse
        feature_cols_json = r.get(redis_feature_key)
        if feature_cols_json is None:
            raise ValueError(f"No feature columns found in Redis for key: {redis_feature_key}")
        expected_columns = json.loads(feature_cols_json)

        # Validate 'Price' column exists and is not null
        ge_df = ge.from_pandas(df)
        ge_df.expect_column_to_exist("Price")
        ge_df.expect_column_values_to_not_be_null("Price")
        validation_result = ge_df.validate()
        if not validation_result["success"]:
            raise ValueError(f"Data validation failed for 'Price': {validation_result}")

        # Select feature columns, fill missing columns with 0
        df_features = df.reindex(columns=expected_columns, fill_value=0)

        # Prepare X and y
        X = df_features
        y = df["Price"]

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # Initialize and train model
        model = XGBRegressor(learning_rate=0.3, max_depth=3, n_estimators=500)
        model.fit(X_train, y_train)
        score = model.score(X_test, y_test)

        # MLflow setup
        mlflow.set_tracking_uri("http://localhost:5000")
        mlflow.set_experiment("CarPricePrediction")

        with mlflow.start_run():
            mlflow.log_param("model_type", "XGBRegressor")
            mlflow.log_param("learning_rate", 0.3)
            mlflow.log_param("max_depth", 3)
            mlflow.log_param("n_estimators", 500)
            mlflow.log_metric("r2_score", score)
            mlflow.sklearn.log_model(model, artifact_path="model")

        # Save model locally as pickle
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        joblib.dump(model, model_path)

        # Save Booster to temporary file, read bytes, store in Redis
        booster = model.get_booster()
        with tempfile.NamedTemporaryFile(delete=False) as tmpfile:
            tmp_filename = tmpfile.name
            booster.save_model(tmp_filename)

        with open(tmp_filename, "rb") as f:
            model_bytes = f.read()

        os.unlink(tmp_filename)  # remove temp file

        # Store model bytes in Redis
        r.set(redis_model_key, model_bytes)

        print(f"✅ XGBoost model trained with R² = {score:.3f}, saved to {model_path}, and stored in Redis key '{redis_model_key}'")

    except Exception as e:
        print("❌ Model training failed:", str(e))


if __name__ == "__main__":
    train_model()

