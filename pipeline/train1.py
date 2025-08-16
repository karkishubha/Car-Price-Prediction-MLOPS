import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
import joblib
import os
import great_expectations as ge

def train_model(data_path="data/processed_data.csv", model_path="models/xgb_car_price_model.pkl", feature_path="data/feature_columns.txt"):
    """
    Trains an XGBoost Regressor model on the processed car data.
    Logs the model to MLflow and saves a local .pkl file.
    """
    try:
        # Load dataset
        df = pd.read_csv(data_path)
        

        # Load expected columns from txt (features only, no 'Price' here)
        with open(feature_path, "r") as f:
            expected_columns = [line.strip() for line in f if line.strip()]
        

        # Validate 'Price' column exists in original dataframe before reindexing features
        ge_df = ge.from_pandas(df)
        
        ge_df.expect_column_to_exist("Price")
        ge_df.expect_column_values_to_not_be_null("Price")
        validation_result = ge_df.validate()
        if not validation_result["success"]:
            raise ValueError(f"Data validation failed for 'Price': {validation_result}")

        # Reindex dataframe to only expected feature columns (fill missing with 0)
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

        # Save model locally
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        joblib.dump(model, model_path)

        print(f"✅ XGBoost model trained with R² = {score:.3f} and saved to {model_path}")

    except Exception as e:
        print("❌ Model training failed:", str(e))


if __name__ == "__main__":
    train_model()
