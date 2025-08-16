import pandas as pd
from sqlalchemy import create_engine
import redis
import json

def export_car_data_to_redis(redis_key="car_data"):
    """
    Extracts car data from the MariaDB database 'Cars_ml' from table 'Cars',
    and stores it in Redis under the given redis_key.
    """
    try:
        # Connect to Redis
        r = redis.Redis(host='localhost', port=6379, db=0)

        # Create the database connection engine
        engine = create_engine("mysql+pymysql://student:Utkarsh%40123@172.17.0.2:3306/Cars_ml")

        print("Reading data from MariaDB...")
        df = pd.read_sql("SELECT * FROM Cars", con=engine)

        print(f"Extracted {len(df)} rows. Storing in Redis...")

        # Convert DataFrame to JSON string
        data_json = df.to_json(orient="records")  # list of dicts as JSON

        # Store the JSON data in Redis
        r.set(redis_key, data_json)

        # Optionally also export as CSV (optional)
        output_path = "data/extracted_data_redis.csv"
        import os
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df.to_csv(output_path, index=False)

        engine.dispose()
        print("Extraction complete! Data saved to Redis and CSV.")
    except Exception as e:
        print("Extraction failed:", str(e))


if __name__ == "__main__":
    export_car_data_to_redis()

