import sys
import os
import subprocess
from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# Import your existing pipeline functions
from pipeline.extract_redis import export_car_data_to_redis
from pipeline.preprocess_redis import preprocess_data
from pipeline.train_redis import train_model

# ---------------- Ingestion Function ---------------- #
import pandas as pd
from sqlalchemy import create_engine, inspect

def ingest_raw_data():
    import pandas as pd
    from sqlalchemy import create_engine
    df = pd.read_csv("./cars_data.csv")
    engine = create_engine("mysql+pymysql://student:Utkarsh%40123@172.17.0.2:3306/Cars_ml")
    df.to_sql("Cars", con=engine, if_exists="replace", index=False)
    print("Data loaded to MariaDB")

# ---------------- Service Startup Function ---------------- #
def start_services():
    """
    Starts MariaDB and Redis containers if they are not already running.
    """
    try:
        result = subprocess.run(
            [
                "bash", "-c",
                """
                # Start MariaDB container if not running
                if [ "$(docker ps -q -f name=mcs_container)" == "" ]; then
                    echo "Starting MariaDB container..."
                    docker start mcs_container
                else
                    echo "MariaDB container already running."
                fi

                # Start Redis container if not running
                if [ "$(docker ps -q -f name=redis_store)" == "" ]; then
                    echo "Starting Redis container..."
                    docker start redis_store
                else
                    echo "Redis container already running."
                fi
                """
            ],
            capture_output=True,
            text=True
        )
        print(result.stdout)
        if result.stderr:
            print("Error:", result.stderr)

    except Exception as e:
        print(f"Error starting services: {e}")
        raise

# ---------------- DAG Definition ---------------- #
default_args = {
    "owner": "airflow",
    "depends_on_past": False,
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=1),
    "start_date": datetime(2024, 1, 1),
}

dag = DAG(
    "new_car_price_prediction_pipeline",
    default_args=default_args,
    description="End-to-end car price prediction pipeline using Redis",
    schedule_interval="@daily",
    catchup=False,
)

# Define each task
start_services_task = PythonOperator(
    task_id="start_services",
    python_callable=start_services,
    dag=dag,
)

ingest_task = PythonOperator(
    task_id="ingest_data",
    python_callable=ingest_raw_data,
    dag=dag,
)

extract_task = PythonOperator(
    task_id="extract_data_to_redis",
    python_callable=export_car_data_to_redis,
    dag=dag,
)

preprocess_task = PythonOperator(
    task_id="preprocess_data_to_redis",
    python_callable=preprocess_data,
    dag=dag,
)

train_task = PythonOperator(
    task_id="train_model_from_redis",
    python_callable=train_model,
    dag=dag,
)

# ---------------- Task Dependencies ---------------- #
start_services_task >> ingest_task >> extract_task >> preprocess_task >> train_task


