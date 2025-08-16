import sys
import os
from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime, timedelta
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# Import functions from your pipeline files
from pipeline.extract_redis import export_car_data_to_redis
from pipeline.preprocess_redis import preprocess_data
from pipeline.train_redis import train_model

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
    "car_price_prediction_pipeline",
    default_args=default_args,
    description="End-to-end car price prediction pipeline using Redis",
    schedule_interval="@daily",  # or use None for manual trigger
    catchup=False,
)

# Define each step as a task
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

# Set task dependencies
extract_task >> preprocess_task >> train_task

