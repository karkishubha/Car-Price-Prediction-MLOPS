import sys
sys.path.insert(0, '/home/shubha/cars_ml')

from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime, timedelta

from pipeline.extract import export_car_data
from pipeline.preprocess import preprocess_data
from pipeline.validate import validate_data
from pipeline.train import train_model


default_args = {
    "owner": "Shubha",
    "depends_on_past": False,
    "email": ["studentemail@mail.bcu.ac.uk"],
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}

with DAG(
    dag_id="car_price_pipeline",
    default_args=default_args,
    description="Car price ML pipeline using Airflow",
    schedule_interval="@daily",
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["ml", "car", "pipeline"],
) as dag:

    extract_task = PythonOperator(
        task_id="extract_data",
        python_callable=export_car_data,
    )

    preprocess_task = PythonOperator(
        task_id="preprocess_data",
        python_callable=preprocess_data,
    )

    validate_task = PythonOperator(
        task_id="validate_data",
        python_callable=validate_data,
    )

    train_task = PythonOperator(
        task_id="train_model",
        python_callable=train_model,
    )

    extract_task >> preprocess_task >> validate_task >> train_task

