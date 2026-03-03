"""
Airflow DAG Definitions for Automated ETL
Zahid Pasha, 2023
"""
from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.providers.amazon.aws.operators.s3 import S3ListOperator
from airflow.providers.postgres.operators.postgres import PostgresOperator
from airflow.utils.task_group import TaskGroup
from airflow.models import Variable
import etl

# Default args
default_args = {
    "owner": "zahid.pasha",
    "depends_on_past": False,
    "email": ["zahid.pasha@example.com"],
    "email_on_failure": True,
    "email_on_retry": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
    "execution_timeout": timedelta(hours=2),
}

# Pipeline instance
pipeline = etl.ETLPipeline(
    redshift_conn=Variable.get("redshift_conn_string"),
    slack_webhook=Variable.get("slack_webhook", default_var=None)
)

# Register sources
pipeline.register_source(etl.DataSource(
    name="user_events",
    source_type="s3",
    connection_string="s3://data-lake/raw/user_events/",
    schema={"user_id": "int", "event_type": "string", "timestamp": "datetime", "value": "float"},
    schedule="0 */4 * * *"
))

pipeline.register_source(etl.DataSource(
    name="transactions",
    source_type="postgres",
    connection_string=Variable.get("postgres_conn"),
    schema={"txn_id": "int", "amount": "float", "currency": "string", "created_at": "datetime"},
    schedule="0 2 * * *"
))

pipeline.register_source(etl.DataSource(
    name="marketing_api",
    source_type="api",
    connection_string="https://api.marketing.com/v1/campaigns",
    schema={"campaign_id": "string", "impressions": "int", "clicks": "int", "cost": "float"},
    schedule="0 6 * * *"
))


def extract_user_events(**context):
    ds = context["ds"]
    report = pipeline.run_pipeline(
        "user_events",
        bucket="data-lake",
        key=f"raw/user_events/{ds}.csv"
    )
    context["ti"].xcom_push(key="quality_report", value=report.__dict__)


def extract_transactions(**context):
    report = pipeline.run_pipeline(
        "transactions",
        query="SELECT * FROM transactions WHERE created_at >= CURRENT_DATE - INTERVAL '1 day'"
    )
    context["ti"].xcom_push(key="quality_report", value=report.__dict__)


def extract_marketing_data(**context):
    report = pipeline.run_pipeline(
        "marketing_api",
        endpoint="https://api.marketing.com/v1/campaigns",
        headers={"Authorization": f"Bearer {Variable.get('marketing_api_key')}"},
        params={"date": context["ds"]}
    )
    context["ti"].xcom_push(key="quality_report", value=report.__dict__)


def dbt_transform(**context):
    """Run dbt transformations."""
    import subprocess
    result = subprocess.run(
        ["dbt", "run", "--profiles-dir", "/opt/airflow/dbt", "--select", "staging+"],
        capture_output=True, text=True, cwd="/opt/airflow/dbt"
    )
    if result.returncode != 0:
        raise RuntimeError(f"dbt failed: {result.stderr}")
    context["ti"].xcom_push(key="dbt_output", value=result.stdout)


def quality_gate_check(**context):
    """Check all quality reports before downstream tasks."""
    ti = context["ti"]
    reports = []
    for task_id in ["extract_user_events", "extract_transactions", "extract_marketing_data"]:
        report = ti.xcom_pull(task_ids=task_id, key="quality_report")
        if report and not report.get("passed"):
            raise ValueError(f"Quality check failed for {task_id}")
        reports.append(report)

    # Log summary
    total_rows = sum(r.get("row_count", 0) for r in reports if r)
    print(f"Quality gate passed. Total rows processed: {total_rows}")


# Main DAG
with DAG(
    "automated_etl_pipeline",
    default_args=default_args,
    description="Orchestrated ETL with quality gates and dbt transformations",
    schedule_interval="0 4 * * *",  # Daily at 4 AM
    start_date=datetime(2023, 8, 1),
    catchup=False,
    tags=["etl", "production", "zahid"],
    max_active_runs=1,
) as dag:

    with TaskGroup("extract", tooltip="Data Extraction") as extract_group:
        extract_user = PythonOperator(
            task_id="extract_user_events",
            python_callable=extract_user_events,
            provide_context=True
        )
        extract_txn = PythonOperator(
            task_id="extract_transactions",
            python_callable=extract_transactions,
            provide_context=True
        )
        extract_mkt = PythonOperator(
            task_id="extract_marketing_data",
            python_callable=extract_marketing_data,
            provide_context=True
        )

    quality_gate = PythonOperator(
        task_id="quality_gate",
        python_callable=quality_gate_check,
        provide_context=True
    )

    dbt_run = PythonOperator(
        task_id="dbt_transformations",
        python_callable=dbt_transform,
        provide_context=True
    )

    # Data mart updates
    update_marts = PostgresOperator(
        task_id="update_data_marts",
        postgres_conn_id="redshift_default",
        sql="""
            REFRESH MATERIALIZED VIEW marts.daily_user_metrics;
            REFRESH MATERIALIZED VIEW marts.campaign_performance;
            ANALYZE marts.daily_user_metrics;
            ANALYZE marts.campaign_performance;
        """
    )

    extract_group >> quality_gate >> dbt_run >> update_marts

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10
