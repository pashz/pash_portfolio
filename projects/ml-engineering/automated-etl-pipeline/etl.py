"""
Automated ETL Pipeline - Data Quality & Orchestration
Zahid Pasha, 2023
"""
import os
import json
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict
import pandas as pd
import numpy as np
import great_expectations as gx
from great_expectations.core.expectation_suite import ExpectationSuite
from great_expectations.expectations import (
    ExpectColumnValuesToNotBeNull,
    ExpectColumnValuesToBeBetween,
    ExpectColumnValuesToMatchRegex,
    ExpectTableRowCountToBeBetween,
    ExpectColumnValuesToBeUnique
)
import boto3
import psycopg2
from psycopg2.extras import execute_values
import requests
from tenacity import retry, stop_after_attempt, wait_exponential

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class DataSource:
    name: str
    source_type: str  # s3, api, postgres
    connection_string: str
    schema: Dict[str, str]
    schedule: str  # cron expression
    priority: int = 1


@dataclass
class QualityReport:
    source: str
    timestamp: str
    passed: bool
    checks_total: int
    checks_passed: int
    failures: List[Dict]
    row_count: int
    duration_seconds: float


class ETLPipeline:
    def __init__(self, redshift_conn: str, slack_webhook: Optional[str] = None):
        self.redshift_conn = redshift_conn
        self.slack_webhook = slack_webhook
        self.s3_client = boto3.client("s3")
        self.quality_context = gx.get_context()
        self._registered_sources: Dict[str, DataSource] = {}

    def register_source(self, source: DataSource):
        """Register a data source for scheduled ingestion."""
        self._registered_sources[source.name] = source
        logger.info(f"Registered source: {source.name} ({source.source_type})")

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
    def extract_from_s3(self, bucket: str, key: str, source_name: str) -> pd.DataFrame:
        """Extract data from S3 with retry logic."""
        logger.info(f"Extracting from s3://{bucket}/{key}")
        obj = self.s3_client.get_object(Bucket=bucket, Key=key)
        df = pd.read_csv(obj["Body"])
        logger.info(f"Extracted {len(df)} rows from {source_name}")
        return df

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
    def extract_from_api(self, endpoint: str, headers: Dict, params: Dict) -> pd.DataFrame:
        """Extract data from REST API with pagination."""
        logger.info(f"Extracting from API: {endpoint}")
        all_data = []
        page = 1
        while True:
            response = requests.get(
                endpoint, headers=headers, params={**params, "page": page}, timeout=30
            )
            response.raise_for_status()
            data = response.json()
            if not data.get("results"):
                break
            all_data.extend(data["results"])
            if not data.get("has_next"):
                break
            page += 1

        df = pd.DataFrame(all_data)
        logger.info(f"Extracted {len(df)} rows from API (page={page})")
        return df

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
    def extract_from_postgres(self, query: str, conn_string: str) -> pd.DataFrame:
        """Extract data from PostgreSQL."""
        logger.info("Extracting from PostgreSQL...")
        conn = psycopg2.connect(conn_string)
        df = pd.read_sql(query, conn)
        conn.close()
        logger.info(f"Extracted {len(df)} rows from PostgreSQL")
        return df

    def transform(self, df: pd.DataFrame, source: DataSource) -> pd.DataFrame:
        """Apply transformations and type casting."""
        df = df.copy()

        # Apply schema types
        for col, dtype in source.schema.items():
            if col not in df.columns:
                logger.warning(f"Column {col} missing in source {source.name}")
                continue
            if dtype == "int":
                df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
            elif dtype == "float":
                df[col] = pd.to_numeric(df[col], errors="coerce")
            elif dtype == "datetime":
                df[col] = pd.to_datetime(df[col], errors="coerce")
            elif dtype == "bool":
                df[col] = df[col].map({"true": True, "false": False, "1": True, "0": False})
            elif dtype == "string":
                df[col] = df[col].astype(str).replace("nan", None)

        # Add audit columns
        df["_etl_timestamp"] = datetime.utcnow()
        df["_source_name"] = source.name
        df["_etl_version"] = "2.1.0"

        # Remove duplicates
        initial_count = len(df)
        df = df.drop_duplicates()
        if len(df) < initial_count:
            logger.info(f"Removed {initial_count - len(df)} duplicates")

        return df

    def validate_quality(self, df: pd.DataFrame, source: DataSource) -> QualityReport:
        """Run Great Expectations quality checks."""
        start = datetime.utcnow()
        suite_name = f"{source.name}_suite"

        try:
            suite = self.quality_context.suites.add(ExpectationSuite(name=suite_name))
        except Exception:
            suite = self.quality_context.suites.get(name=suite_name)

        # Add expectations based on schema
        for col, dtype in source.schema.items():
            if col not in df.columns:
                continue
            suite.add_expectation(ExpectColumnValuesToNotBeNull(column=col, mostly=0.95))
            if dtype in ["int", "float"]:
                suite.add_expectation(ExpectColumnValuesToBeBetween(
                    column=col, min_value=-1e9, max_value=1e9
                ))
            if dtype == "string" and "email" in col.lower():
                suite.add_expectation(ExpectColumnValuesToMatchRegex(
                    column=col, regex=r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$"
                ))

        suite.add_expectation(ExpectTableRowCountToBeBetween(min_value=1, max_value=1e9))

        # Validate
        batch = gx.dataframe(df)
        validator = self.quality_context.get_validator(
            batch_request=batch.batch_request,
            expectation_suite=suite
        )
        results = validator.validate()

        duration = (datetime.utcnow() - start).total_seconds()
        checks_total = len(results.results)
        checks_passed = sum(1 for r in results.results if r.success)
        failures = [
            {"expectation": r.expectation_config.expectation_type, "column": r.expectation_config.kwargs.get("column")}
            for r in results.results if not r.success
        ]

        report = QualityReport(
            source=source.name,
            timestamp=datetime.utcnow().isoformat(),
            passed=results.success,
            checks_total=checks_total,
            checks_passed=checks_passed,
            failures=failures,
            row_count=len(df),
            duration_seconds=duration
        )

        logger.info(f"Quality check: {checks_passed}/{checks_total} passed in {duration:.2f}s")
        return report

    def load_to_redshift(self, df: pd.DataFrame, table_name: str, mode: str = "append"):
        """Load data to Redshift using COPY or INSERT."""
        logger.info(f"Loading {len(df)} rows to Redshift table: {table_name}")
        conn = psycopg2.connect(self.redshift_conn)
        cursor = conn.cursor()

        if mode == "replace":
            cursor.execute(f"DROP TABLE IF EXISTS {table_name}")
            # Create table from schema inference
            cols = ", ".join([f"{c} VARCHAR(256)" for c in df.columns])
            cursor.execute(f"CREATE TABLE {table_name} ({cols})")

        # Use execute_values for batch insert
        columns = ", ".join(df.columns)
        values = [tuple(row) for row in df.values]
        query = f"INSERT INTO {table_name} ({columns}) VALUES %s"
        execute_values(cursor, query, values, page_size=1000)

        conn.commit()
        cursor.close()
        conn.close()
        logger.info(f"Successfully loaded to {table_name}")

    def send_notification(self, report: QualityReport):
        """Send Slack notification for quality failures."""
        if not self.slack_webhook or report.passed:
            return

        message = {
            "text": f"Data Quality Alert: {report.source}",
            "attachments": [{
                "color": "danger",
                "fields": [
                    {"title": "Checks Passed", "value": f"{report.checks_passed}/{report.checks_total}", "short": True},
                    {"title": "Row Count", "value": str(report.row_count), "short": True},
                    {"title": "Failures", "value": json.dumps(report.failures[:5]), "short": False}
                ]
            }]
        }

        try:
            requests.post(self.slack_webhook, json=message, timeout=10)
        except Exception as e:
            logger.error(f"Failed to send Slack notification: {e}")

    def run_pipeline(self, source_name: str, **extract_kwargs):
        """Execute full ETL pipeline for a registered source."""
        source = self._registered_sources.get(source_name)
        if not source:
            raise ValueError(f"Source {source_name} not registered")

        logger.info(f"=== Starting ETL for {source_name} ===")

        # Extract
        if source.source_type == "s3":
            df = self.extract_from_s3(**extract_kwargs, source_name=source_name)
        elif source.source_type == "api":
            df = self.extract_from_api(**extract_kwargs)
        elif source.source_type == "postgres":
            df = self.extract_from_postgres(**extract_kwargs)
        else:
            raise ValueError(f"Unsupported source type: {source.source_type}")

        # Transform
        df = self.transform(df, source)

        # Validate
        quality_report = self.validate_quality(df, source)

        if not quality_report.passed and quality_report.checks_passed / quality_report.checks_total < 0.8:
            logger.error("Quality checks failed below threshold. Aborting load.")
            self.send_notification(quality_report)
            raise ValueError("Data quality validation failed")

        # Load
        table_name = f"staging.{source_name}"
        self.load_to_redshift(df, table_name, mode="append")

        logger.info(f"=== ETL Complete for {source_name} ===")
        return quality_report


if __name__ == "__main__":
    # Example usage
    pipeline = ETLPipeline(
        redshift_conn="postgresql://user:pass@redshift-cluster:5439/dev",
        slack_webhook=os.getenv("SLACK_WEBHOOK")
    )

    source = DataSource(
        name="user_events",
        source_type="s3",
        connection_string="s3://data-lake/raw/user_events/",
        schema={
            "user_id": "int",
            "event_type": "string",
            "timestamp": "datetime",
            "value": "float"
        },
        schedule="0 */4 * * *"
    )

    pipeline.register_source(source)
    report = pipeline.run_pipeline("user_events", bucket="data-lake", key="raw/user_events/2023-08-01.csv")
    print(json.dumps(asdict(report), indent=2))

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
