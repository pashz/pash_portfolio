"""
MLOps Pipeline - Kubeflow & MLflow Integration
Zahid Pasha, 2022
"""
import kfp
from kfp import dsl
from kfp.components import create_component_from_func
import mlflow
from mlflow.tracking import MlflowClient
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
import json
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MLFLOW_TRACKING_URI = "http://mlflow-server:5000"
EXPERIMENT_NAME = "production_pipeline"


def data_ingestion_step(source_path: str, output_path: str):
    """Ingest raw data and perform basic validation."""
    import pandas as pd
    from pathlib import Path

    df = pd.read_csv(source_path)
    assert not df.empty, "Data ingestion failed: empty dataset"
    assert df.isnull().sum().sum() / df.size < 0.3, "Too many missing values"

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)
    logger.info(f"Data ingested: {df.shape} -> {output_path}")
    return output_path


def data_validation_step(input_path: str, schema_path: str, output_path: str):
    """Validate data against schema using TFX-like expectations."""
    import pandas as pd
    import json
    from pathlib import Path

    df = pd.read_parquet(input_path)
    with open(schema_path) as f:
        schema = json.load(f)

    # Check column presence
    missing = set(schema["required_columns"]) - set(df.columns)
    assert not missing, f"Missing columns: {missing}"

    # Check types
    for col, expected_type in schema["column_types"].items():
        if expected_type == "numeric":
            assert pd.api.types.is_numeric_dtype(df[col]), f"{col} not numeric"

    # Check range constraints
    for col, bounds in schema.get("range_constraints", {}).items():
        assert df[col].min() >= bounds["min"], f"{col} below minimum"
        assert df[col].max() <= bounds["max"], f"{col} above maximum"

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)
    logger.info("Data validation passed.")
    return output_path


def feature_engineering_step(input_path: str, output_path: str):
    """Transform raw features into model-ready features."""
    import pandas as pd
    import numpy as np
    from pathlib import Path
    from sklearn.preprocessing import StandardScaler, OneHotEncoder
    from sklearn.compose import ColumnTransformer
    import joblib

    df = pd.read_parquet(input_path)

    # Feature engineering
    df["feature_1"] = df["col_a"] * df["col_b"]
    df["feature_2"] = np.log1p(df["col_c"].clip(lower=0))

    numeric = ["feature_1", "feature_2", "col_a"]
    categorical = ["col_d"]

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(), categorical)
    ])

    X = preprocessor.fit_transform(df.drop("target", axis=1))
    y = df["target"].values

    # Save preprocessor
    joblib.dump(preprocessor, str(Path(output_path).parent / "preprocessor.pkl"))

    # Save as numpy arrays
    np.savez(output_path, X=X, y=y)
    logger.info(f"Features engineered: X shape {X.shape}")
    return output_path


def train_model_step(data_path: str, model_output: str, params: str):
    """Train model with MLflow tracking."""
    import numpy as np
    import mlflow
    import mlflow.sklearn
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import cross_val_score
    import json
    from pathlib import Path

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    params = json.loads(params)
    data = np.load(data_path)
    X, y = data["X"], data["y"]

    with mlflow.start_run():
        mlflow.log_params(params)

        model = RandomForestClassifier(**params, random_state=42, n_jobs=-1)
        scores = cross_val_score(model, X, y, cv=5, scoring="roc_auc")

        mlflow.log_metric("cv_auc_mean", scores.mean())
        mlflow.log_metric("cv_auc_std", scores.std())

        model.fit(X, y)
        mlflow.sklearn.log_model(model, "model", registered_model_name="churn_model")

        Path(model_output).parent.mkdir(parents=True, exist_ok=True)
        mlflow.sklearn.save_model(model, model_output)

        logger.info(f"Model trained. CV AUC: {scores.mean():.4f} (+/- {scores.std():.4f})")
    return model_output


def evaluate_and_promote_step(model_path: str, test_data_path: str, threshold: float):
    """Evaluate model and promote to staging if threshold met."""
    import numpy as np
    import mlflow
    from mlflow.tracking import MlflowClient
    from sklearn.metrics import roc_auc_score

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient()

    data = np.load(test_data_path)
    X_test, y_test = data["X"], data["y"]

    model = mlflow.sklearn.load_model(model_path)
    preds = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, preds)

    logger.info(f"Test AUC: {auc:.4f} (threshold: {threshold})")

    if auc >= threshold:
        # Promote latest version to Staging
        latest = client.get_latest_versions("churn_model", stages=["None"])[0]
        client.transition_model_version_stage(
            name="churn_model",
            version=latest.version,
            stage="Staging"
        )
        logger.info(f"Model version {latest.version} promoted to Staging.")
    else:
        logger.warning("Model did not meet threshold. No promotion.")

    return auc


@dsl.pipeline(
    name="Production ML Pipeline",
    description="End-to-end MLOps pipeline with validation and promotion"
)
def production_pipeline(
    source_path: str = "gs://bucket/data/raw.csv",
    schema_path: str = "gs://bucket/config/schema.json",
    test_data_path: str = "gs://bucket/data/test.npz",
    threshold: float = 0.85,
    model_params: str = '{"n_estimators": 200, "max_depth": 10}'
):
    ingest = create_component_from_func(data_ingestion_step)(
        source_path=source_path,
        output_path="/tmp/data/ingested.parquet"
    )

    validate = create_component_from_func(data_validation_step)(
        input_path=ingest.output,
        schema_path=schema_path,
        output_path="/tmp/data/validated.parquet"
    )

    transform = create_component_from_func(feature_engineering_step)(
        input_path=validate.output,
        output_path="/tmp/data/features.npz"
    )

    train = create_component_from_func(train_model_step)(
        data_path=transform.output,
        model_output="/tmp/model",
        params=model_params
    )

    evaluate = create_component_from_func(evaluate_and_promote_step)(
        model_path=train.output,
        test_data_path=test_data_path,
        threshold=threshold
    )


if __name__ == "__main__":
    kfp.compiler.Compiler().compile(
        pipeline_func=production_pipeline,
        package_path="mlops_pipeline.yaml"
    )
    logger.info("Pipeline compiled to mlops_pipeline.yaml")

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
