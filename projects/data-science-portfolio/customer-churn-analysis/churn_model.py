"""
Customer Churn Analysis - Classification & Survival Models
Zahid Pasha, 2021
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import roc_auc_score, confusion_matrix, classification_report
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import xgboost as xgb
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test
import shap
import joblib
import logging
import matplotlib.pyplot as plt

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ChurnAnalyzer:
    def __init__(self):
        self.classifier = None
        self.survival_model = None
        self.preprocessor = None
        self.label_encoders = {}
        self.feature_names = None

    def _preprocess(self, df, fit=True):
        df = df.copy()
        # Encode categoricals
        cat_cols = df.select_dtypes(include=["object"]).columns
        for col in cat_cols:
            if fit:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
            else:
                le = self.label_encoders[col]
                df[col] = df[col].astype(str).apply(
                    lambda x: le.transform([x])[0] if x in le.classes_ else -1
                )
        return df

    def fit_classifier(self, X, y):
        logger.info("Training churn classifier...")
        X_processed = self._preprocess(X, fit=True)
        self.feature_names = X_processed.columns.tolist()

        X_train, X_test, y_train, y_test = train_test_split(
            X_processed, y, test_size=0.2, stratify=y, random_state=42
        )

        self.classifier = xgb.XGBClassifier(
            n_estimators=500, learning_rate=0.05, max_depth=4,
            subsample=0.8, colsample_bytree=0.8, scale_pos_weight=3,
            eval_metric="logloss", random_state=42, n_jobs=-1
        )
        self.classifier.fit(X_train, y_train)

        preds = self.classifier.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, preds)
        logger.info(f"Test AUC-ROC: {auc:.4f}")

        # SHAP explainability
        explainer = shap.TreeExplainer(self.classifier)
        shap_values = explainer.shap_values(X_test)
        plt.figure(figsize=(10, 6))
        shap.summary_plot(shap_values, X_test, feature_names=self.feature_names, show=False)
        plt.tight_layout()
        plt.savefig("shap_summary.png")
        logger.info("SHAP summary saved to shap_summary.png")
        return self

    def fit_survival(self, df, duration_col="tenure", event_col="churn"):
        logger.info("Fitting Cox Proportional Hazards model...")
        df = self._preprocess(df, fit=True)
        cph = CoxPHFitter(penalizer=0.1)
        cph.fit(df, duration_col=duration_col, event_col=event_col)
        self.survival_model = cph
        cph.print_summary()
        cph.plot_partial_effects_on_outcome("MonthlyCharges", values=[20, 50, 80], plot_baseline=False)
        plt.savefig("survival_partial_effects.png")
        logger.info("Survival partial effects plot saved.")
        return self

    def predict_churn_risk(self, X):
        X_processed = self._preprocess(X, fit=False)
        return self.classifier.predict_proba(X_processed)[:, 1]

    def predict_survival_function(self, X):
        X_processed = self._preprocess(X, fit=False)
        return self.survival_model.predict_survival_function(X_processed)

    def save(self, path):
        joblib.dump({
            "classifier": self.classifier,
            "survival_model": self.survival_model,
            "label_encoders": self.label_encoders,
            "feature_names": self.feature_names
        }, path)
        logger.info(f"Models saved to {path}")

    @classmethod
    def load(cls, path):
        instance = cls()
        data = joblib.load(path)
        instance.classifier = data["classifier"]
        instance.survival_model = data["survival_model"]
        instance.label_encoders = data["label_encoders"]
        instance.feature_names = data["feature_names"]
        return instance


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--output", default="churn_model.pkl")
    args = parser.parse_args()

    df = pd.read_csv(args.train)
    y = df["Churn"].map({"Yes": 1, "No": 0})
    X = df.drop(["Churn", "customerID"], axis=1, errors="ignore")

    analyzer = ChurnAnalyzer()
    analyzer.fit_classifier(X, y)
    if "tenure" in df.columns:
        analyzer.fit_survival(df)
    analyzer.save(args.output)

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
