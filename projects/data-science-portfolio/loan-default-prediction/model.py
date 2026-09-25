"""
Loan Default Prediction - Risk Classification Model
Zahid Pasha, 2020
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, precision_recall_curve, classification_report
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import TomekLinks
from imblearn.pipeline import Pipeline as ImbPipeline
import xgboost as xgb
import joblib
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LoanDefaultPredictor:
    def __init__(self):
        self.numeric_features = [
            "loan_amnt", "int_rate", "installment", "annual_inc",
            "dti", "delinq_2yrs", "earliest_cr_line", "open_acc",
            "pub_rec", "revol_bal", "revol_util", "total_acc",
            "application_type", "mort_acc", "pub_rec_bankruptcies"
        ]
        self.categorical_features = [
            "term", "grade", "sub_grade", "emp_title", "emp_length",
            "home_ownership", "verification_status", "purpose", "zip_code",
            "addr_state", "initial_list_status"
        ]
        self.model = None
        self.preprocessor = None

    def _build_preprocessor(self):
        numeric_transformer = Pipeline([
            ("scaler", StandardScaler()),
            ("imputer", SimpleImputer(strategy="median"))
        ])
        categorical_transformer = Pipeline([
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ("imputer", SimpleImputer(strategy="most_frequent"))
        ])
        self.preprocessor = ColumnTransformer([
            ("num", numeric_transformer, self.numeric_features),
            ("cat", categorical_transformer, self.categorical_features)
        ])

    def fit(self, X, y, n_folds=5):
        logger.info("Building preprocessing pipeline...")
        self._build_preprocessor()

        logger.info("Training with Stratified K-Fold and SMOTE...")
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

        oof_preds = np.zeros(len(X))
        best_threshold = 0.5

        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

            # Preprocess
            X_train_proc = self.preprocessor.fit_transform(X_train)
            X_val_proc = self.preprocessor.transform(X_val)

            # Resample
            smote = SMOTE(random_state=42)
            tomek = TomekLinks()
            X_res, y_res = smote.fit_resample(X_train_proc, y_train)
            X_res, y_res = tomek.fit_resample(X_res, y_res)

            # Model with scale_pos_weight for cost sensitivity
            ratio = float(np.sum(y_res == 0)) / np.sum(y_res == 1)
            model = xgb.XGBClassifier(
                n_estimators=1000,
                learning_rate=0.05,
                max_depth=4,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=ratio,
                eval_metric="auc",
                random_state=42,
                n_jobs=-1
            )
            model.fit(
                X_res, y_res,
                eval_set=[(X_val_proc, y_val)],
                early_stopping_rounds=50,
                verbose=False
            )
            oof_preds[val_idx] = model.predict_proba(X_val_proc)[:, 1]

            if fold == 0:
                self.model = model

        auc = roc_auc_score(y, oof_preds)
        logger.info(f"OOF AUC-ROC: {auc:.4f}")
        return self

    def predict(self, X):
        X_proc = self.preprocessor.transform(X)
        return self.model.predict_proba(X_proc)[:, 1]

    def save(self, path):
        joblib.dump({"model": self.model, "preprocessor": self.preprocessor}, path)
        logger.info(f"Saved to {path}")

    @classmethod
    def load(cls, path):
        instance = cls()
        data = joblib.load(path)
        instance.model = data["model"]
        instance.preprocessor = data["preprocessor"]
        return instance


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--output", default="model.pkl")
    args = parser.parse_args()

    df = pd.read_csv(args.train)
    y = df["loan_status"]
    X = df.drop("loan_status", axis=1)

    predictor = LoanDefaultPredictor()
    predictor.fit(X, y)
    predictor.save(args.output)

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
