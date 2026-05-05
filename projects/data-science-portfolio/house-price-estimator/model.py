"""
House Price Estimator - Production Training & Inference Script
Zahid Pasha, 2020
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge
from sklearn.preprocessing import RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import xgboost as xgb
import lightgbm as lgb
import joblib
import argparse
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class HousePriceModel:
    def __init__(self):
        self.numeric_features = [
            "LotFrontage", "LotArea", "OverallQual", "OverallCond",
            "YearBuilt", "YearRemodAdd", "MasVnrArea", "BsmtFinSF1",
            "BsmtFinSF2", "BsmtUnfSF", "TotalBsmtSF", "1stFlrSF",
            "2ndFlrSF", "LowQualFinSF", "GrLivArea", "BsmtFullBath",
            "BsmtHalfBath", "FullBath", "HalfBath", "BedroomAbvGr",
            "KitchenAbvGr", "TotRmsAbvGrd", "Fireplaces", "GarageYrBlt",
            "GarageCars", "GarageArea", "WoodDeckSF", "OpenPorchSF",
            "EnclosedPorch", "3SsnPorch", "ScreenPorch", "PoolArea",
            "MiscVal", "MoSold", "YrSold"
        ]
        self.models = {}
        self.meta_model = None

    def _feature_engineering(self, df):
        df = df.copy()
        df["TotalSF"] = df["TotalBsmtSF"] + df["1stFlrSF"] + df["2ndFlrSF"]
        df["TotalBathrooms"] = (
            df["FullBath"] + 0.5 * df["HalfBath"] +
            df["BsmtFullBath"] + 0.5 * df["BsmtHalfBath"]
        )
        df["HasPool"] = (df["PoolArea"] > 0).astype(int)
        df["Has2ndFloor"] = (df["2ndFlrSF"] > 0).astype(int)
        df["HasGarage"] = (df["GarageArea"] > 0).astype(int)
        df["HasBasement"] = (df["TotalBsmtSF"] > 0).astype(int)
        df["HasFireplace"] = (df["Fireplaces"] > 0).astype(int)
        df["HouseAge"] = df["YrSold"] - df["YearBuilt"]
        df["RemodAge"] = df["YrSold"] - df["YearRemodAdd"]
        df["LotFrontage"] = df.groupby("Neighborhood")["LotFrontage"].transform(
            lambda x: x.fillna(x.median())
        )
        return df

    def fit(self, X, y, n_folds=5):
        logger.info("Starting feature engineering...")
        X = self._feature_engineering(X)
        y_log = np.log1p(y)

        logger.info("Training base models with K-Fold stacking...")
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
        oof_preds = np.zeros((X.shape[0], 2))

        for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
            X_train = X.iloc[train_idx].select_dtypes(include=[np.number]).fillna(0)
            X_val = X.iloc[val_idx].select_dtypes(include=[np.number]).fillna(0)
            y_train, y_val = y_log.iloc[train_idx], y_log.iloc[val_idx]

            xgb_model = xgb.XGBRegressor(
                n_estimators=3000, learning_rate=0.01, max_depth=3,
                subsample=0.7, colsample_bytree=0.7, random_state=42,
                n_jobs=-1, reg_alpha=0.0001
            )
            xgb_model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                early_stopping_rounds=100, verbose=False
            )
            oof_preds[val_idx, 0] = xgb_model.predict(X_val)

            lgb_model = lgb.LGBMRegressor(
                n_estimators=3000, learning_rate=0.01, max_depth=3,
                subsample=0.7, colsample_bytree=0.7, random_state=42,
                n_jobs=-1, reg_alpha=0.0001
            )
            lgb_model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                callbacks=[lgb.early_stopping(100), lgb.log_evaluation(0)]
            )
            oof_preds[val_idx, 1] = lgb_model.predict(X_val)

            if fold == 0:
                self.models["xgb"] = xgb_model
                self.models["lgb"] = lgb_model

        logger.info("Training meta-learner (Ridge)...")
        self.meta_model = Ridge(alpha=1.0)
        self.meta_model.fit(oof_preds, y_log)
        logger.info("Training complete.")
        return self

    def predict(self, X):
        X = self._feature_engineering(X)
        X_num = X.select_dtypes(include=[np.number]).fillna(0)
        xgb_pred = self.models["xgb"].predict(X_num)
        lgb_pred = self.models["lgb"].predict(X_num)
        meta_features = np.column_stack([xgb_pred, lgb_pred])
        pred_log = self.meta_model.predict(meta_features)
        return np.expm1(pred_log)

    def save(self, path):
        joblib.dump({"models": self.models, "meta": self.meta_model}, path)
        logger.info(f"Model saved to {path}")

    @classmethod
    def load(cls, path):
        instance = cls()
        data = joblib.load(path)
        instance.models = data["models"]
        instance.meta_model = data["meta"]
        return instance


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--output", default="predictions.csv")
    args = parser.parse_args()

    train_df = pd.read_csv(args.train)
    test_df = pd.read_csv(args.test)

    y = train_df["SalePrice"]
    X = train_df.drop("SalePrice", axis=1)

    model = HousePriceModel()
    model.fit(X, y)
    model.save("house_price_model.pkl")

    preds = model.predict(test_df)
    submission = pd.DataFrame({"Id": test_df["Id"], "SalePrice": preds})
    submission.to_csv(args.output, index=False)
    logger.info(f"Predictions saved to {args.output}")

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
