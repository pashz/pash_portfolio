"""
Real-Time Stock Predictor - Online Learning Engine
Zahid Pasha, 2022-2023
"""
import asyncio
import json
import logging
from typing import Dict, List, Optional
from datetime import datetime
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import redis.asyncio as redis
from river import linear_model, preprocessing, metrics, compose
import uvicorn

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Real-Time Stock Predictor")
redis_client = redis.Redis(host="redis", port=6379, decode_responses=True)

# Global model registry: ticker -> (pipeline, metric)
MODEL_REGISTRY: Dict[str, tuple] = {}


class TickData(BaseModel):
    ticker: str
    price: float
    volume: int
    timestamp: int  # Unix ms


class PredictionResponse(BaseModel):
    ticker: str
    prediction: str  # "up", "down", "neutral"
    confidence: float
    latency_ms: float
    model_version: str


def create_online_pipeline():
    """Create an online learning pipeline with River."""
    scaler = preprocessing.StandardScaler()
    model = linear_model.LogisticRegression(
        optimizer=linear_model.optimizers.SGD(lr=0.01),
        loss=linear_model.losses.Log(),
        l2=0.001
    )
    pipeline = compose.Pipeline(("scale", scaler), ("model", model))
    metric = metrics.ROCAUC()
    return pipeline, metric


async def get_cached_features(ticker: str) -> Optional[Dict]:
    """Retrieve recent feature window from Redis."""
    data = await redis_client.get(f"features:{ticker}")
    if data:
        return json.loads(data)
    return None


async def update_feature_window(ticker: str, tick: TickData):
    """Maintain a rolling window of recent ticks and compute technical indicators."""
    key = f"ticks:{ticker}"
    await redis_client.lpush(key, json.dumps(tick.dict()))
    await redis_client.ltrim(key, 0, 99)  # Keep last 100 ticks

    ticks_raw = await redis_client.lrange(key, 0, -1)
    if len(ticks_raw) < 20:
        return None

    prices = [json.loads(t)["price"] for t in ticks_raw]
    volumes = [json.loads(t)["volume"] for t in ticks_raw]

    # Compute features
    window = np.array(prices)
    sma_20 = np.mean(window[:20])
    sma_50 = np.mean(window[:50]) if len(window) >= 50 else sma_20
    ema_12 = _ema(window, 12)
    ema_26 = _ema(window, 26)
    macd = ema_12 - ema_26
    rsi = _rsi(window, 14)
    volatility = np.std(window[:20])
    volume_sma = np.mean(volumes[:20])

    features = {
        "price": tick.price,
        "sma_20": sma_20,
        "sma_50": sma_50,
        "macd": macd,
        "rsi": rsi,
        "volatility": volatility,
        "volume_ratio": tick.volume / (volume_sma + 1e-9),
        "price_change_1m": (prices[0] - prices[min(19, len(prices)-1)]) / prices[min(19, len(prices)-1)],
        "hour": datetime.utcfromtimestamp(tick.timestamp / 1000).hour
    }

    await redis_client.setex(f"features:{ticker}", 300, json.dumps(features))
    return features


def _ema(prices, span):
    """Compute exponential moving average."""
    alpha = 2 / (span + 1)
    ema = prices[0]
    for p in prices[1:span]:
        ema = alpha * p + (1 - alpha) * ema
    return ema


def _rsi(prices, window):
    """Compute Relative Strength Index."""
    deltas = np.diff(prices[:window])
    gains = np.where(deltas > 0, deltas, 0)
    losses = np.where(deltas < 0, -deltas, 0)
    avg_gain = np.mean(gains) if len(gains) > 0 else 1e-9
    avg_loss = np.mean(losses) if len(losses) > 0 else 1e-9
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


@app.on_event("startup")
async def startup():
    logger.info("Predictor service starting...")
    # Initialize models for major tickers
    for ticker in ["AAPL", "GOOGL", "MSFT", "TSLA", "AMZN"]:
        pipeline, metric = create_online_pipeline()
        MODEL_REGISTRY[ticker] = (pipeline, metric, "v1.0")
    logger.info(f"Initialized {len(MODEL_REGISTRY)} models.")


@app.post("/predict", response_model=PredictionResponse)
async def predict(tick: TickData):
    start_time = datetime.utcnow().timestamp() * 1000

    if tick.ticker not in MODEL_REGISTRY:
        raise HTTPException(status_code=404, detail=f"Model not found for {tick.ticker}")

    # Update features
    features = await update_feature_window(tick.ticker, tick)
    if features is None:
        raise HTTPException(status_code=503, detail="Insufficient data for prediction")

    pipeline, metric, version = MODEL_REGISTRY[tick.ticker]

    # Predict
    try:
        proba = pipeline.predict_proba_one(features)
        pred_class = max(proba, key=proba.get)
        confidence = proba[pred_class]
    except Exception:
        # Cold start: return neutral
        pred_class = "neutral"
        confidence = 0.5

    latency = datetime.utcnow().timestamp() * 1000 - start_time

    return PredictionResponse(
        ticker=tick.ticker,
        prediction=pred_class,
        confidence=confidence,
        latency_ms=latency,
        model_version=version
    )


@app.post("/feedback")
async def feedback(tick: TickData, actual_direction: str):
    """Online learning feedback loop."""
    if tick.ticker not in MODEL_REGISTRY:
        return {"status": "error", "message": "Ticker not found"}

    features = await get_cached_features(tick.ticker)
    if not features:
        return {"status": "error", "message": "Features expired"}

    pipeline, metric, version = MODEL_REGISTRY[tick.ticker]

    # Update model
    y = 1 if actual_direction == "up" else 0 if actual_direction == "down" else 2
    pipeline.learn_one(features, y)

    # Update metric
    pred = pipeline.predict_one(features)
    metric.update(y, pred)

    logger.info(f"Model updated for {tick.ticker}. Current ROC-AUC: {metric.get():.4f}")
    return {"status": "ok", "metric": metric.get()}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)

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

# 2026-06-10
