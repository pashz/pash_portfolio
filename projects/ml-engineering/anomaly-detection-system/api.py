"""
Anomaly Detection API - FastAPI Serving Layer with Alerting
Zahid Pasha, 2023
"""
import os
import json
import logging
from typing import List, Dict, Optional
from datetime import datetime
from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel, Field
import numpy as np
import asyncpg
import aiohttp
from detector import AnomalyDetector, AnomalyResult

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Anomaly Detection API", version="2.0.0")

# Global detector instance
DETECTOR: Optional[AnomalyDetector] = None
DB_POOL = None

ALERT_WEBHOOKS = {
    "slack": os.getenv("SLACK_WEBHOOK_URL"),
    "pagerduty": os.getenv("PAGERDUTY_KEY")
}


class DetectionRequest(BaseModel):
    data: List[List[float]]
    metadata: Optional[Dict] = Field(default_factory=dict)
    source: str = "api"


class DetectionResponse(BaseModel):
    predictions: List[Dict]
    processed_at: str
    latency_ms: float


class AlertConfig(BaseModel):
    severity: str = "warning"  # warning, critical, info
    channels: List[str] = ["slack"]
    threshold_override: Optional[float] = None


async def init_db():
    global DB_POOL
    DB_POOL = await asyncpg.create_pool(
        dsn=os.getenv("DATABASE_URL", "postgresql://user:pass@localhost/anomalies")
    )
    async with DB_POOL.acquire() as conn:
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS anomaly_events (
                id SERIAL PRIMARY KEY,
                timestamp TIMESTAMPTZ DEFAULT NOW(),
                source TEXT,
                score FLOAT,
                is_anomaly BOOLEAN,
                confidence FLOAT,
                metadata JSONB,
                feature_importance JSONB,
                model_contributions JSONB
            )
        """)


async def send_alert(result: AnomalyResult, config: AlertConfig, metadata: Dict):
    """Send alerts to configured channels."""
    message = {
        "text": f"Anomaly Detected!",
        "blocks": [
            {
                "type": "header",
                "text": {"type": "plain_text", "text": f"🚨 Anomaly Alert - {config.severity.upper()}"}
            },
            {
                "type": "section",
                "fields": [
                    {"type": "mrkdwn", "text": f"*Score:* `{result.score:.4f}`"},
                    {"type": "mrkdwn", "text": f"*Confidence:* `{result.confidence:.2f}`"},
                    {"type": "mrkdwn", "text": f"*Source:* `{metadata.get('source', 'unknown')}`"},
                    {"type": "mrkdwn", "text": f"*Time:* `{datetime.utcnow().isoformat()}`"}
                ]
            },
            {
                "type": "section",
                "text": {"type": "mrkdwn", "text": f"Top features: {json.dumps(result.feature_importance, indent=2)[:500]}"}
            }
        ]
    }

    if "slack" in config.channels and ALERT_WEBHOOKS["slack"]:
        async with aiohttp.ClientSession() as session:
            async with session.post(ALERT_WEBHOOKS["slack"], json=message) as resp:
                if resp.status != 200:
                    logger.error(f"Slack alert failed: {resp.status}")

    if "pagerduty" in config.channels and ALERT_WEBHOOKS["pagerduty"]:
        pd_payload = {
            "routing_key": ALERT_WEBHOOKS["pagerduty"],
            "event_action": "trigger",
            "payload": {
                "summary": f"Anomaly detected: score {result.score:.4f}",
                "severity": config.severity,
                "source": metadata.get("source", "api"),
                "custom_details": {
                    "score": result.score,
                    "confidence": result.confidence,
                    "features": result.feature_importance
                }
            }
        }
        async with aiohttp.ClientSession() as session:
            async with session.post(
                "https://events.pagerduty.com/v2/enqueue",
                json=pd_payload
            ) as resp:
                if resp.status != 202:
                    logger.error(f"PagerDuty alert failed: {resp.status}")


async def persist_event(result: AnomalyResult, source: str, metadata: Dict):
    """Persist anomaly event to database."""
    if DB_POOL is None:
        return
    async with DB_POOL.acquire() as conn:
        await conn.execute("""
            INSERT INTO anomaly_events 
            (source, score, is_anomaly, confidence, metadata, feature_importance, model_contributions)
            VALUES ($1, $2, $3, $4, $5, $6, $7)
        """, source, result.score, result.is_anomaly, result.confidence,
            json.dumps(metadata), json.dumps(result.feature_importance),
            json.dumps(result.model_contributions))


@app.on_event("startup")
async def startup():
    global DETECTOR
    logger.info("Loading anomaly detector...")
    DETECTOR = AnomalyDetector(input_dim=10)
    DETECTOR.load("/app/models/anomaly_detector")
    await init_db()
    logger.info("API ready.")


@app.post("/detect", response_model=DetectionResponse)
async def detect(request: DetectionRequest, background_tasks: BackgroundTasks):
    start = datetime.utcnow().timestamp()

    if DETECTOR is None:
        raise HTTPException(status_code=503, detail="Detector not initialized")

    X = np.array(request.data)
    if X.ndim != 2 or X.shape[1] != DETECTOR.input_dim:
        raise HTTPException(
            status_code=400,
            detail=f"Expected shape (N, {DETECTOR.input_dim}), got {X.shape}"
        )

    results = DETECTOR.predict(X)

    predictions = []
    for i, result in enumerate(results):
        pred = {
            "score": result.score,
            "is_anomaly": result.is_anomaly,
            "confidence": result.confidence,
            "model_contributions": result.model_contributions,
            "top_features": dict(sorted(
                result.feature_importance.items(),
                key=lambda x: x[1], reverse=True
            )[:5])
        }
        predictions.append(pred)

        if result.is_anomaly:
            background_tasks.add_task(
                send_alert, result,
                AlertConfig(severity="critical", channels=["slack", "pagerduty"]),
                request.metadata
            )

        background_tasks.add_task(persist_event, result, request.source, request.metadata)

    latency = (datetime.utcnow().timestamp() - start) * 1000

    return DetectionResponse(
        predictions=predictions,
        processed_at=datetime.utcnow().isoformat(),
        latency_ms=latency
    )


@app.get("/health")
async def health():
    return {"status": "healthy", "detector_loaded": DETECTOR is not None}


if __name__ == "__main__":
    import uvicorn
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
