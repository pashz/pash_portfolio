"""
Kafka Streaming Consumer - Real-Time Feature Computation
Zahid Pasha, 2022-2023
"""
import asyncio
import json
import logging
from datetime import datetime
from aiokafka import AIOKafkaConsumer, AIOKafkaProducer
import aiohttp

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

KAFKA_BROKER = "kafka:9092"
TOPIC_TICKS = "stock.ticks.raw"
TOPIC_PREDICTIONS = "stock.predictions"
PREDICTOR_URL = "http://predictor:8000/predict"


async def consume_and_predict():
    consumer = AIOKafkaConsumer(
        TOPIC_TICKS,
        bootstrap_servers=KAFKA_BROKER,
        value_deserializer=lambda m: json.loads(m.decode("utf-8")),
        group_id="predictor-group",
        auto_offset_reset="latest"
    )
    producer = AIOKafkaProducer(
        bootstrap_servers=KAFKA_BROKER,
        value_serializer=lambda m: json.dumps(m).encode("utf-8")
    )

    await consumer.start()
    await producer.start()

    try:
        async for msg in consumer:
            tick = msg.value
            logger.debug(f"Received tick: {tick['ticker']} @ {tick['price']}")

            # Call predictor service
            async with aiohttp.ClientSession() as session:
                try:
                    async with session.post(PREDICTOR_URL, json=tick, timeout=2) as resp:
                        if resp.status == 200:
                            prediction = await resp.json()
                            # Enrich with metadata
                            prediction["kafka_offset"] = msg.offset
                            prediction["processed_at"] = datetime.utcnow().isoformat()

                            await producer.send(TOPIC_PREDICTIONS, prediction)
                            logger.info(
                                f"Prediction: {prediction['ticker']} -> "
                                f"{prediction['prediction']} ({prediction['confidence']:.2f}) "
                                f"[{prediction['latency_ms']:.1f}ms]"
                            )
                        else:
                            logger.warning(f"Predictor returned {resp.status}")
                except asyncio.TimeoutError:
                    logger.error("Prediction request timed out")
    finally:
        await consumer.stop()
        await producer.stop()


async def main():
    logger.info("Starting Kafka streaming consumer...")
    await consume_and_predict()


if __name__ == "__main__":
    asyncio.run(main())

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
