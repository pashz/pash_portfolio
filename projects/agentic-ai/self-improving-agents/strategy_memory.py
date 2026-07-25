"""
Self-Improving Agents - Strategy Vector Store
Zahid Pasha, 2025-2026
"""
import json
import logging
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict
from datetime import datetime
import numpy as np
from sentence_transformers import SentenceTransformer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class StrategyRecord:
    id: str
    task_pattern: str
    strategy: Dict[str, Any]
    performance_score: float
    usage_count: int = 0
    created_at: datetime = None
    last_used: datetime = None
    success_rate: float = 0.0

    def __post_init__(self):
        if self.created_at is None:
            self.created_at = datetime.utcnow()
        if self.last_used is None:
            self.last_used = datetime.utcnow()


class StrategyMemory:
    """Vector-based memory for storing and retrieving successful strategies."""

    def __init__(self, embedding_model: str = "all-MiniLM-L6-v2"):
        self.encoder = SentenceTransformer(embedding_model)
        self.strategies: Dict[str, StrategyRecord] = {}
        self.embeddings: Dict[str, np.ndarray] = {}
        self.task_pattern_index: Dict[str, List[str]] = {}  # pattern -> strategy_ids
        logger.info(f"StrategyMemory initialized with model: {embedding_model}")

    def save_strategy(self, task_pattern: str, strategy: Dict[str, Any],
                     performance_score: float, strategy_id: Optional[str] = None) -> str:
        """Save a strategy to memory."""
        sid = strategy_id or f"strat_{len(self.strategies)}_{datetime.utcnow().timestamp()}"

        record = StrategyRecord(
            id=sid,
            task_pattern=task_pattern,
            strategy=strategy,
            performance_score=performance_score
        )

        # Compute embedding
        strategy_text = self._strategy_to_text(strategy)
        embedding = self.encoder.encode(strategy_text)

        self.strategies[sid] = record
        self.embeddings[sid] = embedding

        # Index by task pattern
        if task_pattern not in self.task_pattern_index:
            self.task_pattern_index[task_pattern] = []
        self.task_pattern_index[task_pattern].append(sid)

        logger.info(f"Strategy saved: {sid} (score={performance_score:.3f})")
        return sid

    def retrieve_similar(self, task_description: str, top_k: int = 5,
                         min_score: float = 0.5) -> List[StrategyRecord]:
        """Retrieve strategies similar to the given task description."""
        if not self.strategies:
            return []

        query_embedding = self.encoder.encode(task_description)

        # Compute similarities
        similarities = []
        for sid, embedding in self.embeddings.items():
            sim = np.dot(query_embedding, embedding) / (
                np.linalg.norm(query_embedding) * np.linalg.norm(embedding)
            )
            if sim >= min_score:
                similarities.append((sid, sim))

        # Sort by similarity
        similarities.sort(key=lambda x: x[1], reverse=True)

        # Return top-k
        results = []
        for sid, sim in similarities[:top_k]:
            record = self.strategies[sid]
            record.last_used = datetime.utcnow()
            record.usage_count += 1
            results.append(record)

        logger.info(f"Retrieved {len(results)} similar strategies for task")
        return results

    def retrieve_by_pattern(self, task_pattern: str, min_performance: float = 0.6) -> List[StrategyRecord]:
        """Retrieve strategies by exact task pattern match."""
        sids = self.task_pattern_index.get(task_pattern, [])
        results = [
            self.strategies[sid] for sid in sids
            if self.strategies[sid].performance_score >= min_performance
        ]
        results.sort(key=lambda x: x.performance_score, reverse=True)
        return results

    def update_performance(self, strategy_id: str, new_score: float, success: bool):
        """Update a strategy's performance metrics."""
        if strategy_id not in self.strategies:
            return

        record = self.strategies[strategy_id]
        record.performance_score = (
            record.performance_score * record.usage_count + new_score
        ) / (record.usage_count + 1)

        # Update success rate
        total = record.usage_count + 1
        successes = record.success_rate * record.usage_count + (1.0 if success else 0.0)
        record.success_rate = successes / total
        record.usage_count = total

        logger.info(f"Updated strategy {strategy_id}: score={record.performance_score:.3f}, "
                   f"success_rate={record.success_rate:.3f}")

    def prune_low_performers(self, threshold: float = 0.3, min_usage: int = 5):
        """Remove strategies that consistently underperform."""
        to_remove = []
        for sid, record in self.strategies.items():
            if record.usage_count >= min_usage and record.performance_score < threshold:
                to_remove.append(sid)

        for sid in to_remove:
            del self.strategies[sid]
            del self.embeddings[sid]
            for pattern, sids in self.task_pattern_index.items():
                if sid in sids:
                    sids.remove(sid)

        logger.info(f"Pruned {len(to_remove)} low-performing strategies")
        return len(to_remove)

    def get_best_strategy(self, task_pattern: str) -> Optional[StrategyRecord]:
        """Get the highest-performing strategy for a task pattern."""
        candidates = self.retrieve_by_pattern(task_pattern, min_performance=0.0)
        if not candidates:
            return None
        return max(candidates, key=lambda x: x.performance_score * x.success_rate)

    def size(self) -> int:
        """Return number of stored strategies."""
        return len(self.strategies)

    def _strategy_to_text(self, strategy: Dict[str, Any]) -> str:
        """Convert strategy dict to searchable text."""
        parts = []
        for key, value in strategy.items():
            if isinstance(value, dict):
                parts.append(f"{key}: {json.dumps(value)}")
            elif isinstance(value, list):
                parts.append(f"{key}: {', '.join(map(str, value))}")
            else:
                parts.append(f"{key}: {value}")
        return " ".join(parts)

    def export(self, path: str):
        """Export all strategies to JSON."""
        data = {
            sid: asdict(record) for sid, record in self.strategies.items()
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2, default=str)
        logger.info(f"Exported {len(self.strategies)} strategies to {path}")

    def import_strategies(self, path: str):
        """Import strategies from JSON."""
        with open(path) as f:
            data = json.load(f)

        for sid, record_data in data.items():
            record = StrategyRecord(**record_data)
            self.strategies[sid] = record
            strategy_text = self._strategy_to_text(record.strategy)
            self.embeddings[sid] = self.encoder.encode(strategy_text)

        logger.info(f"Imported {len(data)} strategies from {path}")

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
