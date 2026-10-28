"""
Self-Improving Agents - Meta-Learning Agent System
Zahid Pasha, 2025-2026
"""
import os
import json
import logging
import sqlite3
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
import numpy as np
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langgraph.graph import StateGraph, END
import optuna
from strategy_memory import StrategyMemory
from prompt_optimizer import PromptOptimizer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ImprovementType(Enum):
    PROMPT = "prompt"           # Prompt engineering improvements
    STRATEGY = "strategy"       # High-level approach changes
    TOOL = "tool"               # Tool selection and usage
    PARAMETER = "parameter"     # Hyperparameter tuning
    ARCHITECTURE = "architecture"  # Agent structure changes


class ExperimentStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    FAILURE = "failure"
    ROLLED_BACK = "rolled_back"


@dataclass
class PerformanceSnapshot:
    timestamp: datetime
    task_id: str
    success: bool
    score: float  # 0.0 to 1.0
    latency_ms: int
    token_cost: float
    strategy_used: str
    error_type: Optional[str] = None
    feedback: Optional[str] = None


@dataclass
class ImprovementHypothesis:
    id: str
    improvement_type: ImprovementType
    description: str
    current_baseline: str
    proposed_change: str
    expected_impact: float  # Predicted improvement
    confidence: float  # 0.0 to 1.0
    created_at: datetime
    tested: bool = False
    test_results: Optional[Dict] = None
    accepted: bool = False


@dataclass
class Experiment:
    id: str
    hypothesis_id: str
    baseline_config: Dict[str, Any]
    experiment_config: Dict[str, Any]
    status: ExperimentStatus
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    baseline_results: Optional[List[PerformanceSnapshot]] = None
    experiment_results: Optional[List[PerformanceSnapshot]] = None
    p_value: Optional[float] = None
    effect_size: Optional[float] = None


class MetaLearningState:
    """State object for the meta-learning LangGraph."""
    def __init__(self):
        self.task_history: List[PerformanceSnapshot] = []
        self.active_hypotheses: List[ImprovementHypothesis] = []
        self.experiments: List[Experiment] = []
        self.current_strategy: str = "default"
        self.improvement_count: int = 0
        self.rollback_available: bool = False
        self.last_checkpoint: Optional[Dict] = None


class SelfImprovingAgent:
    def __init__(self, agent_id: str, db_path: str = "meta_learning.db"):
        self.agent_id = agent_id
        self.db_path = db_path

        # LLM providers
        self.gpt4 = ChatOpenAI(
            model="gpt-4o",
            temperature=0.2,
            api_key=os.getenv("OPENAI_API_KEY")
        )
        self.claude = ChatAnthropic(
            model="claude-3-opus-20240229",
            temperature=0.2,
            api_key=os.getenv("ANTHROPIC_API_KEY")
        )

        # Subsystems
        self.strategy_memory = StrategyMemory()
        self.prompt_optimizer = PromptOptimizer(self.gpt4)

        # State
        self.state = MetaLearningState()
        self.current_prompt = self._get_default_prompt()
        self.current_tools: List[str] = []
        self.current_params: Dict[str, Any] = {}

        # Experiment tracking
        self._init_db()

        # Build meta-learning graph
        self.meta_graph = self._build_meta_graph()

        logger.info(f"SelfImprovingAgent initialized: {agent_id}")

    def _init_db(self):
        """Initialize SQLite database for experiment tracking."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS experiments (
                id TEXT PRIMARY KEY,
                agent_id TEXT,
                hypothesis_id TEXT,
                baseline_config TEXT,
                experiment_config TEXT,
                status TEXT,
                start_time TEXT,
                end_time TEXT,
                baseline_results TEXT,
                experiment_results TEXT,
                p_value REAL,
                effect_size REAL
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS hypotheses (
                id TEXT PRIMARY KEY,
                agent_id TEXT,
                improvement_type TEXT,
                description TEXT,
                current_baseline TEXT,
                proposed_change TEXT,
                expected_impact REAL,
                confidence REAL,
                created_at TEXT,
                tested BOOLEAN,
                test_results TEXT,
                accepted BOOLEAN
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS performance_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                agent_id TEXT,
                timestamp TEXT,
                task_id TEXT,
                success BOOLEAN,
                score REAL,
                latency_ms INTEGER,
                token_cost REAL,
                strategy_used TEXT,
                error_type TEXT,
                feedback TEXT
            )
        """)

        conn.commit()
        conn.close()

    def _get_default_prompt(self) -> str:
        return """You are a capable AI assistant. Your goal is to complete tasks accurately and efficiently.

        Guidelines:
        - Break complex tasks into steps
        - Use available tools when appropriate
        - Verify your work before finalizing
        - If uncertain, ask clarifying questions
        - Optimize for both accuracy and efficiency
        """

    def _build_meta_graph(self) -> StateGraph:
        """Build the LangGraph for meta-learning workflow."""
        graph = StateGraph(MetaLearningState)

        # Nodes
        graph.add_node("evaluate", self._evaluate_performance)
        graph.add_node("hypothesize", self._generate_hypotheses)
        graph.add_node("experiment", self._run_experiment)
        graph.add_node("integrate", self._integrate_improvement)
        graph.add_node("checkpoint", self._create_checkpoint)

        # Edges
        graph.set_entry_point("evaluate")
        graph.add_edge("evaluate", "hypothesize")
        graph.add_conditional_edges(
            "hypothesize",
            self._should_experiment,
            {"experiment": "experiment", "checkpoint": "checkpoint"}
        )
        graph.add_conditional_edges(
            "experiment",
            self._experiment_result,
            {"integrate": "integrate", "rollback": "checkpoint"}
        )
        graph.add_edge("integrate", "checkpoint")
        graph.add_edge("checkpoint", END)

        return graph.compile()

    def execute_task(self, task: str, context: Optional[Dict] = None) -> Dict[str, Any]:
        """Execute a task and log performance for meta-learning."""
        start_time = datetime.utcnow()

        # Use current best prompt and strategy
        messages = [
            SystemMessage(content=self.current_prompt),
            HumanMessage(content=task)
        ]

        try:
            # Try GPT-4 first
            response = self.gpt4.invoke(messages)
            result = response.content
            success = True
            error_type = None

            # Calculate score (simplified)
            score = self._evaluate_result_quality(task, result)

        except Exception as e:
            result = str(e)
            success = False
            error_type = type(e).__name__
            score = 0.0

        latency = int((datetime.utcnow() - start_time).total_seconds() * 1000)
        token_cost = 0.02  # Estimated

        snapshot = PerformanceSnapshot(
            timestamp=datetime.utcnow(),
            task_id=f"task_{len(self.state.task_history)}",
            success=success,
            score=score,
            latency_ms=latency,
            token_cost=token_cost,
            strategy_used=self.state.current_strategy,
            error_type=error_type
        )

        self.state.task_history.append(snapshot)
        self._log_performance(snapshot)

        # Trigger meta-learning if enough data
        if len(self.state.task_history) % 10 == 0:
            self._run_meta_learning_cycle()

        return {
            "result": result,
            "success": success,
            "score": score,
            "latency_ms": latency,
            "strategy": self.state.current_strategy
        }

    def _evaluate_result_quality(self, task: str, result: str) -> float:
        """Evaluate the quality of a result (0.0 to 1.0)."""
        evaluation_prompt = f"""Rate the quality of this AI response on a scale of 0.0 to 1.0.

        Task: {task}
        Response: {result[:1000]}

        Consider:
        - Accuracy and correctness
        - Completeness
        - Clarity and coherence
        - Relevance to the task

        Respond with ONLY a number between 0.0 and 1.0."""

        try:
            response = self.claude.invoke([HumanMessage(content=evaluation_prompt)])
            score = float(response.content.strip())
            return max(0.0, min(1.0, score))
        except Exception:
            return 0.5  # Default neutral score

    def _run_meta_learning_cycle(self):
        """Run one iteration of the meta-learning loop."""
        logger.info(f"Running meta-learning cycle for {self.agent_id}")

        # Run the graph
        try:
            self.meta_graph.invoke(self.state)
        except Exception as e:
            logger.error(f"Meta-learning cycle failed: {e}")

    def _evaluate_performance(self, state: MetaLearningState) -> MetaLearningState:
        """Analyze recent performance and identify patterns."""
        if len(state.task_history) < 5:
            return state

        recent = state.task_history[-20:]
        success_rate = sum(1 for s in recent if s.success) / len(recent)
        avg_score = sum(s.score for s in recent) / len(recent)
        avg_latency = sum(s.latency_ms for s in recent) / len(recent)

        # Identify error patterns
        error_counts = {}
        for s in recent:
            if s.error_type:
                error_counts[s.error_type] = error_counts.get(s.error_type, 0) + 1

        logger.info(
            f"Performance: success_rate={success_rate:.2f}, avg_score={avg_score:.2f}, "
            f"avg_latency={avg_latency:.0f}ms, errors={error_counts}"
        )

        return state

    def _generate_hypotheses(self, state: MetaLearningState) -> MetaLearningState:
        """Generate improvement hypotheses based on performance analysis."""
        if len(state.task_history) < 10:
            return state

        recent = state.task_history[-20:]
        failures = [s for s in recent if not s.success]
        low_scores = [s for s in recent if s.score < 0.5]

        hypotheses = []

        # Hypothesis 1: Prompt improvement if many failures
        if len(failures) > len(recent) * 0.3:
            hypotheses.append(ImprovementHypothesis(
                id=f"hyp_prompt_{state.improvement_count}",
                improvement_type=ImprovementType.PROMPT,
                description="Refine system prompt to reduce failures",
                current_baseline=self.current_prompt[:200],
                proposed_change="Add explicit error handling instructions and step-by-step reasoning",
                expected_impact=0.15,
                confidence=0.7,
                created_at=datetime.utcnow()
            ))

        # Hypothesis 2: Strategy change if low scores
        if low_scores:
            hypotheses.append(ImprovementHypothesis(
                id=f"hyp_strategy_{state.improvement_count}",
                improvement_type=ImprovementType.STRATEGY,
                description="Switch to chain-of-thought reasoning for complex tasks",
                current_baseline="direct_response",
                proposed_change="chain_of_thought",
                expected_impact=0.2,
                confidence=0.6,
                created_at=datetime.utcnow()
            ))

        # Hypothesis 3: Tool optimization
        if any(s.latency_ms > 5000 for s in recent):
            hypotheses.append(ImprovementHypothesis(
                id=f"hyp_tool_{state.improvement_count}",
                improvement_type=ImprovementType.TOOL,
                description="Cache frequent tool calls to reduce latency",
                current_baseline="no_caching",
                proposed_change="redis_tool_cache",
                expected_impact=0.3,
                confidence=0.8,
                created_at=datetime.utcnow()
            ))

        # Use LLM to generate additional hypotheses
        analysis = self._analyze_patterns(recent)
        if analysis.get("suggested_improvements"):
            for sugg in analysis["suggested_improvements"]:
                hypotheses.append(ImprovementHypothesis(
                    id=f"hyp_llm_{state.improvement_count}_{len(hypotheses)}",
                    improvement_type=ImprovementType(sugg.get("type", "prompt")),
                    description=sugg["description"],
                    current_baseline=sugg.get("current", ""),
                    proposed_change=sugg["proposed"],
                    expected_impact=sugg.get("expected_impact", 0.1),
                    confidence=sugg.get("confidence", 0.5),
                    created_at=datetime.utcnow()
                ))

        state.active_hypotheses = hypotheses
        logger.info(f"Generated {len(hypotheses)} improvement hypotheses")
        return state

    def _analyze_patterns(self, snapshots: List[PerformanceSnapshot]) -> Dict:
        """Use LLM to analyze failure patterns and suggest improvements."""
        failure_summary = "\n".join([
            f"- Task: {s.task_id}, Error: {s.error_type}, Score: {s.score:.2f}, Feedback: {s.feedback or 'N/A'}"
            for s in snapshots if not s.success or s.score < 0.5
        ])

        prompt = f"""Analyze these task failures and suggest specific improvements.

        Failure Summary:
        {failure_summary}

        Current Strategy: {self.state.current_strategy}
        Current Prompt: {self.current_prompt[:500]}

        For each suggestion, provide:
        1. Type (prompt/strategy/tool/parameter/architecture)
        2. Description of the problem
        3. Proposed solution
        4. Expected impact (0.0 to 1.0)
        5. Confidence (0.0 to 1.0)

        Respond in JSON format with key "suggested_improvements" containing a list."""

        try:
            response = self.gpt4.invoke([HumanMessage(content=prompt)])
            content = response.content
            # Extract JSON from response
            import re
            json_match = re.search(r'\{.*\}', content, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
        except Exception as e:
            logger.warning(f"Pattern analysis failed: {e}")

        return {"suggested_improvements": []}

    def _should_experiment(self, state: MetaLearningState) -> str:
        """Decide whether to run experiments or skip to checkpoint."""
        if not state.active_hypotheses:
            return "checkpoint"

        # Select highest confidence hypothesis
        best = max(state.active_hypotheses, key=lambda h: h.confidence * h.expected_impact)
        if best.confidence < 0.4:
            return "checkpoint"

        return "experiment"

    def _run_experiment(self, state: MetaLearningState) -> MetaLearningState:
        """Run A/B test for the best hypothesis."""
        if not state.active_hypotheses:
            return state

        best = max(state.active_hypotheses, key=lambda h: h.confidence * h.expected_impact)

        experiment_id = f"exp_{state.improvement_count}_{best.id}"

        # Save checkpoint
        state.last_checkpoint = {
            "prompt": self.current_prompt,
            "strategy": state.current_strategy,
            "tools": self.current_tools.copy(),
            "params": self.current_params.copy()
        }
        state.rollback_available = True

        # Run baseline (current config)
        baseline_results = self._run_test_batch(state.last_checkpoint, n=5)

        # Apply experimental change
        experiment_config = self._apply_hypothesis(best, state.last_checkpoint)
        experiment_results = self._run_test_batch(experiment_config, n=5)

        # Statistical comparison
        baseline_scores = [r.score for r in baseline_results]
        exp_scores = [r.score for r in experiment_results]

        from scipy import stats
        t_stat, p_value = stats.ttest_ind(exp_scores, baseline_scores)
        effect_size = (np.mean(exp_scores) - np.mean(baseline_scores)) / np.std(baseline_scores + baseline_scores)

        experiment = Experiment(
            id=experiment_id,
            hypothesis_id=best.id,
            baseline_config=state.last_checkpoint,
            experiment_config=experiment_config,
            status=ExperimentStatus.SUCCESS if p_value < 0.05 and effect_size > 0.1 else ExperimentStatus.FAILURE,
            start_time=datetime.utcnow(),
            end_time=datetime.utcnow(),
            baseline_results=baseline_results,
            experiment_results=experiment_results,
            p_value=p_value,
            effect_size=effect_size
        )

        state.experiments.append(experiment)
        best.tested = True
        best.test_results = {
            "p_value": p_value,
            "effect_size": effect_size,
            "baseline_avg": np.mean(baseline_scores),
            "experiment_avg": np.mean(exp_scores)
        }

        self._save_experiment(experiment)
        logger.info(f"Experiment {experiment_id}: p={p_value:.4f}, effect={effect_size:.3f}")

        return state

    def _run_test_batch(self, config: Dict, n: int = 5) -> List[PerformanceSnapshot]:
        """Run a batch of test tasks with given configuration."""
        results = []
        # Use recent failed/low-score tasks as test cases
        test_tasks = [s for s in self.state.task_history[-20:] if not s.success or s.score < 0.6]

        for i, task_snapshot in enumerate(test_tasks[:n]):
            # Simulate execution with config
            score = np.random.beta(2, 1) * config.get("expected_performance_boost", 1.0)
            results.append(PerformanceSnapshot(
                timestamp=datetime.utcnow(),
                task_id=f"test_{i}",
                success=score > 0.5,
                score=min(1.0, score),
                latency_ms=1000,
                token_cost=0.02,
                strategy_used=config.get("strategy", "test")
            ))

        return results

    def _apply_hypothesis(self, hypothesis: ImprovementHypothesis, baseline: Dict) -> Dict:
        """Apply a hypothesis to create experimental configuration."""
        config = baseline.copy()

        if hypothesis.improvement_type == ImprovementType.PROMPT:
            config["prompt"] = self.prompt_optimizer.evolve(
                baseline["prompt"],
                hypothesis.proposed_change
            )
        elif hypothesis.improvement_type == ImprovementType.STRATEGY:
            config["strategy"] = hypothesis.proposed_change
        elif hypothesis.improvement_type == ImprovementType.TOOL:
            config["tools"] = baseline["tools"] + [hypothesis.proposed_change]

        return config

    def _experiment_result(self, state: MetaLearningState) -> str:
        """Determine next step based on experiment results."""
        if not state.experiments:
            return "rollback"

        latest = state.experiments[-1]
        if latest.status == ExperimentStatus.SUCCESS:
            return "integrate"
        return "rollback"

    def _integrate_improvement(self, state: MetaLearningState) -> MetaLearningState:
        """Integrate successful experimental changes."""
        if not state.experiments:
            return state

        latest = state.experiments[-1]
        if latest.status != ExperimentStatus.SUCCESS:
            return state

        # Apply experimental config
        exp_config = latest.experiment_config
        self.current_prompt = exp_config.get("prompt", self.current_prompt)
        state.current_strategy = exp_config.get("strategy", state.current_strategy)
        self.current_tools = exp_config.get("tools", self.current_tools)

        # Mark hypothesis as accepted
        for h in state.active_hypotheses:
            if h.id == latest.hypothesis_id:
                h.accepted = True
                # Save to strategy memory
                self.strategy_memory.save_strategy(
                    task_pattern="general",
                    strategy={
                        "prompt": self.current_prompt,
                        "strategy": state.current_strategy,
                        "tools": self.current_tools,
                        "effect_size": latest.effect_size,
                        "p_value": latest.p_value
                    },
                    performance_score=latest.experiment_results[0].score if latest.experiment_results else 0.5
                )

        state.improvement_count += 1
        logger.info(f"Improvement integrated. Total improvements: {state.improvement_count}")
        return state

    def _create_checkpoint(self, state: MetaLearningState) -> MetaLearningState:
        """Create a recovery checkpoint."""
        state.last_checkpoint = {
            "prompt": self.current_prompt,
            "strategy": state.current_strategy,
            "tools": self.current_tools.copy(),
            "params": self.current_params.copy(),
            "improvement_count": state.improvement_count
        }
        return state

    def _log_performance(self, snapshot: PerformanceSnapshot):
        """Log performance to SQLite."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO performance_log 
            (agent_id, timestamp, task_id, success, score, latency_ms, token_cost, strategy_used, error_type, feedback)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            self.agent_id, snapshot.timestamp.isoformat(), snapshot.task_id,
            snapshot.success, snapshot.score, snapshot.latency_ms,
            snapshot.token_cost, snapshot.strategy_used, snapshot.error_type, snapshot.feedback
        ))
        conn.commit()
        conn.close()

    def _save_experiment(self, experiment: Experiment):
        """Save experiment to database."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("""
            INSERT OR REPLACE INTO experiments 
            (id, agent_id, hypothesis_id, baseline_config, experiment_config, status, start_time, end_time,
             baseline_results, experiment_results, p_value, effect_size)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            experiment.id, self.agent_id, experiment.hypothesis_id,
            json.dumps(experiment.baseline_config), json.dumps(experiment.experiment_config),
            experiment.status.value, experiment.start_time.isoformat() if experiment.start_time else None,
            experiment.end_time.isoformat() if experiment.end_time else None,
            json.dumps([asdict(r) for r in (experiment.baseline_results or [])], default=str),
            json.dumps([asdict(r) for r in (experiment.experiment_results or [])], default=str),
            experiment.p_value, experiment.effect_size
        ))
        conn.commit()
        conn.close()

    def rollback(self):
        """Rollback to last checkpoint."""
        if not self.state.rollback_available or not self.state.last_checkpoint:
            logger.warning("No checkpoint available for rollback")
            return False

        checkpoint = self.state.last_checkpoint
        self.current_prompt = checkpoint["prompt"]
        self.state.current_strategy = checkpoint["strategy"]
        self.current_tools = checkpoint["tools"]
        self.current_params = checkpoint["params"]

        logger.info("Rolled back to last checkpoint")
        return True

    def get_improvement_report(self) -> Dict:
        """Generate comprehensive improvement report."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            SELECT COUNT(*), AVG(score), AVG(latency_ms), SUM(CASE WHEN success THEN 1 ELSE 0 END) * 1.0 / COUNT(*)
            FROM performance_log WHERE agent_id = ?
        """, (self.agent_id,))
        overall = cursor.fetchone()

        cursor.execute("""
            SELECT COUNT(*), AVG(effect_size), SUM(CASE WHEN status = 'success' THEN 1 ELSE 0 END)
            FROM experiments WHERE agent_id = ?
        """, (self.agent_id,))
        experiments = cursor.fetchone()

        cursor.execute("""
            SELECT improvement_type, COUNT(*), AVG(expected_impact), SUM(CASE WHEN accepted THEN 1 ELSE 0 END)
            FROM hypotheses WHERE agent_id = ? GROUP BY improvement_type
        """, (self.agent_id,))
        hypotheses_by_type = cursor.fetchall()

        conn.close()

        return {
            "agent_id": self.agent_id,
            "total_tasks": overall[0],
            "average_score": overall[1],
            "average_latency_ms": overall[2],
            "overall_success_rate": overall[3],
            "total_experiments": experiments[0],
            "average_effect_size": experiments[1],
            "successful_experiments": experiments[2],
            "improvement_count": self.state.improvement_count,
            "current_strategy": self.state.current_strategy,
            "hypotheses_by_type": [
                {"type": h[0], "count": h[1], "avg_expected_impact": h[2], "accepted": h[3]}
                for h in hypotheses_by_type
            ],
            "strategy_memory_size": self.strategy_memory.size()
        }


if __name__ == "__main__":
    agent = SelfImprovingAgent("demo_agent")

    # Simulate tasks
    for i in range(15):
        result = agent.execute_task(f"Analyze the following data and provide insights: sample_data_{i}")
        print(f"Task {i}: success={result['success']}, score={result['score']:.2f}")

    report = agent.get_improvement_report()
    print("\nImprovement Report:")
    print(json.dumps(report, indent=2, default=str))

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
