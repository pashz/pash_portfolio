"""
Multi-Agent Orchestration - Swarm Intelligence Engine
Zahid Pasha, 2025
"""
import os
import asyncio
import logging
from typing import Dict, List, Optional, Set, Tuple, Any, Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import numpy as np
from collections import defaultdict
import json
import uuid
import grpc
from grpc import aio as grpc_aio
import redis.asyncio as redis
import pika
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_openai import ChatOpenAI

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AgentRole(Enum):
    STRATEGIST = "strategist"      # Top-level: defines goals, evaluates outcomes
    COORDINATOR = "coordinator"    # Mid-level: decomposes, assigns, monitors
    EXECUTOR = "executor"         # Leaf-level: executes specific tasks
    OBSERVER = "observer"         # Monitors swarm health, detects anomalies


class AgentState(Enum):
    IDLE = "idle"
    ACTIVE = "active"
    OVERLOADED = "overloaded"
    FAILED = "failed"
    RECOVERING = "recovering"


@dataclass
class SwarmAgent:
    id: str
    role: AgentRole
    capabilities: List[str]
    current_load: float = 0.0  # 0.0 to 1.0
    state: AgentState = AgentState.IDLE
    performance_score: float = 1.0
    task_count: int = 0
    success_count: int = 0
    last_heartbeat: datetime = field(default_factory=datetime.utcnow)
    metadata: Dict[str, Any] = field(default_factory=dict)
    parent_id: Optional[str] = None
    children_ids: List[str] = field(default_factory=list)
    position: np.ndarray = field(default_factory=lambda: np.zeros(2))  # For PSO spatial mapping
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))
    personal_best: float = 0.0
    personal_best_position: np.ndarray = field(default_factory=lambda: np.zeros(2))


@dataclass
class TaskAllocation:
    task_id: str
    agent_id: str
    priority: float
    estimated_duration: float
    assigned_at: datetime
    deadline: datetime
    dependencies: List[str] = field(default_factory=list)


@dataclass
class ConsensusVote:
    agent_id: str
    proposal_id: str
    vote: bool
    confidence: float
    timestamp: datetime
    justification: str


class SwarmOrchestrator:
    def __init__(self, redis_host: str = "localhost", redis_port: int = 6379,
                 max_agents: int = 200, pso_inertia: float = 0.7,
                 pso_cognitive: float = 1.5, pso_social: float = 1.5):
        self.llm = ChatOpenAI(
            model="gpt-4o",
            temperature=0.1,
            api_key=os.getenv("OPENAI_API_KEY")
        )
        self.redis_client = redis.Redis(host=redis_host, port=redis_port, decode_responses=True)

        self.agents: Dict[str, SwarmAgent] = {}
        self.max_agents = max_agents
        self.task_queue: asyncio.PriorityQueue = asyncio.PriorityQueue()
        self.allocations: Dict[str, TaskAllocation] = {}

        # PSO parameters for dynamic task allocation
        self.pso_inertia = pso_inertia
        self.pso_cognitive = pso_cognitive
        self.pso_social = pso_social
        self.global_best_position: Optional[np.ndarray] = None
        self.global_best_value: float = -np.inf

        # Consensus tracking
        self.consensus_threshold: float = 0.67  # 2/3 majority for BFT
        self.votes: Dict[str, List[ConsensusVote]] = defaultdict(list)

        # Metrics
        self.metrics = {
            "tasks_allocated": 0,
            "tasks_completed": 0,
            "consensus_reached": 0,
            "agent_failures": 0,
            "reassignments": 0
        }

        logger.info(f"SwarmOrchestrator initialized (max_agents={max_agents})")

    async def register_agent(self, role: AgentRole, capabilities: List[str],
                           parent_id: Optional[str] = None) -> SwarmAgent:
        """Register a new agent into the swarm with hierarchical positioning."""
        if len(self.agents) >= self.max_agents:
            raise ValueError(f"Swarm at capacity ({self.max_agents} agents)")

        agent_id = f"agent_{uuid.uuid4().hex[:8]}"

        # Initialize PSO position based on role hierarchy
        if role == AgentRole.STRATEGIST:
            position = np.array([0.0, 5.0])  # Top of hierarchy
        elif role == AgentRole.COORDINATOR:
            position = np.array([np.random.uniform(-3, 3), 2.5])
        else:
            position = np.array([np.random.uniform(-5, 5), 0.0])

        agent = SwarmAgent(
            id=agent_id,
            role=role,
            capabilities=capabilities,
            position=position,
            velocity=np.random.randn(2) * 0.1,
            parent_id=parent_id,
            personal_best_position=position.copy(),
            personal_best=0.0
        )

        self.agents[agent_id] = agent

        # Update parent's children list
        if parent_id and parent_id in self.agents:
            self.agents[parent_id].children_ids.append(agent_id)

        # Persist to Redis
        await self._persist_agent(agent)

        logger.info(f"Agent registered: {agent_id} ({role.value}, parent={parent_id})")
        return agent

    async def _persist_agent(self, agent: SwarmAgent):
        """Persist agent state to Redis."""
        await self.redis_client.hset(f"swarm:agent:{agent.id}", mapping={
            "role": agent.role.value,
            "capabilities": json.dumps(agent.capabilities),
            "state": agent.state.value,
            "load": str(agent.current_load),
            "performance": str(agent.performance_score),
            "parent_id": agent.parent_id or "",
            "children_ids": json.dumps(agent.children_ids),
            "position": json.dumps(agent.position.tolist()),
            "last_heartbeat": agent.last_heartbeat.isoformat()
        })

    async def submit_task(self, task_id: str, requirements: Dict[str, Any],
                          priority: float = 1.0, deadline_seconds: int = 300,
                          dependencies: List[str] = None) -> str:
        """Submit a task for swarm allocation."""
        # Use PSO to find optimal agent allocation
        best_agent_id = await self._pso_allocate(task_id, requirements, priority)

        allocation = TaskAllocation(
            task_id=task_id,
            agent_id=best_agent_id,
            priority=priority,
            estimated_duration=requirements.get("estimated_duration", 60.0),
            assigned_at=datetime.utcnow(),
            deadline=datetime.utcnow() + timedelta(seconds=deadline_seconds),
            dependencies=dependencies or []
        )

        self.allocations[task_id] = allocation
        self.agents[best_agent_id].current_load += 0.1
        self.agents[best_agent_id].task_count += 1
        self.agents[best_agent_id].state = AgentState.ACTIVE

        await self._persist_agent(self.agents[best_agent_id])
        self.metrics["tasks_allocated"] += 1

        logger.info(f"Task {task_id} allocated to {best_agent_id} (priority={priority})")
        return best_agent_id

    async def _pso_allocate(self, task_id: str, requirements: Dict[str, Any],
                            priority: float) -> str:
        """Use Particle Swarm Optimization to find optimal agent-task match."""
        candidates = [
            a for a in self.agents.values()
            if a.state != AgentState.FAILED
            and all(cap in a.capabilities for cap in requirements.get("required_capabilities", []))
            and a.current_load < 0.8  # Not overloaded
        ]

        if not candidates:
            raise ValueError("No suitable agents available for task requirements")

        # Fitness function: combination of performance, load balance, and capability match
        def fitness(agent: SwarmAgent) -> float:
            capability_match = sum(1 for cap in requirements.get("required_capabilities", [])
                                   if cap in agent.capabilities) / max(len(requirements.get("required_capabilities", [1])), 1)
            load_penalty = agent.current_load ** 2  # Quadratic penalty for high load
            performance_bonus = agent.performance_score
            recency_bonus = 1.0 / (1.0 + (datetime.utcnow() - agent.last_heartbeat).total_seconds() / 60)

            return (capability_match * 0.4 + performance_bonus * 0.3 +
                    recency_bonus * 0.2 - load_penalty * 0.1)

        # Evaluate current positions
        for agent in candidates:
            score = fitness(agent)
            if score > agent.personal_best:
                agent.personal_best = score
                agent.personal_best_position = agent.position.copy()

            if score > self.global_best_value:
                self.global_best_value = score
                self.global_best_position = agent.position.copy()

        # PSO update for candidates
        for agent in candidates:
            r1, r2 = np.random.rand(2)
            agent.velocity = (self.pso_inertia * agent.velocity +
                              self.pso_cognitive * r1 * (agent.personal_best_position - agent.position) +
                              self.pso_social * r2 * (self.global_best_position - agent.position))
            agent.position += agent.velocity

        # Select best agent
        best_agent = max(candidates, key=fitness)
        return best_agent.id

    async def reach_consensus(self, proposal_id: str, proposal: str,
                            required_agents: List[str], timeout_seconds: int = 30) -> Tuple[bool, float]:
        """Execute Byzantine Fault Tolerant consensus on a proposal."""
        logger.info(f"Initiating consensus for proposal {proposal_id}")

        # Broadcast proposal to required agents
        votes = []
        for agent_id in required_agents:
            if agent_id not in self.agents:
                continue

            # Simulate agent voting (in production, this would be actual agent evaluation)
            agent = self.agents[agent_id]

            # Use LLM to evaluate proposal
            try:
                response = await self.llm.ainvoke(
                    f"Evaluate this proposal and respond with ONLY 'yes' or 'no':\n\n{proposal}"
                )
                vote = "yes" in response.content.lower()
                confidence = 0.9 if vote else 0.7
            except Exception:
                vote = False
                confidence = 0.0

            consensus_vote = ConsensusVote(
                agent_id=agent_id,
                proposal_id=proposal_id,
                vote=vote,
                confidence=confidence,
                timestamp=datetime.utcnow(),
                justification=f"Agent {agent_id} voted {'yes' if vote else 'no'}"
            )
            votes.append(consensus_vote)

        self.votes[proposal_id] = votes

        # Calculate consensus
        total_votes = len(votes)
        yes_votes = sum(1 for v in votes if v.vote)
        yes_confidence = sum(v.confidence for v in votes if v.vote) / max(yes_votes, 1)

        consensus_ratio = yes_votes / total_votes if total_votes > 0 else 0
        reached = consensus_ratio >= self.consensus_threshold

        if reached:
            self.metrics["consensus_reached"] += 1
            logger.info(f"Consensus reached for {proposal_id}: {yes_votes}/{total_votes} (confidence={yes_confidence:.2f})")
        else:
            logger.warning(f"Consensus failed for {proposal_id}: {yes_votes}/{total_votes}")

        return reached, consensus_ratio

    async def handle_agent_failure(self, agent_id: str):
        """Handle agent failure with automatic task reassignment."""
        if agent_id not in self.agents:
            return

        agent = self.agents[agent_id]
        agent.state = AgentState.FAILED
        self.metrics["agent_failures"] += 1

        logger.warning(f"Agent {agent_id} failed. Reassigning tasks...")

        # Find tasks allocated to this agent
        reassigned = []
        for task_id, allocation in self.allocations.items():
            if allocation.agent_id == agent_id:
                try:
                    # Get task requirements from Redis
                    task_reqs = json.loads(await self.redis_client.get(f"task:{task_id}:requirements") or "{}")
                    new_agent_id = await self._pso_allocate(task_id, task_reqs, allocation.priority)
                    allocation.agent_id = new_agent_id
                    self.agents[new_agent_id].current_load += 0.1
                    reassigned.append(task_id)
                    self.metrics["reassignments"] += 1
                except Exception as e:
                    logger.error(f"Failed to reassign task {task_id}: {e}")

        logger.info(f"Reassigned {len(reassigned)} tasks from failed agent {agent_id}")

        # Promote child if Strategist/Coordinator failed
        if agent.role in (AgentRole.STRATEGIST, AgentRole.COORDINATOR) and agent.children_ids:
            # Promote highest-performing child
            children = [self.agents[cid] for cid in agent.children_ids if cid in self.agents]
            if children:
                best_child = max(children, key=lambda a: a.performance_score)
                best_child.role = agent.role
                best_child.parent_id = agent.parent_id
                logger.info(f"Promoted {best_child.id} to {agent.role.value}")

    async def get_swarm_metrics(self) -> Dict[str, Any]:
        """Get comprehensive swarm health metrics."""
        active_agents = sum(1 for a in self.agents.values() if a.state == AgentState.ACTIVE)
        failed_agents = sum(1 for a in self.agents.values() if a.state == AgentState.FAILED)
        avg_load = np.mean([a.current_load for a in self.agents.values()]) if self.agents else 0
        avg_performance = np.mean([a.performance_score for a in self.agents.values()]) if self.agents else 0

        role_distribution = defaultdict(int)
        for a in self.agents.values():
            role_distribution[a.role.value] += 1

        return {
            "total_agents": len(self.agents),
            "active_agents": active_agents,
            "failed_agents": failed_agents,
            "average_load": round(avg_load, 3),
            "average_performance": round(avg_performance, 3),
            "role_distribution": dict(role_distribution),
            "tasks_allocated": self.metrics["tasks_allocated"],
            "tasks_completed": self.metrics["tasks_completed"],
            "consensus_reached": self.metrics["consensus_reached"],
            "agent_failures": self.metrics["agent_failures"],
            "reassignments": self.metrics["reassignments"],
            "timestamp": datetime.utcnow().isoformat()
        }


if __name__ == "__main__":
    async def demo():
        orchestrator = SwarmOrchestrator()

        # Register hierarchy
        strategist = await orchestrator.register_agent(AgentRole.STRATEGIST, ["planning", "evaluation", "decision_making"])

        coordinators = []
        for i in range(3):
            coord = await orchestrator.register_agent(
                AgentRole.COORDINATOR,
                ["task_decomposition", "resource_allocation", "monitoring"],
                parent_id=strategist.id
            )
            coordinators.append(coord)

        executors = []
        for coord in coordinators:
            for i in range(5):
                executor = await orchestrator.register_agent(
                    AgentRole.EXECUTOR,
                    ["coding", "data_analysis", "writing", "testing"],
                    parent_id=coord.id
                )
                executors.append(executor)

        # Submit tasks
        for i in range(10):
            await orchestrator.submit_task(
                f"task_{i}",
                {"required_capabilities": ["coding"], "estimated_duration": 120},
                priority=np.random.uniform(0.5, 1.0)
            )

        # Demo consensus
        reached, ratio = await orchestrator.reach_consensus(
            "prop_1",
            "Should we prioritize latency over accuracy in the current batch?",
            [strategist.id] + [c.id for c in coordinators[:2]]
        )

        metrics = await orchestrator.get_swarm_metrics()
        print(json.dumps(metrics, indent=2, default=str))

    asyncio.run(demo())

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
