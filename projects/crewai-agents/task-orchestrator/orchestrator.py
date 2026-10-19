"""
Task Orchestrator - Dynamic Hierarchical Agent System
Zahid Pasha, 2024
"""
import os
import json
import logging
from typing import Dict, List, Optional, Set, Tuple, Any
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import networkx as nx
from crewai import Crew, Process, Task, Agent
from langchain_openai import ChatOpenAI
import redis
from decomposer import TaskDecomposer
from agents import create_manager_agent, create_worker_agents, create_specialist_agents

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TaskStatus(Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    BLOCKED = "blocked"
    RETRYING = "retrying"


@dataclass
class SubTask:
    id: str
    name: str
    description: str
    agent_role: str
    dependencies: List[str] = field(default_factory=list)
    status: TaskStatus = TaskStatus.PENDING
    output: Optional[str] = None
    error: Optional[str] = None
    retry_count: int = 0
    max_retries: int = 3
    created_at: datetime = field(default_factory=datetime.utcnow)
    completed_at: Optional[datetime] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class OrchestrationResult:
    goal: str
    tasks_total: int
    tasks_completed: int
    tasks_failed: int
    execution_time_seconds: float
    final_output: str
    task_details: List[Dict]
    parallel_groups: List[List[str]]


class TaskOrchestrator:
    def __init__(self, redis_host: str = "localhost", redis_port: int = 6379):
        self.llm = ChatOpenAI(
            model="gpt-4-turbo-preview",
            temperature=0.2,
            api_key=os.getenv("OPENAI_API_KEY")
        )
        self.decomposer = TaskDecomposer(self.llm)
        self.redis_client = redis.Redis(host=redis_host, port=redis_port, decode_responses=True)

        # Agent registry
        self.manager = create_manager_agent(self.llm)
        self.workers = create_worker_agents(self.llm)
        self.specialists = create_specialist_agents(self.llm)

        self.all_agents = {self.manager.role: self.manager}
        self.all_agents.update({a.role: a for a in self.workers})
        self.all_agents.update({a.role: a for a in self.specialists})

        logger.info(f"TaskOrchestrator initialized with {len(self.all_agents)} agents")

    def orchestrate(self, goal: str, context: Optional[str] = None,
                    max_parallel: int = 3, timeout_minutes: int = 30) -> OrchestrationResult:
        """Main orchestration entry point."""
        start_time = datetime.utcnow()

        # Phase 1: Decompose goal into sub-tasks
        logger.info(f"Decomposing goal: {goal}")
        subtasks = self.decomposer.decompose(goal, context)

        # Phase 2: Build dependency graph
        graph = self._build_dependency_graph(subtasks)

        # Phase 3: Execute with parallelization
        results = self._execute_graph(graph, subtasks, max_parallel, timeout_minutes)

        # Phase 4: Synthesize final output
        final_output = self._synthesize_results(goal, results)

        execution_time = (datetime.utcnow() - start_time).total_seconds()

        completed = sum(1 for t in results if t.status == TaskStatus.COMPLETED)
        failed = sum(1 for t in results if t.status == TaskStatus.FAILED)

        # Identify parallel groups
        parallel_groups = self._identify_parallel_groups(graph)

        return OrchestrationResult(
            goal=goal,
            tasks_total=len(subtasks),
            tasks_completed=completed,
            tasks_failed=failed,
            execution_time_seconds=execution_time,
            final_output=final_output,
            task_details=[self._task_to_dict(t) for t in results],
            parallel_groups=parallel_groups
        )

    def _build_dependency_graph(self, subtasks: List[SubTask]) -> nx.DiGraph:
        """Build a directed graph of task dependencies."""
        graph = nx.DiGraph()
        task_map = {t.id: t for t in subtasks}

        for task in subtasks:
            graph.add_node(task.id, task=task)
            for dep_id in task.dependencies:
                if dep_id in task_map:
                    graph.add_edge(dep_id, task.id)

        # Check for cycles
        if not nx.is_directed_acyclic_graph(graph):
            cycles = list(nx.simple_cycles(graph))
            raise ValueError(f"Dependency cycles detected: {cycles}")

        logger.info(f"Dependency graph built: {len(subtasks)} tasks, {graph.number_of_edges()} dependencies")
        return graph

    def _execute_graph(self, graph: nx.DiGraph, subtasks: List[SubTask],
                       max_parallel: int, timeout_minutes: int) -> List[SubTask]:
        """Execute tasks respecting dependencies with parallelization."""
        task_map = {t.id: t for t in subtasks}
        completed_tasks: Set[str] = set()
        failed_tasks: Set[str] = set()
        in_progress: Set[str] = set()

        timeout = datetime.utcnow() + timedelta(minutes=timeout_minutes)

        while len(completed_tasks) + len(failed_tasks) < len(subtasks):
            if datetime.utcnow() > timeout:
                logger.error("Orchestration timeout reached")
                for tid in task_map:
                    if tid not in completed_tasks and tid not in failed_tasks:
                        task_map[tid].status = TaskStatus.FAILED
                        task_map[tid].error = "Timeout - orchestration exceeded time limit"
                break

            # Find ready tasks (all dependencies completed)
            ready = []
            for tid in graph.nodes:
                if tid in completed_tasks or tid in failed_tasks or tid in in_progress:
                    continue
                deps = list(graph.predecessors(tid))
                if all(d in completed_tasks for d in deps):
                    ready.append(tid)

            if not ready and not in_progress:
                # Deadlock or all remaining blocked by failures
                logger.warning("No ready tasks and none in progress. Checking for blocked tasks.")
                for tid in graph.nodes:
                    if tid not in completed_tasks and tid not in failed_tasks:
                        deps = list(graph.predecessors(tid))
                        if any(d in failed_tasks for d in deps):
                            task_map[tid].status = TaskStatus.BLOCKED
                            task_map[tid].error = "Blocked due to failed dependency"
                break

            # Execute ready tasks up to max_parallel
            to_execute = ready[:max_parallel - len(in_progress)]
            for tid in to_execute:
                self._execute_task(task_map[tid], task_map, completed_tasks)
                in_progress.add(tid)

            # Poll for completion (simplified - in production use async/threads)
            for tid in list(in_progress):
                task = task_map[tid]
                if task.status in (TaskStatus.COMPLETED, TaskStatus.FAILED):
                    in_progress.discard(tid)
                    if task.status == TaskStatus.COMPLETED:
                        completed_tasks.add(tid)
                    else:
                        failed_tasks.add(tid)

        return list(task_map.values())

    def _execute_task(self, subtask: SubTask, task_map: Dict[str, SubTask],
                      completed_tasks: Set[str]):
        """Execute a single subtask with its assigned agent."""
        agent = self.all_agents.get(subtask.agent_role)
        if not agent:
            subtask.status = TaskStatus.FAILED
            subtask.error = f"Agent '{subtask.agent_role}' not found in registry"
            return

        # Build context from completed dependencies
        context = ""
        for dep_id in subtask.dependencies:
            if dep_id in completed_tasks and task_map[dep_id].output:
                context += f"\n\n### Output from dependency '{dep_id}':\n{task_map[dep_id].output}"

        task = Task(
            description=f"""Execute the following subtask:

            Task: {subtask.name}
            Description: {subtask.description}

            Context from previous tasks:{context if context else " None (this is a root task)"}

            Instructions:
            - Execute this task completely and thoroughly
            - If you encounter blockers, document them clearly
            - Return a structured output that can be consumed by downstream tasks
            - Be precise and actionable in your output""",
            expected_output="A complete, well-structured output that fulfills the task description and can be used by dependent tasks.",
            agent=agent
        )

        try:
            subtask.status = TaskStatus.IN_PROGRESS
            crew = Crew(
                agents=[agent],
                tasks=[task],
                process=Process.sequential,
                verbose=False,
                max_iterations=3
            )
            result = crew.kickoff()

            subtask.output = str(result)
            subtask.status = TaskStatus.COMPLETED
            subtask.completed_at = datetime.utcnow()
            logger.info(f"Task {subtask.id} completed successfully")

        except Exception as e:
            subtask.retry_count += 1
            if subtask.retry_count < subtask.max_retries:
                subtask.status = TaskStatus.RETRYING
                subtask.error = f"Attempt {subtask.retry_count} failed: {str(e)}"
                logger.warning(f"Task {subtask.id} failed, retrying ({subtask.retry_count}/{subtask.max_retries})")
            else:
                subtask.status = TaskStatus.FAILED
                subtask.error = f"Final failure after {subtask.max_retries} retries: {str(e)}"
                logger.error(f"Task {subtask.id} failed permanently: {subtask.error}")

    def _synthesize_results(self, goal: str, subtasks: List[SubTask]) -> str:
        """Synthesize all completed task outputs into a coherent final result."""
        completed_outputs = [t for t in subtasks if t.status == TaskStatus.COMPLETED]

        synthesis_task = Task(
            description=f"""Synthesize the following completed task outputs into a final, coherent deliverable for the original goal.

            Original Goal: {goal}

            Completed Task Outputs:
            {chr(10).join([f"\n## {t.name}\n{t.output}" for t in completed_outputs])}

            Failed Tasks (if any):
            {chr(10).join([f"\n## {t.name} - FAILED: {t.error}" for t in subtasks if t.status == TaskStatus.FAILED])}

            Instructions:
            - Integrate all successful outputs into a unified response
            - Acknowledge any gaps caused by failed tasks
            - Ensure the final output directly addresses the original goal
            - Maintain consistency in tone, terminology, and formatting
            - Provide a summary of what was accomplished and any limitations""",
            expected_output="A comprehensive, well-structured final deliverable that represents the complete result of the orchestrated workflow.",
            agent=self.manager
        )

        crew = Crew(
            agents=[self.manager],
            tasks=[synthesis_task],
            process=Process.sequential,
            verbose=False
        )
        return str(crew.kickoff())

    def _identify_parallel_groups(self, graph: nx.DiGraph) -> List[List[str]]:
        """Identify groups of tasks that can be executed in parallel."""
        # Use topological generations
        generations = []
        for gen in nx.topological_generations(graph):
            generations.append(list(gen))
        return generations

    def _task_to_dict(self, task: SubTask) -> Dict:
        return {
            "id": task.id,
            "name": task.name,
            "agent_role": task.agent_role,
            "status": task.status.value,
            "dependencies": task.dependencies,
            "retry_count": task.retry_count,
            "error": task.error,
            "created_at": task.created_at.isoformat(),
            "completed_at": task.completed_at.isoformat() if task.completed_at else None,
            "output_length": len(task.output) if task.output else 0
        }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--goal", required=True, help="High-level goal to orchestrate")
    parser.add_argument("--context", help="Additional context for decomposition")
    parser.add_argument("--output", default="orchestration_result.json", help="Output file")
    parser.add_argument("--parallel", type=int, default=3, help="Max parallel tasks")
    parser.add_argument("--timeout", type=int, default=30, help="Timeout in minutes")
    args = parser.parse_args()

    orchestrator = TaskOrchestrator()
    result = orchestrator.orchestrate(
        goal=args.goal,
        context=args.context,
        max_parallel=args.parallel,
        timeout_minutes=args.timeout
    )

    with open(args.output, "w") as f:
        json.dump(result.__dict__, f, indent=2, default=str)

    print(f"Orchestration complete: {result.tasks_completed}/{result.tasks_total} tasks succeeded")
    print(f"Execution time: {result.execution_time_seconds:.1f}s")
    print(f"Result saved to {args.output}")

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
