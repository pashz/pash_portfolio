"""
Task Decomposer - LLM-Based Goal Decomposition
Zahid Pasha, 2024
"""
import json
import logging
from typing import List, Dict, Optional
from dataclasses import dataclass
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SubTaskSpec(BaseModel):
    id: str = Field(..., description="Unique task identifier (e.g., T1, T2)")
    name: str = Field(..., description="Short, descriptive task name")
    description: str = Field(..., description="Detailed task description with expected output")
    agent_role: str = Field(..., description="Role of agent best suited for this task")
    dependencies: List[str] = Field(default_factory=list, description="IDs of tasks that must complete before this one")
    estimated_complexity: str = Field(..., description="low/medium/high")
    estimated_duration_minutes: int = Field(..., description="Estimated time to complete")


class DecompositionPlan(BaseModel):
    goal_summary: str = Field(..., description="Concise summary of the decomposed goal")
    subtasks: List[SubTaskSpec] = Field(..., description="List of subtasks")
    rationale: str = Field(..., description="Explanation of decomposition strategy")


class TaskDecomposer:
    def __init__(self, llm: ChatOpenAI):
        self.llm = llm
        self.parser = PydanticOutputParser(pydantic_object=DecompositionPlan)

        self.prompt = ChatPromptTemplate.from_template("""
You are an expert project manager and system architect. Your job is to decompose complex goals into 
manageable, well-defined subtasks that can be assigned to specialized AI agents.

## Goal to Decompose
{goal}

## Additional Context
{context}

## Available Agent Roles
- Research Analyst: Gathers information, searches web, reads documents
- Data Scientist: Analyzes data, builds models, generates insights
- Software Engineer: Writes code, designs systems, implements features
- Technical Writer: Creates documentation, reports, and presentations
- QA Engineer: Reviews quality, tests outputs, identifies issues
- Domain Expert: Provides specialized knowledge for specific fields

## Decomposition Rules
1. Each subtask must be atomic and have a clear deliverable
2. Dependencies must form a DAG (no cycles)
3. Parallelize where possible - minimize sequential dependencies
4. Match task complexity to agent capabilities
5. Include validation/review tasks for critical outputs
6. Estimate complexity and duration realistically

## Output Format
{format_instructions}

## Important
- Use task IDs like T1, T2, T3... for easy reference
- Ensure dependency IDs reference existing tasks
- Provide detailed descriptions so agents can execute without ambiguity
- Include rationale for your decomposition strategy
""")

    def decompose(self, goal: str, context: Optional[str] = None) -> List:
        """Decompose a goal into subtasks using LLM."""
        from orchestrator import SubTask

        logger.info(f"Decomposing goal: {goal[:100]}...")

        chain = self.prompt | self.llm | self.parser

        try:
            plan = chain.invoke({
                "goal": goal,
                "context": context or "No additional context provided.",
                "format_instructions": self.parser.get_format_instructions()
            })

            logger.info(f"Decomposed into {len(plan.subtasks)} subtasks")

            # Convert to SubTask objects
            subtasks = []
            for spec in plan.subtasks:
                subtasks.append(SubTask(
                    id=spec.id,
                    name=spec.name,
                    description=spec.description,
                    agent_role=spec.agent_role,
                    dependencies=spec.dependencies,
                    max_retries=3,
                    metadata={
                        "complexity": spec.estimated_complexity,
                        "estimated_duration": spec.estimated_duration_minutes
                    }
                ))

            return subtasks

        except Exception as e:
            logger.error(f"Decomposition failed: {e}")
            # Fallback: return a single task
            return [SubTask(
                id="T1",
                name="Execute Goal",
                description=goal,
                agent_role="Software Engineer",
                dependencies=[],
                max_retries=3
            )]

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
