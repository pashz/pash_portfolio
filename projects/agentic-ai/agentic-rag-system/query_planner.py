"""
Agentic RAG - Query Planning & Decomposition
Zahid Pasha, 2026
"""
import json
import logging
from typing import List, Dict, Optional, Any
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RetrievalStrategy(Enum):
    VECTOR = "vector"           # Pure semantic search
    KEYWORD = "keyword"         # BM25/keyword search
    HYBRID = "hybrid"           # Vector + keyword fusion
    KG = "knowledge_graph"      # Graph traversal
    MULTI_HOP = "multi_hop"     # Iterative retrieval


@dataclass
class SubQuery:
    text: str
    retrieval_strategy: str = "hybrid"
    expected_chunks: int = 5
    requires_kg: bool = False
    kg_hops: int = 0
    filters: Dict[str, Any] = field(default_factory=dict)
    dependencies: List[str] = field(default_factory=list)  # IDs of sub-queries this depends on
    priority: int = 1  # Execution order (lower = earlier)


@dataclass
class QueryPlan:
    original_query: str
    sub_queries: List[SubQuery]
    estimated_complexity: str  # simple, moderate, complex
    requires_multi_hop: bool = False
    requires_reasoning: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.utcnow)


class QueryPlanner:
    """Decomposes complex queries into executable sub-queries with retrieval strategies."""

    def __init__(self, llm: ChatOpenAI):
        self.llm = llm
        logger.info("QueryPlanner initialized")

    def decompose(self, query: str, context: Optional[Dict] = None) -> QueryPlan:
        """Decompose a query into a structured plan."""

        planning_prompt = f"""You are an expert query planner for a retrieval-augmented generation system.
        Your task is to decompose complex questions into atomic sub-queries that can be executed independently.

        Original Query: {query}

        Analysis Instructions:
        1. Identify if the query is simple (single fact), moderate (multiple facts), or complex (reasoning, comparison, multi-hop)
        2. Break down into sub-queries that each retrieve a specific piece of information
        3. For each sub-query, determine the best retrieval strategy:
           - "vector": For semantic/conceptual queries
           - "keyword": For specific terms, names, identifiers
           - "hybrid": For queries needing both semantic and exact matching
           - "kg": For queries about relationships between entities
           - "multi_hop": For queries requiring connecting multiple pieces of information
        4. Identify dependencies between sub-queries (some may need results from others)
        5. Flag if knowledge graph traversal would help

        Respond in this exact JSON format:
        {{
            "estimated_complexity": "simple|moderate|complex",
            "requires_multi_hop": true|false,
            "requires_reasoning": true|false,
            "sub_queries": [
                {{
                    "text": "the sub-query text",
                    "retrieval_strategy": "vector|keyword|hybrid|kg|multi_hop",
                    "expected_chunks": 5,
                    "requires_kg": false,
                    "kg_hops": 0,
                    "filters": {{"source_type": "optional_filter"}},
                    "dependencies": [],
                    "priority": 1
                }}
            ],
            "reasoning": "explanation of decomposition strategy"
        }}

        Important:
        - Each sub-query should be self-contained and answerable independently
        - Use "multi_hop" strategy only when information must be connected across documents
        - Set kg_hops > 0 only when graph traversal is needed (1-3 hops max)
        - Priority determines execution order; dependent queries should have higher priority"""

        try:
            response = self.llm.invoke([HumanMessage(content=planning_prompt)])
            plan_data = json.loads(response.content)

            sub_queries = []
            for sq_data in plan_data.get("sub_queries", []):
                sub_queries.append(SubQuery(
                    text=sq_data["text"],
                    retrieval_strategy=sq_data.get("retrieval_strategy", "hybrid"),
                    expected_chunks=sq_data.get("expected_chunks", 5),
                    requires_kg=sq_data.get("requires_kg", False),
                    kg_hops=sq_data.get("kg_hops", 0),
                    filters=sq_data.get("filters", {}),
                    dependencies=sq_data.get("dependencies", []),
                    priority=sq_data.get("priority", 1)
                ))

            # Sort by priority
            sub_queries.sort(key=lambda x: x.priority)

            plan = QueryPlan(
                original_query=query,
                sub_queries=sub_queries,
                estimated_complexity=plan_data.get("estimated_complexity", "moderate"),
                requires_multi_hop=plan_data.get("requires_multi_hop", False),
                requires_reasoning=plan_data.get("requires_reasoning", False),
                metadata={
                    "reasoning": plan_data.get("reasoning", ""),
                    "context": context
                }
            )

            logger.info(f"Query decomposed: {len(sub_queries)} sub-queries, complexity={plan.estimated_complexity}")
            return plan

        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse query plan JSON: {e}")
            # Fallback: single sub-query
            return QueryPlan(
                original_query=query,
                sub_queries=[SubQuery(text=query, retrieval_strategy="hybrid")],
                estimated_complexity="simple",
                requires_multi_hop=False,
                requires_reasoning=False
            )
        except Exception as e:
            logger.error(f"Query planning failed: {e}")
            return QueryPlan(
                original_query=query,
                sub_queries=[SubQuery(text=query)],
                estimated_complexity="simple"
            )

    def replan(self, original_plan: QueryPlan, critique_feedback: Dict) -> QueryPlan:
        """Replan based on critique feedback."""
        logger.info("Replanning based on critique feedback...")

        feedback_text = json.dumps(critique_feedback, indent=2)

        replan_prompt = f"""The previous query plan had issues. Please create an improved plan.

        Original Query: {original_plan.original_query}
        Previous Plan Issues: {feedback_text}

        Previous Sub-Queries: {chr(10).join([f"- {sq.text} ({sq.retrieval_strategy})" for sq in original_plan.sub_queries])}

        Create a new plan that addresses the identified issues. Follow the same JSON format as before.
        Focus on:
        - Adding missing sub-queries for incomplete coverage
        - Changing retrieval strategies for better results
        - Adding KG traversal where entity relationships are important
        - Adjusting expected_chunks based on information density needs"""

        try:
            response = self.llm.invoke([HumanMessage(content=replan_prompt)])
            plan_data = json.loads(response.content)

            sub_queries = []
            for sq_data in plan_data.get("sub_queries", []):
                sub_queries.append(SubQuery(
                    text=sq_data["text"],
                    retrieval_strategy=sq_data.get("retrieval_strategy", "hybrid"),
                    expected_chunks=sq_data.get("expected_chunks", 5),
                    requires_kg=sq_data.get("requires_kg", False),
                    kg_hops=sq_data.get("kg_hops", 0),
                    filters=sq_data.get("filters", {}),
                    dependencies=sq_data.get("dependencies", []),
                    priority=sq_data.get("priority", 1)
                ))

            sub_queries.sort(key=lambda x: x.priority)

            return QueryPlan(
                original_query=original_plan.original_query,
                sub_queries=sub_queries,
                estimated_complexity=plan_data.get("estimated_complexity", original_plan.estimated_complexity),
                requires_multi_hop=plan_data.get("requires_multi_hop", original_plan.requires_multi_hop),
                requires_reasoning=plan_data.get("requires_reasoning", original_plan.requires_reasoning),
                metadata={**original_plan.metadata, "replan": True, "feedback": critique_feedback}
            )

        except Exception as e:
            logger.error(f"Replanning failed: {e}")
            return original_plan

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
