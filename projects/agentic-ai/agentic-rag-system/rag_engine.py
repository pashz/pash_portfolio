"""
Agentic RAG System - Core Engine
Zahid Pasha, 2026
"""
import os
import json
import logging
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_weaviate import WeaviateVectorStore
from langchain_neo4j import Neo4jGraph
import weaviate
from weaviate.classes.init import Auth

from query_planner import QueryPlanner, QueryPlan, SubQuery
from retriever import MultiHopRetriever, RetrievedChunk
from synthesizer import AnswerSynthesizer, SynthesizedAnswer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RAGState:
    """State object for the agentic RAG LangGraph."""
    def __init__(self):
        self.original_query: str = ""
        self.query_plan: Optional[QueryPlan] = None
        self.retrieved_chunks: List[RetrievedChunk] = []
        self.synthesized_answer: Optional[SynthesizedAnswer] = None
        self.iteration: int = 0
        self.max_iterations: int = 3
        self.confidence_threshold: float = 0.85
        self.status: str = "initialized"
        self.errors: List[str] = []
        self.metadata: Dict[str, Any] = {}


class AgenticRAG:
    """Production-grade agentic RAG system with multi-hop reasoning."""

    def __init__(self):
        # LLM providers
        self.planner_llm = ChatOpenAI(
            model="gpt-4o",
            temperature=0.1,
            api_key=os.getenv("OPENAI_API_KEY")
        )
        self.synthesizer_llm = ChatAnthropic(
            model="claude-3-5-sonnet-20241022",
            temperature=0.2,
            api_key=os.getenv("ANTHROPIC_API_KEY")
        )

        # Embeddings
        self.embeddings = OpenAIEmbeddings(
            model="text-embedding-3-large",
            api_key=os.getenv("OPENAI_API_KEY")
        )

        # Vector store
        self.weaviate_client = weaviate.connect_to_weaviate_cloud(
            cluster_url=os.getenv("WEAVIATE_URL"),
            auth_credentials=Auth.api_key(os.getenv("WEAVIATE_API_KEY")),
        )
        self.vector_store = WeaviateVectorStore(
            client=self.weaviate_client,
            index_name="Documents",
            text_key="content",
            embedding=self.embeddings
        )

        # Knowledge graph
        self.kg = Neo4jGraph(
            url=os.getenv("NEO4J_URL", "bolt://localhost:7687"),
            username=os.getenv("NEO4J_USER", "neo4j"),
            password=os.getenv("NEO4J_PASSWORD", "password")
        )

        # Subsystems
        self.query_planner = QueryPlanner(self.planner_llm)
        self.retriever = MultiHopRetriever(
            vector_store=self.vector_store,
            kg=self.kg,
            embeddings=self.embeddings
        )
        self.synthesizer = AnswerSynthesizer(self.synthesizer_llm)

        # Build agentic graph
        self.rag_graph = self._build_rag_graph()

        logger.info("AgenticRAG engine initialized")

    def _build_rag_graph(self) -> StateGraph:
        """Build the LangGraph for agentic RAG workflow."""
        graph = StateGraph(RAGState)

        graph.add_node("plan", self._plan_query)
        graph.add_node("retrieve", self._execute_retrieval)
        graph.add_node("synthesize", self._synthesize_answer)
        graph.add_node("critique", self._critique_answer)
        graph.add_node("refine", self._refine_retrieval)

        graph.set_entry_point("plan")
        graph.add_edge("plan", "retrieve")
        graph.add_edge("retrieve", "synthesize")
        graph.add_edge("synthesize", "critique")

        graph.add_conditional_edges(
            "critique",
            self._should_refine,
            {"refine": "refine", "end": END}
        )
        graph.add_edge("refine", "retrieve")

        return graph.compile(checkpointer=MemorySaver())

    def query(self, question: str, context: Optional[Dict] = None) -> Dict[str, Any]:
        """Execute a full agentic RAG query."""
        state = RAGState()
        state.original_query = question
        state.metadata = context or {}

        logger.info(f"Processing query: {question[:100]}...")

        try:
            result = self.rag_graph.invoke(state)

            if result.synthesized_answer:
                return {
                    "answer": result.synthesized_answer.text,
                    "confidence": result.synthesized_answer.confidence,
                    "citations": [c.__dict__ for c in result.synthesized_answer.citations],
                    "sub_queries": [sq.__dict__ for sq in (result.query_plan.sub_queries if result.query_plan else [])],
                    "retrieval_stats": {
                        "chunks_retrieved": len(result.retrieved_chunks),
                        "sources": list(set(c.source for c in result.retrieved_chunks)),
                        "kg_hops": result.metadata.get("kg_hops", 0)
                    },
                    "iterations": result.iteration,
                    "status": result.status
                }
            else:
                return {
                    "answer": "Unable to generate a confident answer.",
                    "confidence": 0.0,
                    "citations": [],
                    "status": "failed",
                    "errors": result.errors
                }

        except Exception as e:
            logger.error(f"RAG query failed: {e}")
            return {
                "answer": "An error occurred while processing your query.",
                "confidence": 0.0,
                "status": "error",
                "errors": [str(e)]
            }

    def _plan_query(self, state: RAGState) -> RAGState:
        """Plan the retrieval strategy for the query."""
        logger.info("Planning query decomposition...")

        try:
            plan = self.query_planner.decompose(state.original_query)
            state.query_plan = plan
            state.status = "planned"
            logger.info(f"Query decomposed into {len(plan.sub_queries)} sub-queries")
        except Exception as e:
            state.errors.append(f"Query planning failed: {str(e)}")
            state.status = "planning_failed"

        return state

    def _execute_retrieval(self, state: RAGState) -> RAGState:
        """Execute multi-hop retrieval based on query plan."""
        if not state.query_plan:
            state.errors.append("No query plan available for retrieval")
            return state

        logger.info("Executing multi-hop retrieval...")

        all_chunks = []
        kg_hops = 0

        for sub_query in state.query_plan.sub_queries:
            try:
                chunks = self.retriever.retrieve(
                    query=sub_query.text,
                    strategy=sub_query.retrieval_strategy,
                    top_k=sub_query.expected_chunks,
                    filters=sub_query.filters
                )
                all_chunks.extend(chunks)

                # Knowledge graph expansion for multi-hop
                if sub_query.requires_kg:
                    kg_chunks = self.retriever.kg_expand(
                        query=sub_query.text,
                        seed_chunks=chunks,
                        max_hops=sub_query.kg_hops
                    )
                    all_chunks.extend(kg_chunks)
                    kg_hops += sub_query.kg_hops

            except Exception as e:
                state.errors.append(f"Retrieval failed for sub-query '{sub_query.text}': {str(e)}")

        # Deduplicate and rank
        seen = set()
        unique_chunks = []
        for chunk in sorted(all_chunks, key=lambda c: c.score, reverse=True):
            key = f"{chunk.source}:{chunk.chunk_id}"
            if key not in seen:
                seen.add(key)
                unique_chunks.append(chunk)

        state.retrieved_chunks = unique_chunks[:50]  # Keep top 50
        state.metadata["kg_hops"] = kg_hops
        state.status = "retrieved"

        logger.info(f"Retrieved {len(state.retrieved_chunks)} unique chunks")
        return state

    def _synthesize_answer(self, state: RAGState) -> RAGState:
        """Synthesize answer from retrieved chunks."""
        if not state.retrieved_chunks:
            state.errors.append("No chunks available for synthesis")
            return state

        logger.info("Synthesizing answer...")

        try:
            answer = self.synthesizer.synthesize(
                query=state.original_query,
                chunks=state.retrieved_chunks,
                query_plan=state.query_plan
            )
            state.synthesized_answer = answer
            state.status = "synthesized"
            logger.info(f"Answer synthesized with confidence {answer.confidence:.3f}")
        except Exception as e:
            state.errors.append(f"Synthesis failed: {str(e)}")
            state.status = "synthesis_failed"

        return state

    def _critique_answer(self, state: RAGState) -> RAGState:
        """Critique the synthesized answer for factual accuracy and completeness."""
        if not state.synthesized_answer:
            return state

        logger.info("Critiquing answer...")

        critique_prompt = f"""Critique the following answer for factual accuracy, completeness, and relevance to the question.

        Question: {state.original_query}

        Answer: {state.synthesized_answer.text}

        Retrieved Sources: {chr(10).join([f"- {c.source} (score: {c.score:.3f}): {c.content[:200]}..." for c in state.retrieved_chunks[:5]])}

        Evaluate on:
        1. Factual accuracy (are claims supported by sources?)
        2. Completeness (does it answer all parts of the question?)
        3. Relevance (is there irrelevant information?)
        4. Confidence calibration (is the stated confidence appropriate?)

        Respond in JSON:
        {{
            "passes": true/false,
            "confidence_adjustment": float (-0.2 to +0.2),
            "issues": ["issue1", "issue2"],
            "suggested_sub_queries": ["additional query if needed"]
        }}"""

        try:
            response = self.planner_llm.invoke([HumanMessage(content=critique_prompt)])
            critique = json.loads(response.content)

            # Adjust confidence
            state.synthesized_answer.confidence = max(0.0, min(1.0,
                state.synthesized_answer.confidence + critique.get("confidence_adjustment", 0.0)
            ))

            state.metadata["critique"] = critique
            state.status = "critiqued"

            if not critique.get("passes", True):
                state.metadata["refinement_needed"] = True
                state.metadata["suggested_sub_queries"] = critique.get("suggested_sub_queries", [])
                logger.info("Critique identified issues, refinement needed")
            else:
                logger.info("Critique passed")

        except Exception as e:
            state.errors.append(f"Critique failed: {str(e)}")
            state.status = "critique_failed"

        return state

    def _should_refine(self, state: RAGState) -> str:
        """Determine if refinement is needed."""
        state.iteration += 1

        if state.iteration >= state.max_iterations:
            logger.info("Max iterations reached, ending")
            return "end"

        if state.synthesized_answer and state.synthesized_answer.confidence >= state.confidence_threshold:
            logger.info("Confidence threshold met, ending")
            return "end"

        if not state.metadata.get("refinement_needed", False):
            return "end"

        logger.info(f"Refinement needed (iteration {state.iteration})")
        return "refine"

    def _refine_retrieval(self, state: RAGState) -> RAGState:
        """Refine retrieval strategy based on critique feedback."""
        logger.info("Refining retrieval strategy...")

        # Add suggested sub-queries to plan
        suggested = state.metadata.get("suggested_sub_queries", [])
        if suggested and state.query_plan:
            for sq_text in suggested:
                from query_planner import SubQuery
                state.query_plan.sub_queries.append(SubQuery(
                    text=sq_text,
                    retrieval_strategy="hybrid",
                    expected_chunks=5,
                    requires_kg=True,
                    kg_hops=2
                ))

        # Clear refinement flag
        state.metadata["refinement_needed"] = False
        state.status = "refining"

        return state

    def ingest_document(self, content: str, metadata: Dict[str, Any]) -> str:
        """Ingest a document into the vector store and knowledge graph."""
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        # Split into chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        chunks = splitter.split_text(content)

        # Add to vector store
        doc_ids = self.vector_store.add_texts(
            texts=chunks,
            metadatas=[{**metadata, "chunk_index": i} for i in range(len(chunks))]
        )

        # Extract entities and relations for KG
        try:
            self._update_knowledge_graph(content, metadata)
        except Exception as e:
            logger.warning(f"KG update failed: {e}")

        logger.info(f"Ingested document with {len(chunks)} chunks")
        return doc_ids[0] if doc_ids else ""

    def _update_knowledge_graph(self, content: str, metadata: Dict):
        """Extract entities and relations and update Neo4j."""
        extraction_prompt = f"""Extract key entities and relationships from this text.
        Return JSON format: {{"entities": [{{"name": "...", "type": "..."}}], "relations": [{{"from": "...", "to": "...", "type": "..."}}]}}

        Text: {content[:3000]}"""

        try:
            response = self.planner_llm.invoke([HumanMessage(content=extraction_prompt)])
            data = json.loads(response.content)

            # Create entities
            for entity in data.get("entities", []):
                self.kg.query(f"""
                    MERGE (e:Entity {{name: $name, type: $type}})
                    SET e.source = $source
                """, {"name": entity["name"], "type": entity["type"], "source": metadata.get("source", "unknown")})

            # Create relations
            for rel in data.get("relations", []):
                self.kg.query(f"""
                    MATCH (a:Entity {{name: $from}}), (b:Entity {{name: $to}})
                    MERGE (a)-[r:RELATES {{type: $type}}]->(b)
                    SET r.source = $source
                """, {"from": rel["from"], "to": rel["to"], "type": rel["type"], "source": metadata.get("source", "unknown")})

        except Exception as e:
            logger.warning(f"Entity extraction failed: {e}")


if __name__ == "__main__":
    rag = AgenticRAG()

    # Demo query
    result = rag.query("What are the key differences between agentic RAG and traditional RAG, and what are the main challenges in implementing agentic retrieval systems?")

    print(json.dumps(result, indent=2, default=str))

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
