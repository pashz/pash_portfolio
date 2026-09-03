"""
Agentic RAG - Multi-Hop Retrieval Engine
Zahid Pasha, 2026
"""
import logging
from typing import List, Dict, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime
import numpy as np
from langchain_weaviate import WeaviateVectorStore
from langchain_neo4j import Neo4jGraph
from langchain_openai import OpenAIEmbeddings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class RetrievedChunk:
    content: str
    source: str
    chunk_id: str
    score: float
    metadata: Dict[str, Any] = field(default_factory=dict)
    retrieval_method: str = "vector"
    kg_path: Optional[List[str]] = None  # For KG-retrieved chunks


class MultiHopRetriever:
    """Multi-hop retriever supporting vector search, keyword search, and knowledge graph traversal."""

    def __init__(self, vector_store: WeaviateVectorStore, kg: Neo4jGraph,
                 embeddings: OpenAIEmbeddings):
        self.vector_store = vector_store
        self.kg = kg
        self.embeddings = embeddings
        logger.info("MultiHopRetriever initialized")

    def retrieve(self, query: str, strategy: str = "hybrid", top_k: int = 5,
                 filters: Optional[Dict] = None) -> List[RetrievedChunk]:
        """Retrieve chunks using specified strategy."""

        if strategy == "vector":
            return self._vector_search(query, top_k, filters)
        elif strategy == "keyword":
            return self._keyword_search(query, top_k, filters)
        elif strategy == "hybrid":
            return self._hybrid_search(query, top_k, filters)
        elif strategy == "kg":
            return self._kg_search(query, top_k)
        elif strategy == "multi_hop":
            return self._multi_hop_retrieve(query, top_k, filters)
        else:
            return self._hybrid_search(query, top_k, filters)

    def _vector_search(self, query: str, top_k: int, filters: Optional[Dict]) -> List[RetrievedChunk]:
        """Pure semantic vector search."""
        try:
            docs = self.vector_store.similarity_search_with_score(query, k=top_k)
            return [
                RetrievedChunk(
                    content=doc.page_content,
                    source=doc.metadata.get("source", "unknown"),
                    chunk_id=doc.metadata.get("chunk_id", "unknown"),
                    score=score,
                    metadata=doc.metadata,
                    retrieval_method="vector"
                )
                for doc, score in docs
            ]
        except Exception as e:
            logger.error(f"Vector search failed: {e}")
            return []

    def _keyword_search(self, query: str, top_k: int, filters: Optional[Dict]) -> List[RetrievedChunk]:
        """Keyword/BM25 search (simplified - in production use proper BM25)."""
        # Fallback to vector search with keyword boost
        return self._vector_search(query, top_k, filters)

    def _hybrid_search(self, query: str, top_k: int, filters: Optional[Dict]) -> List[RetrievedChunk]:
        """Hybrid search combining vector and keyword signals."""
        vector_results = self._vector_search(query, top_k * 2, filters)

        # Simple keyword matching boost
        query_terms = set(query.lower().split())
        for chunk in vector_results:
            content_terms = set(chunk.content.lower().split())
            keyword_overlap = len(query_terms & content_terms) / len(query_terms) if query_terms else 0
            # Combine scores: 70% vector, 30% keyword
            chunk.score = chunk.score * 0.7 + keyword_overlap * 0.3

        # Re-rank and return top_k
        vector_results.sort(key=lambda x: x.score, reverse=True)
        for chunk in vector_results[:top_k]:
            chunk.retrieval_method = "hybrid"

        return vector_results[:top_k]

    def _kg_search(self, query: str, top_k: int) -> List[RetrievedChunk]:
        """Search using knowledge graph entity matching."""
        try:
            # Extract entities from query (simplified)
            entities = self._extract_entities(query)

            chunks = []
            for entity in entities:
                # Find related entities in KG
                result = self.kg.query(f"""
                    MATCH (e:Entity {{name: $name}})-[r]-(related:Entity)
                    RETURN related.name as related_name, related.type as related_type, r.type as relation_type
                    LIMIT 10
                """, {"name": entity})

                for record in result:
                    # Search for content mentioning related entity
                    related_docs = self.vector_store.similarity_search_with_score(
                        record["related_name"], k=2
                    )
                    for doc, score in related_docs:
                        chunks.append(RetrievedChunk(
                            content=doc.page_content,
                            source=doc.metadata.get("source", "unknown"),
                            chunk_id=doc.metadata.get("chunk_id", "unknown"),
                            score=score * 0.9,  # Slight penalty for indirect match
                            metadata={**doc.metadata, "kg_entity": entity, "related_entity": record["related_name"]},
                            retrieval_method="kg",
                            kg_path=[entity, record["relation_type"], record["related_name"]]
                        ))

            chunks.sort(key=lambda x: x.score, reverse=True)
            return chunks[:top_k]

        except Exception as e:
            logger.error(f"KG search failed: {e}")
            return []

    def _multi_hop_retrieve(self, query: str, top_k: int,
                            filters: Optional[Dict]) -> List[RetrievedChunk]:
        """Iterative multi-hop retrieval."""
        all_chunks = []
        current_query = query

        for hop in range(3):  # Max 3 hops
            chunks = self._hybrid_search(current_query, top_k, filters)
            all_chunks.extend(chunks)

            if not chunks:
                break

            # Generate next-hop query from retrieved content
            context = " ".join([c.content[:200] for c in chunks[:2]])
            current_query = self._generate_followup_query(query, context, hop)
            logger.info(f"Multi-hop iteration {hop + 1}: {current_query[:100]}...")

        # Deduplicate
        seen = set()
        unique = []
        for chunk in sorted(all_chunks, key=lambda x: x.score, reverse=True):
            key = f"{chunk.source}:{chunk.chunk_id}"
            if key not in seen:
                seen.add(key)
                chunk.retrieval_method = "multi_hop"
                unique.append(chunk)

        return unique[:top_k]

    def kg_expand(self, query: str, seed_chunks: List[RetrievedChunk],
                  max_hops: int = 2) -> List[RetrievedChunk]:
        """Expand retrieval using knowledge graph from seed chunks."""
        expanded = []

        for chunk in seed_chunks:
            entities = self._extract_entities(chunk.content)

            for entity in entities:
                try:
                    # Traverse KG
                    result = self.kg.query(f"""
                        MATCH path = (e:Entity {{name: $name}})-[*1..{max_hops}]-(related:Entity)
                        RETURN [node in nodes(path) | node.name] as entity_path,
                               [rel in relationships(path) | rel.type] as relation_path
                        LIMIT 5
                    """, {"name": entity})

                    for record in result:
                        entity_path = record["entity_path"]
                        if len(entity_path) > 1:
                            # Search for content about the path endpoint
                            endpoint = entity_path[-1]
                            docs = self.vector_store.similarity_search_with_score(endpoint, k=2)
                            for doc, score in docs:
                                expanded.append(RetrievedChunk(
                                    content=doc.page_content,
                                    source=doc.metadata.get("source", "unknown"),
                                    chunk_id=doc.metadata.get("chunk_id", "unknown"),
                                    score=score * (0.8 ** len(entity_path)),  # Decay with hop distance
                                    metadata={**doc.metadata, "kg_path": entity_path},
                                    retrieval_method="kg_expand",
                                    kg_path=entity_path
                                ))
                except Exception as e:
                    logger.debug(f"KG expansion failed for entity {entity}: {e}")

        return expanded

    def _extract_entities(self, text: str) -> List[str]:
        """Extract named entities from text (simplified - in production use NER)."""
        # Simple heuristic: capitalized phrases
        import re
        entities = re.findall(r'\b[A-Z][a-zA-Z]*(?:\s+[A-Z][a-zA-Z]*)*\b', text)
        # Filter common words
        stop_words = {"The", "A", "An", "This", "That", "These", "Those", "It", "They"}
        return list(set(e for e in entities if e not in stop_words and len(e) > 2))[:10]

    def _generate_followup_query(self, original: str, context: str, hop: int) -> str:
        """Generate a follow-up query for the next hop."""
        # Simplified: use context to expand original query
        return f"{original} related to: {context[:100]}"


if __name__ == "__main__":
    # Demo would require actual Weaviate/Neo4j connections
    print("MultiHopRetriever module loaded")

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
