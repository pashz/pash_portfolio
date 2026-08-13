"""
Agentic RAG - Answer Synthesis with Citation Tracking
Zahid Pasha, 2026
"""
import json
import logging
import re
from typing import List, Dict, Optional, Any
from dataclasses import dataclass, field
from datetime import datetime
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class Citation:
    claim_text: str
    source: str
    chunk_id: str
    chunk_content: str
    relevance_score: float
    citation_index: int


@dataclass
class SynthesizedAnswer:
    text: str
    confidence: float
    citations: List[Citation]
    reasoning_chain: List[str] = field(default_factory=list)
    uncertainty_flags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


class AnswerSynthesizer:
    """Synthesize answers from retrieved chunks with explicit citation tracking."""

    def __init__(self, llm: ChatAnthropic):
        self.llm = llm
        logger.info("AnswerSynthesizer initialized")

    def synthesize(self, query: str, chunks: List, query_plan: Any = None) -> SynthesizedAnswer:
        """Synthesize a comprehensive answer with citations."""

        # Prepare context with citation markers
        context_parts = []
        for i, chunk in enumerate(chunks):
            context_parts.append(
                f"[Source {i+1}] From {chunk.source} (chunk {chunk.chunk_id}):\n{chunk.content}\n"
            )

        context = "\n\n".join(context_parts)

        synthesis_prompt = f"""You are a precise research assistant. Synthesize a comprehensive answer to the question using ONLY the provided sources.

        Question: {query}

        Sources:
        {context}

        Instructions:
        1. Answer the question directly and comprehensively
        2. Cite sources using [Source N] format inline
        3. Every factual claim MUST have a citation
        4. If sources conflict, acknowledge the conflict and explain
        5. If information is missing, explicitly state what is unknown
        6. Do NOT use outside knowledge - only the provided sources
        7. Structure the answer with clear sections if the question has multiple parts
        8. Include a confidence assessment at the end (High/Medium/Low) with justification

        Format your response as:
        ANSWER: [your synthesized answer with inline citations]

        CONFIDENCE: [High/Medium/Low]
        REASONING: [brief explanation of how you arrived at the answer]
        UNCERTAINTIES: [list any remaining uncertainties or gaps]"""

        try:
            response = self.llm.invoke([
                SystemMessage(content="You are a meticulous research synthesizer. You never hallucinate and always cite your sources."),
                HumanMessage(content=synthesis_prompt)
            ])

            content = response.content

            # Parse response
            answer_text = self._extract_section(content, "ANSWER:")
            confidence_str = self._extract_section(content, "CONFIDENCE:")
            reasoning = self._extract_section(content, "REASONING:")
            uncertainties = self._extract_section(content, "UNCERTAINTIES:")

            # Map confidence string to float
            confidence_map = {"high": 0.9, "medium": 0.6, "low": 0.3}
            confidence = confidence_map.get(confidence_str.lower().strip().split()[0], 0.5)

            # Extract citations from answer text
            citations = self._extract_citations(answer_text, chunks)

            # Verify all claims have citations
            missing_citations = self._check_citation_coverage(answer_text, citations)
            if missing_citations:
                confidence *= 0.8  # Penalize missing citations
                uncertainties += f"\nMissing citations for: {', '.join(missing_citations)}"

            return SynthesizedAnswer(
                text=answer_text,
                confidence=confidence,
                citations=citations,
                reasoning_chain=[reasoning] if reasoning else [],
                uncertainty_flags=uncertainties.split("\n") if uncertainties else [],
                metadata={
                    "sources_used": len(set(c.source for c in citations)),
                    "chunks_used": len(citations),
                    "synthesis_timestamp": datetime.utcnow().isoformat()
                }
            )

        except Exception as e:
            logger.error(f"Synthesis failed: {e}")
            return SynthesizedAnswer(
                text="Unable to synthesize answer due to an error.",
                confidence=0.0,
                citations=[],
                uncertainty_flags=[str(e)]
            )

    def _extract_section(self, text: str, marker: str) -> str:
        """Extract text after a marker until the next marker or end."""
        pattern = f"{re.escape(marker)}(.*?)(?=\n[A-Z]+:|$)"
        match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()
        return ""

    def _extract_citations(self, answer_text: str, chunks: List) -> List[Citation]:
        """Extract and verify citations from answer text."""
        citations = []
        citation_pattern = r'\[Source\s*(\d+)\]'

        for match in re.finditer(citation_pattern, answer_text):
            source_num = int(match.group(1))
            if 1 <= source_num <= len(chunks):
                chunk = chunks[source_num - 1]

                # Find the claim text around the citation
                start = max(0, match.start() - 200)
                end = min(len(answer_text), match.end() + 50)
                claim_text = answer_text[start:end].strip()

                citations.append(Citation(
                    claim_text=claim_text,
                    source=chunk.source,
                    chunk_id=chunk.chunk_id,
                    chunk_content=chunk.content[:300],
                    relevance_score=chunk.score,
                    citation_index=source_num
                ))

        return citations

    def _check_citation_coverage(self, answer_text: str, citations: List[Citation]) -> List[str]:
        """Check for claims that lack citations."""
        # Simple heuristic: sentences without citation markers
        sentences = re.split(r'(?<=[.!?])\s+', answer_text)
        missing = []

        for sentence in sentences:
            # Skip short sentences, questions, and section headers
            if len(sentence) < 20 or sentence.strip().endswith("?"):
                continue
            if not re.search(r'\[Source\s*\d+\]', sentence):
                # Check if it contains factual claims (has dates, numbers, specific names)
                if re.search(r'\b\d{4}\b|\b[A-Z][a-zA-Z]+\b', sentence):
                    missing.append(sentence[:80] + "...")

        return missing[:5]  # Return top 5 missing

    def verify_factual_consistency(self, answer: SynthesizedAnswer, chunks: List) -> Dict:
        """Verify that answer claims are consistent with source chunks."""
        verification_results = []

        for citation in answer.citations:
            # Simple containment check (in production, use NLI models)
            claim_keywords = set(citation.claim_text.lower().split())
            source_keywords = set(citation.chunk_content.lower().split())
            overlap = len(claim_keywords & source_keywords) / len(claim_keywords) if claim_keywords else 0

            verification_results.append({
                "citation_index": citation.citation_index,
                "source": citation.source,
                "consistency_score": overlap,
                "verified": overlap > 0.3,
                "claim": citation.claim_text[:100]
            })

        overall_consistency = sum(r["consistency_score"] for r in verification_results) / len(verification_results) if verification_results else 0

        return {
            "overall_consistency": overall_consistency,
            "citation_verifications": verification_results,
            "all_verified": all(r["verified"] for r in verification_results)
        }


if __name__ == "__main__":
    print("AnswerSynthesizer module loaded")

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
