"""
Research Agent - Task Definitions
Zahid Pasha, 2024
"""
from crewai import Task
from typing import List, Optional


def create_research_task(agent, topic: str, depth: str = "comprehensive") -> Task:
    """Define the initial research gathering task."""

    depth_instructions = {
        "brief": "Gather 5-7 key sources with high-level summaries.",
        "comprehensive": "Gather 15-20 sources across web, academic, and technical documentation. Provide detailed summaries with key findings.",
        "exhaustive": "Gather 30+ sources including seminal papers, recent preprints, patents, and technical blogs. Provide full abstracts and critical annotations."
    }

    return Task(
        description=f"""Research the topic: "{topic}"

        Instructions:
        {depth_instructions.get(depth, depth_instructions["comprehensive"])}

        For each source, provide:
        - Title and author/organization
        - URL or DOI
        - Publication date
        - Key findings (2-3 bullet points)
        - Relevance score (1-10)
        - Any methodological notes or limitations

        Organize sources by category:
        1. Foundational/Seminal Work
        2. Recent Advances (last 2 years)
        3. Industry Applications
        4. Critical Perspectives / Limitations

        Ensure all information is current and verifiable. Flag any uncertain information explicitly.""",

        expected_output="""A structured research document containing:
        - Executive summary of the topic landscape (300 words)
        - Categorized source list with full annotations
        - Initial identification of key debates and open questions
        - Source quality assessment matrix
        - Gaps in current research (what is missing or underexplored)""",

        agent=agent,
        async_execution=False
    )


def create_analysis_task(agent, context_task, synthesis_depth: str = "comprehensive") -> Task:
    """Define the analysis and synthesis task."""

    return Task(
        description=f"""Analyze and synthesize the research findings from the previous task.

        Synthesis Instructions ({synthesis_depth}):
        - Identify 3-5 major themes or patterns across sources
        - Map the evolution of ideas chronologically
        - Highlight contradictions, controversies, and unresolved debates
        - Evaluate the strength of evidence for each major claim
        - Identify methodological trends (what approaches are gaining/losing favor)

        Critical Analysis Requirements:
        - Assess the robustness of key studies (sample sizes, replication status)
        - Identify potential biases in the literature (publication bias, funding sources)
        - Evaluate the practical applicability of findings
        - Suggest 2-3 high-impact research directions that are currently unexplored

        Output should be analytical, not merely descriptive. Challenge assumptions and question conventional wisdom where warranted.""",

        expected_output="""A synthesis report containing:
        - Thematic framework (3-5 themes with evidence mapping)
        - Chronological evolution map
        - Controversy and contradiction matrix
        - Evidence strength assessment (strong/moderate/weak for each claim)
        - Bias and limitation audit
        - Recommended future research directions with justification""",

        agent=agent,
        context=[context_task],
        async_execution=False
    )


def create_writing_task(agent, context_tasks: List[Task], output_format: str = "markdown") -> Task:
    """Define the report writing task."""

    format_instructions = {
        "markdown": "Write in clean Markdown with proper headings, bullet points, and code blocks where relevant. Include a table of contents.",
        "latex": "Write in LaTeX format suitable for academic submission. Include proper citations, equations, and figure placeholders.",
        "json": "Output a structured JSON object with hierarchical sections."
    }

    return Task(
        description=f"""Write a publication-quality research report on the topic based on the research and analysis provided.

        Writing Requirements:
        {format_instructions.get(output_format, format_instructions["markdown"])}

        Report Structure:
        1. Executive Summary (250 words) - Key takeaways for decision-makers
        2. Introduction - Context, scope, and methodology
        3. Literature Landscape - Organized by themes (not just source-by-source)
        4. Critical Analysis - Strengths, weaknesses, and gaps
        5. Synthesis & Insights - Your original analysis and frameworks
        6. Future Directions - Actionable research agenda
        7. Conclusion - Concise summary of implications
        8. References - Full bibliography with DOIs/URLs

        Style Guidelines:
        - Use active voice
        - Define technical terms on first use
        - Include concrete examples and case studies
        - Use comparative tables where appropriate
        - Every claim must be traceable to a source or explicitly marked as inference
        - Target audience: Technical but non-specialist (e.g., senior engineers, product managers)""",

        expected_output="""A complete, self-contained research report that:
        - Stands alone without requiring the raw research notes
        - Has clear narrative flow from introduction to conclusion
        - Balances depth with accessibility
        - Includes all citations and references
        - Has been self-edited for clarity, grammar, and consistency
        - Is ready for publication or stakeholder distribution""",

        agent=agent,
        context=context_tasks,
        async_execution=False
    )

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

# 2026-06-10

# 2026-06-10

# 2026-06-10
