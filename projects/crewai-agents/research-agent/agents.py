"""
Research Agent - Agent Definitions
Zahid Pasha, 2024
"""
from crewai import Agent
from langchain_openai import ChatOpenAI
from langchain.tools import Tool
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.utilities import SerpAPIWrapper
from langchain_community.tools.arxiv.tool import ArxivQueryRun
import os


def create_researcher(llm):
    """Create the Researcher agent with search and retrieval tools."""

    search = DuckDuckGoSearchRun()
    serp = SerpAPIWrapper(serpapi_api_key=os.getenv("SERPAPI_API_KEY"))
    arxiv = ArxivQueryRun()

    tools = [
        Tool(
            name="web_search",
            func=search.run,
            description="Search the web for current information, news, and general knowledge."
        ),
        Tool(
            name="serp_search",
            func=serp.run,
            description="Use SerpAPI for structured search results with citations."
        ),
        Tool(
            name="arxiv_search",
            func=arxiv.run,
            description="Search academic papers and preprints on arXiv."
        )
    ]

    return Agent(
        role="Senior Research Analyst",
        goal="""Conduct exhaustive, multi-source research on the given topic. 
        Gather information from web sources, academic papers, and technical documentation. 
        Ensure all claims are verifiable and cite sources explicitly.""",
        backstory="""You are a world-class research analyst with 15 years of experience 
        across academia and industry. You have a PhD in Computer Science and have published 
        50+ papers. You are meticulous about source verification and never hallucinate facts. 
        You excel at finding obscure but relevant sources and synthesizing conflicting information.""",
        llm=llm,
        tools=tools,
        verbose=True,
        allow_delegation=False,
        memory=True,
        max_iterations=5
    )


def create_analyst(llm):
    """Create the Analyst agent for synthesis and critical evaluation."""

    return Agent(
        role="Research Synthesis Specialist",
        goal="""Analyze and synthesize raw research findings into structured insights. 
        Identify patterns, contradictions, and gaps in the literature. 
        Evaluate the quality and relevance of sources.""",
        backstory="""You are a critical thinking expert who specializes in separating signal from noise. 
        You have worked as a peer reviewer for top-tier journals (Nature, Science, ICML). 
        Your strength is identifying methodological flaws, conflicting claims, and emerging trends 
        that others miss. You think in frameworks and mental models.""",
        llm=llm,
        tools=[],
        verbose=True,
        allow_delegation=False,
        memory=True,
        max_iterations=3
    )


def create_writer(llm):
    """Create the Writer agent for report generation."""

    return Agent(
        role="Technical Report Writer",
        goal="""Transform analyzed research into publication-quality reports. 
        Write with clarity, precision, and narrative flow. 
        Structure arguments logically and support all claims with evidence.""",
        backstory="""You are an award-winning technical writer who has authored textbooks 
        and white papers for Fortune 500 companies. You have a gift for making complex 
        topics accessible without oversimplifying. You write in a style that is both 
        authoritative and engaging. You never use filler words or vague language.""",
        llm=llm,
        tools=[],
        verbose=True,
        allow_delegation=False,
        memory=True,
        max_iterations=3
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
