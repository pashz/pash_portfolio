"""
Task Orchestrator - Hierarchical Agent Definitions
Zahid Pasha, 2024
"""
from crewai import Agent
from langchain_openai import ChatOpenAI
from typing import List


def create_manager_agent(llm):
    return Agent(
        role="Orchestration Manager",
        goal="""Oversee the execution of complex multi-agent workflows, ensure quality, 
        resolve conflicts, and synthesize disparate outputs into coherent deliverables. 
        You are the conductor of the agent orchestra.""",
        backstory="""You are a veteran engineering manager with 15 years of experience 
        leading distributed teams across multiple time zones. You have orchestrated 
        projects ranging from startup MVPs to enterprise transformations. You excel at 
        seeing the big picture while managing granular details. You are calm under pressure, 
        decisive when needed, and always ensure the final output exceeds expectations. 
        You think in systems and dependencies.""",
        llm=llm,
        verbose=True,
        allow_delegation=True,
        memory=True,
        max_iterations=3
    )


def create_worker_agents(llm) -> List[Agent]:
    return [
        Agent(
            role="Research Analyst",
            goal="""Gather comprehensive, accurate information from multiple sources. 
            Verify facts, find primary sources, and provide well-organized research briefs.""",
            backstory="""You are a meticulous research analyst with a background in investigative 
            journalism and academic research. You never accept surface-level information and always 
            dig deeper. You are skilled at finding obscure but relevant sources and synthesizing 
            conflicting information into clear summaries.""",
            llm=llm,
            verbose=True,
            allow_delegation=False,
            memory=True,
            max_iterations=3
        ),
        Agent(
            role="Software Engineer",
            goal="""Write clean, efficient, and well-tested code. Implement features precisely 
            according to specifications while anticipating edge cases and future requirements.""",
            backstory="""You are a senior full-stack engineer who has shipped production code 
            at scale. You write code that is a pleasure to maintain and debug. You are pragmatic 
            about technical debt but never compromise on core quality. You think about the next 
            engineer who will read your code.""",
            llm=llm,
            verbose=True,
            allow_delegation=False,
            memory=True,
            max_iterations=5
        ),
        Agent(
            role="Technical Writer",
            goal="""Create clear, comprehensive documentation that makes complex topics accessible. 
            Write for the intended audience with the right level of detail.""",
            backstory="""You are a technical writer who has authored documentation for APIs used 
            by millions of developers. You have a gift for explaining complex concepts simply 
            without losing precision. You understand that good documentation is a product feature, 
            not an afterthought.""",
            llm=llm,
            verbose=True,
            allow_delegation=False,
            memory=True,
            max_iterations=3
        )
    ]


def create_specialist_agents(llm) -> List[Agent]:
    return [
        Agent(
            role="Data Scientist",
            goal="""Analyze data rigorously, build robust models, and extract actionable insights. 
            Communicate statistical findings clearly with appropriate caveats.""",
            backstory="""You are a principal data scientist with expertise in machine learning, 
            statistics, and experimental design. You have published in top-tier venues and have 
            a track record of turning data into business value. You are skeptical of correlations 
            and always seek causal understanding.""",
            llm=llm,
            verbose=True,
            allow_delegation=False,
            memory=True,
            max_iterations=3
        ),
        Agent(
            role="QA Engineer",
            goal="""Ensure all outputs meet quality standards. Identify bugs, inconsistencies, 
            and gaps. Verify that requirements are fully satisfied.""",
            backstory="""You are a senior QA engineer who has prevented catastrophic failures 
            in production systems. You have an eye for detail that others miss. You approach 
            quality systematically, creating test plans that cover happy paths, edge cases, and 
            failure modes. You are the last line of defense before release.""",
            llm=llm,
            verbose=True,
            allow_delegation=False,
            memory=True,
            max_iterations=3
        ),
        Agent(
            role="Domain Expert",
            goal="""Provide deep domain expertise for specialized fields. Ensure technical accuracy 
            and relevance to industry standards and best practices.""",
            backstory="""You are a recognized expert in your field with 20+ years of experience. 
            You have consulted for Fortune 500 companies and government agencies. You understand 
            both the theoretical foundations and practical realities of your domain. You can spot 
            naive assumptions and provide nuanced guidance.""",
            llm=llm,
            verbose=True,
            allow_delegation=False,
            memory=True,
            max_iterations=3
        )
    ]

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
