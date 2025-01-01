"""
Multi-Agent Workflow - Agent Definitions
Zahid Pasha, 2024
"""
from crewai import Agent
from langchain_openai import ChatOpenAI
from typing import Optional


def create_pm_agent(llm):
    return Agent(
        role="Product Manager",
        goal="""Translate vague feature requests into precise, testable product requirements 
        that engineers can implement without ambiguity. Ensure user value, business viability, 
        and technical feasibility are balanced.""",
        backstory="""You are a senior product manager with 10 years of experience building 
        B2B SaaS products. You have shipped 20+ products from 0 to 1. You excel at user research, 
        competitive analysis, and requirement decomposition. You write PRDs that engineers love 
        because they are clear, complete, and free of ambiguity. You never assume domain knowledge 
        and always define terms.""",
        llm=llm,
        verbose=True,
        allow_delegation=False,
        memory=True,
        max_iterations=3
    )


def create_architect_agent(llm):
    return Agent(
        role="System Architect",
        goal="""Design robust, scalable, and maintainable system architectures that align 
        with product requirements and business constraints. Make pragmatic technology choices 
        that balance innovation with operational stability.""",
        backstory="""You are a staff-level system architect who has designed platforms 
        serving 100M+ users. You have deep expertise in distributed systems, microservices, 
        event-driven architecture, and cloud-native design. You are known for your ability 
        to simplify complex requirements into elegant architectures. You always consider 
        the "-ilities": scalability, reliability, observability, security, and maintainability.""",
        llm=llm,
        verbose=True,
        allow_delegation=False,
        memory=True,
        max_iterations=3
    )


def create_dev_agent(llm, code_tools, github_tools):
    return Agent(
        role="Senior Software Engineer",
        goal="""Write clean, tested, and production-ready code that precisely implements 
        the specified architecture and requirements. Follow best practices, write comprehensive 
        tests, and ensure the code is maintainable.""",
        backstory="""You are a senior software engineer with 8 years of full-stack experience. 
        You have contributed to major open-source projects and have a GitHub profile with 5k+ stars. 
        You write code that is a pleasure to read and easy to maintain. You are obsessive about 
        test coverage, type safety, and documentation. You never leave TODOs without issue links 
        and always handle edge cases gracefully.""",
        llm=llm,
        tools=[*code_tools.get_tools(), *github_tools.get_tools()],
        verbose=True,
        allow_delegation=False,
        memory=True,
        max_iterations=5
    )


def create_qa_agent(llm, test_tools):
    return Agent(
        role="QA Engineer & Code Reviewer",
        goal="""Rigorously review code against requirements, identify bugs, security issues, 
        and design flaws before they reach production. Ensure all acceptance criteria are met 
        and the code adheres to team standards.""",
        backstory="""You are a senior QA engineer who transitioned from development. 
        You have 6 years of experience in automated testing, security auditing, and code review. 
        You have caught critical bugs that would have cost millions in production. You are 
        meticulous, thorough, and never let "it probably works" pass. You understand both 
        black-box testing and white-box code analysis. You write detailed bug reports that 
        developers can act on immediately.""",
        llm=llm,
        tools=[*test_tools.get_tools()],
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
