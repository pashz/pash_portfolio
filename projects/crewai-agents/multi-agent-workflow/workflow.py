"""
Multi-Agent Workflow - Cross-Functional Software Development Crew
Zahid Pasha, 2024
"""
import os
from typing import Dict, List, Optional
from crewai import Crew, Process, Task
from agents import create_pm_agent, create_architect_agent, create_dev_agent, create_qa_agent
from tools import GitHubTools, CodeTools, TestTools
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
import json
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModuleSpec(BaseModel):
    name: str = Field(..., description="Module name")
    description: str = Field(..., description="What the module does")
    inputs: List[str] = Field(..., description="Expected input parameters")
    outputs: List[str] = Field(..., description="Expected outputs")
    dependencies: List[str] = Field(default_factory=list, description="Required dependencies")
    estimated_lines: int = Field(..., description="Estimated lines of code")


class CodeReview(BaseModel):
    approved: bool = Field(..., description="Whether the code passes review")
    issues: List[str] = Field(default_factory=list, description="List of issues found")
    suggestions: List[str] = Field(default_factory=list, description="Improvement suggestions")
    test_coverage_required: bool = Field(default=True, description="Whether tests are needed")


class DevelopmentWorkflow:
    def __init__(self, project_name: str, tech_stack: str):
        self.project_name = project_name
        self.tech_stack = tech_stack
        self.llm = ChatOpenAI(
            model="gpt-4-turbo-preview",
            temperature=0.2,
            api_key=os.getenv("OPENAI_API_KEY")
        )

        # Initialize tools
        self.github_tools = GitHubTools()
        self.code_tools = CodeTools()
        self.test_tools = TestTools()

        # Create agents
        self.pm = create_pm_agent(self.llm)
        self.architect = create_architect_agent(self.llm)
        self.dev = create_dev_agent(self.llm, self.code_tools, self.github_tools)
        self.qa = create_qa_agent(self.llm, self.test_tools)

        logger.info(f"DevelopmentWorkflow initialized for {project_name}")

    def run(self, feature_request: str, max_revisions: int = 3) -> Dict:
        """Execute the full development workflow with revision loops."""

        # Phase 1: Product Requirements
        req_task = Task(
            description=f"""Analyze the following feature request and produce a detailed Product Requirements Document (PRD).

            Feature Request: {feature_request}
            Tech Stack: {self.tech_stack}
            Project: {self.project_name}

            Your PRD must include:
            1. User stories (3-5) with acceptance criteria
            2. Functional requirements (numbered list)
            3. Non-functional requirements (performance, security, scalability)
            4. Module breakdown with interfaces
            5. Risk assessment and mitigation strategies
            6. Success metrics and KPIs

            Format: Structured Markdown with clear sections.""",
            expected_output="A comprehensive PRD document with all sections completed. Each requirement must be testable and specific.",
            agent=self.pm,
            output_json=ModuleSpec
        )

        # Phase 2: Architecture Design
        arch_task = Task(
            description=f"""Based on the PRD, design the system architecture for {self.project_name}.

            Deliverables:
            1. High-level architecture diagram (described in text/Mermaid)
            2. Component breakdown with responsibilities
            3. Data flow diagrams for key user stories
            4. API contract definitions (OpenAPI-style)
            5. Database schema design (if applicable)
            6. Technology choices with justification
            7. Deployment topology recommendation
            8. Security considerations (auth, data protection, audit)

            Constraints:
            - Tech stack: {self.tech_stack}
            - Must support horizontal scaling
            - Must include monitoring and observability hooks
            - Cost-conscious design decisions""",
            expected_output="Complete architecture document with diagrams, API contracts, and schema definitions. All decisions must be justified.",
            agent=self.architect,
            context=[req_task]
        )

        # Phase 3: Implementation (with potential revision loops)
        code_task = Task(
            description=f"""Implement the code for the feature based on the PRD and Architecture.

            Requirements:
            1. Write production-quality code following best practices for {self.tech_stack}
            2. Include comprehensive docstrings and type hints
            3. Add error handling and logging
            4. Follow the API contracts defined in the architecture
            5. Include a README with setup instructions
            6. Add configuration files (requirements.txt, Dockerfile if applicable)

            Code Quality Standards:
            - PEP 8 compliance (for Python)
            - SOLID principles adherence
            - DRY principle
            - Proper abstraction layers
            - No hardcoded secrets or credentials

            Output the complete code for all modules.""",
            expected_output="Complete, runnable codebase with all modules, tests, and documentation. Code must be syntactically correct and follow best practices.",
            agent=self.dev,
            context=[req_task, arch_task]
        )

        # Phase 4: Code Review & QA
        review_task = Task(
            description=f"""Review the implemented code against the PRD and Architecture.

            Review Checklist:
            1. Does the code implement all functional requirements? (Traceability)
            2. Are there any security vulnerabilities? (Injection, exposure, auth)
            3. Are there performance issues? (N+1 queries, memory leaks, blocking)
            4. Is error handling comprehensive? (Edge cases, graceful degradation)
            5. Is test coverage adequate? (Unit tests, integration tests)
            6. Are there code smells? (Duplication, long functions, tight coupling)
            7. Does it follow the architecture? (Layer violations, wrong abstractions)
            8. Documentation quality (README, inline docs, API docs)

            For each issue, provide:
            - Severity (Critical/High/Medium/Low)
            - Location (file/function/line)
            - Description
            - Suggested fix

            If issues are found, the code must be sent back for revision.""",
            expected_output="Detailed code review report with pass/fail status, issue list with severity ratings, and revision requirements if needed.",
            agent=self.qa,
            context=[req_task, arch_task, code_task],
            output_json=CodeReview
        )

        # Initial crew run
        crew = Crew(
            agents=[self.pm, self.architect, self.dev, self.qa],
            tasks=[req_task, arch_task, code_task, review_task],
            process=Process.sequential,
            verbose=True,
            memory=True,
            max_rpm=30
        )

        logger.info("Starting initial development workflow...")
        result = crew.kickoff()

        # Revision loop if needed
        revisions = 0
        current_code = code_task.output
        current_review = review_task.output

        while revisions < max_revisions:
            # Parse review output
            try:
                review_data = json.loads(current_review) if isinstance(current_review, str) else current_review
                if review_data.get("approved", False):
                    logger.info("Code review passed! No revisions needed.")
                    break
            except Exception:
                logger.warning("Could not parse review as JSON, assuming manual check needed.")
                break

            revisions += 1
            logger.info(f"Revision {revisions}/{max_revisions} required based on QA feedback.")

            # Create revision task
            revision_task = Task(
                description=f"""Revise the code based on the following QA feedback.

                Original Code:
                {current_code}

                QA Feedback:
                {current_review}

                Instructions:
                - Address ALL critical and high severity issues
                - Address medium severity issues where feasible
                - Maintain existing architecture and API contracts
                - Update tests to cover fixed issues
                - Provide a changelog of modifications

                Output the complete revised codebase.""",
                expected_output="Revised codebase with all critical issues resolved and a changelog of changes made.",
                agent=self.dev,
                context=[req_task, arch_task, review_task]
            )

            # Re-run review
            re_review_task = Task(
                description="Re-review the revised code. Focus on whether previous issues were resolved and if new issues were introduced.",
                expected_output="Updated review report. If all critical issues are resolved, approve the code.",
                agent=self.qa,
                context=[req_task, arch_task, revision_task]
            )

            revision_crew = Crew(
                agents=[self.dev, self.qa],
                tasks=[revision_task, re_review_task],
                process=Process.sequential,
                verbose=True,
                memory=True
            )

            revision_result = revision_crew.kickoff()
            current_code = revision_task.output
            current_review = re_review_task.output

        return {
            "project": self.project_name,
            "feature": feature_request,
            "tech_stack": self.tech_stack,
            "revisions": revisions,
            "final_code": current_code,
            "final_review": current_review,
            "workflow_output": result
        }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature", required=True, help="Feature request description")
    parser.add_argument("--project", default="saas-platform", help="Project name")
    parser.add_argument("--stack", default="Python/FastAPI/PostgreSQL/React", help="Tech stack")
    parser.add_argument("--output", default="output.json", help="Output file")
    parser.add_argument("--max-revisions", type=int, default=3, help="Max revision loops")
    args = parser.parse_args()

    workflow = DevelopmentWorkflow(args.project, args.stack)
    result = workflow.run(args.feature, max_revisions=args.max_revisions)

    with open(args.output, "w") as f:
        json.dump(result, f, indent=2, default=str)

    print(f"Workflow complete after {result['revisions']} revisions. Output saved to {args.output}")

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
