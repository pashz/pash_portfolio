"""
Research Agent - CrewAI Orchestration
Zahid Pasha, 2024
"""
import os
from typing import List, Dict
from crewai import Crew, Process
from agents import create_researcher, create_analyst, create_writer
from tasks import create_research_task, create_analysis_task, create_writing_task
from langchain_openai import ChatOpenAI
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ResearchCrew:
    def __init__(self, topic: str, depth: str = "comprehensive", output_format: str = "markdown"):
        self.topic = topic
        self.depth = depth
        self.output_format = output_format

        # Initialize LLM
        self.llm = ChatOpenAI(
            model="gpt-4-turbo-preview",
            temperature=0.3,
            api_key=os.getenv("OPENAI_API_KEY")
        )

        # Create agents
        self.researcher = create_researcher(self.llm)
        self.analyst = create_analyst(self.llm)
        self.writer = create_writer(self.llm)

        logger.info(f"ResearchCrew initialized for topic: {topic}")

    def run(self, max_iterations: int = 3) -> Dict:
        """Execute the research pipeline with iterative refinement."""

        # Phase 1: Initial Research
        research_task = create_research_task(self.researcher, self.topic, self.depth)

        # Phase 2: Analysis & Synthesis
        analysis_task = create_analysis_task(
            self.analyst,
            context_task=research_task,
            synthesis_depth=self.depth
        )

        # Phase 3: Report Generation
        writing_task = create_writing_task(
            self.writer,
            context_tasks=[research_task, analysis_task],
            output_format=self.output_format
        )

        # Assemble crew with hierarchical process
        crew = Crew(
            agents=[self.researcher, self.analyst, self.writer],
            tasks=[research_task, analysis_task, writing_task],
            process=Process.hierarchical,
            manager_llm=self.llm,
            verbose=True,
            max_iterations=max_iterations,
            memory=True,
            cache=True
        )

        logger.info("Starting research crew execution...")
        result = crew.kickoff()

        return {
            "topic": self.topic,
            "depth": self.depth,
            "output": result,
            "agents_used": [a.role for a in crew.agents],
            "tasks_completed": len(crew.tasks)
        }

    def save_report(self, result: Dict, output_path: str):
        """Save the generated report to disk."""
        from pathlib import Path

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        if self.output_format == "markdown":
            with open(output_path, "w") as f:
                f.write(f"# Research Report: {self.topic}

")
                f.write(f"**Depth:** {self.depth}

")
                f.write(f"**Generated:** {result.get('timestamp', 'N/A')}

")
                f.write("---

")
                f.write(str(result["output"]))
        elif self.output_format == "json":
            import json
            with open(output_path, "w") as f:
                json.dump(result, f, indent=2, default=str)

        logger.info(f"Report saved to {output_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic", required=True, help="Research topic")
    parser.add_argument("--depth", default="comprehensive", choices=["brief", "comprehensive", "exhaustive"])
    parser.add_argument("--format", default="markdown", choices=["markdown", "json", "latex"])
    parser.add_argument("--output", default="report.md")
    args = parser.parse_args()

    crew = ResearchCrew(topic=args.topic, depth=args.depth, output_format=args.format)
    result = crew.run()
    crew.save_report(result, args.output)
    print(f"Research complete. Report saved to {args.output}")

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
