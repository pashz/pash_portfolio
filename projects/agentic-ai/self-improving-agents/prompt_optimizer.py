"""
Self-Improving Agents - Evolutionary Prompt Optimization
Zahid Pasha, 2025-2026
"""
import random
import logging
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class PromptIndividual:
    prompt: str
    fitness: float = 0.0
    generation: int = 0
    parent_ids: List[int] = None

    def __post_init__(self):
        if self.parent_ids is None:
            self.parent_ids = []


class PromptOptimizer:
    """Evolutionary algorithm for optimizing system prompts."""

    def __init__(self, llm: ChatOpenAI, population_size: int = 20,
                 mutation_rate: float = 0.3, crossover_rate: float = 0.7,
                 elitism_count: int = 3, max_generations: int = 10):
        self.llm = llm
        self.population_size = population_size
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.elitism_count = elitism_count
        self.max_generations = max_generations
        self.generation = 0
        self.population: List[PromptIndividual] = []
        self.best_fitness_history: List[float] = []

    def evolve(self, base_prompt: str, improvement_direction: str) -> str:
        """Evolve a prompt toward the specified improvement direction."""
        logger.info(f"Starting prompt evolution: {improvement_direction}")

        # Initialize population
        self.population = self._initialize_population(base_prompt)

        for gen in range(self.max_generations):
            self.generation = gen

            # Evaluate fitness
            for individual in self.population:
                if individual.fitness == 0.0:
                    individual.fitness = self._evaluate_fitness(
                        individual.prompt, improvement_direction
                    )

            # Sort by fitness
            self.population.sort(key=lambda x: x.fitness, reverse=True)
            self.best_fitness_history.append(self.population[0].fitness)

            logger.info(f"Generation {gen}: best fitness = {self.population[0].fitness:.3f}")

            if self.population[0].fitness > 0.9:
                logger.info("Convergence reached")
                break

            # Create next generation
            new_population = self.population[:self.elitism_count]  # Elitism

            while len(new_population) < self.population_size:
                parent1 = self._tournament_select()
                parent2 = self._tournament_select()

                if random.random() < self.crossover_rate:
                    child = self._crossover(parent1, parent2)
                else:
                    child = PromptIndividual(
                        prompt=parent1.prompt,
                        generation=gen + 1,
                        parent_ids=[id(parent1), id(parent2)]
                    )

                if random.random() < self.mutation_rate:
                    child = self._mutate(child, improvement_direction)

                new_population.append(child)

            self.population = new_population

        # Return best prompt
        self.population.sort(key=lambda x: x.fitness, reverse=True)
        best = self.population[0]
        logger.info(f"Evolution complete. Best fitness: {best.fitness:.3f}")
        return best.prompt

    def _initialize_population(self, base_prompt: str) -> List[PromptIndividual]:
        """Create initial population with variations of base prompt."""
        population = [PromptIndividual(prompt=base_prompt, generation=0)]

        # Generate variations using LLM
        for i in range(self.population_size - 1):
            variation = self._generate_variation(base_prompt)
            population.append(PromptIndividual(
                prompt=variation,
                generation=0
            ))

        return population

    def _generate_variation(self, base_prompt: str) -> str:
        """Generate a prompt variation using LLM."""
        prompt = f"""Create a variation of the following system prompt. 
        Keep the core intent but rephrase, add detail, or restructure for clarity and effectiveness.

        Original:
        {base_prompt}

        Provide ONLY the rewritten prompt, no additional commentary."""

        try:
            response = self.llm.invoke([HumanMessage(content=prompt)])
            return response.content.strip()
        except Exception:
            # Fallback: simple modification
            lines = base_prompt.split("\n")
            random.shuffle(lines)
            return "\n".join(lines)

    def _evaluate_fitness(self, prompt: str, improvement_direction: str) -> float:
        """Evaluate prompt fitness using LLM-based scoring."""
        eval_prompt = f"""Rate the quality of this system prompt on a scale of 0.0 to 1.0.

        Improvement Target: {improvement_direction}

        Prompt:
        {prompt}

        Criteria:
        1. Clarity and specificity (0-0.25)
        2. Alignment with improvement target (0-0.25)
        3. Completeness (covers edge cases, error handling) (0-0.25)
        4. Conciseness (not verbose, no redundancy) (0-0.25)

        Respond with ONLY a number between 0.0 and 1.0."""

        try:
            response = self.llm.invoke([HumanMessage(content=eval_prompt)])
            score = float(response.content.strip())
            return max(0.0, min(1.0, score))
        except Exception:
            return 0.5

    def _tournament_select(self, tournament_size: int = 3) -> PromptIndividual:
        """Tournament selection for parent selection."""
        tournament = random.sample(self.population, min(tournament_size, len(self.population)))
        return max(tournament, key=lambda x: x.fitness)

    def _crossover(self, parent1: PromptIndividual, parent2: PromptIndividual) -> PromptIndividual:
        """Combine two prompts by section swapping."""
        p1_lines = parent1.prompt.split("\n")
        p2_lines = parent2.prompt.split("\n")

        if len(p1_lines) < 2 or len(p2_lines) < 2:
            # Word-level crossover
            p1_words = parent1.prompt.split()
            p2_words = parent2.prompt.split()
            split = random.randint(1, min(len(p1_words), len(p2_words)) - 1)
            child_text = " ".join(p1_words[:split] + p2_words[split:])
        else:
            # Line-level crossover
            split = random.randint(1, min(len(p1_lines), len(p2_lines)) - 1)
            child_text = "\n".join(p1_lines[:split] + p2_lines[split:])

        return PromptIndividual(
            prompt=child_text,
            generation=self.generation + 1,
            parent_ids=[id(parent1), id(parent2)]
        )

    def _mutate(self, individual: PromptIndividual, improvement_direction: str) -> PromptIndividual:
        """Apply mutation to a prompt."""
        prompt = individual.prompt

        mutation_type = random.choice(["add_instruction", "rephrase", "expand", "condense"])

        if mutation_type == "add_instruction":
            addition = f"\n- {improvement_direction}"
            prompt = prompt + addition
        elif mutation_type == "rephrase":
            # Use LLM to rephrase a random sentence
            sentences = prompt.split(". ")
            if len(sentences) > 1:
                idx = random.randint(0, len(sentences) - 1)
                sentences[idx] = self._rephrase(sentences[idx])
                prompt = ". ".join(sentences)
        elif mutation_type == "expand":
            prompt = prompt + f"\n\nAdditional context: {improvement_direction}"
        elif mutation_type == "condense":
            prompt = self._condense(prompt)

        return PromptIndividual(
            prompt=prompt,
            generation=individual.generation,
            parent_ids=individual.parent_ids
        )

    def _rephrase(self, text: str) -> str:
        """Use LLM to rephrase text."""
        try:
            response = self.llm.invoke([HumanMessage(content=f"Rephrase concisely: {text}")])
            return response.content.strip()
        except Exception:
            return text

    def _condense(self, text: str) -> str:
        """Condense prompt by removing redundancy."""
        try:
            response = self.llm.invoke([HumanMessage(content=f"Condense this prompt while preserving all instructions: {text}")])
            return response.content.strip()
        except Exception:
            return text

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
