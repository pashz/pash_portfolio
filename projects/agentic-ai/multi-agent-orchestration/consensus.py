"""
Multi-Agent Orchestration - Byzantine Fault Tolerant Consensus
Zahid Pasha, 2025
"""
import hashlib
import json
import logging
from typing import Dict, List, Optional, Tuple, Set
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VoteValue(Enum):
    YES = "yes"
    NO = "no"
    ABSTAIN = "abstain"


class ConsensusPhase(Enum):
    PROPOSE = "propose"
    PREVOTE = "prevote"
    PRECOMMIT = "precommit"
    COMMIT = "commit"


@dataclass
class Proposal:
    id: str
    content: str
    proposer_id: str
    timestamp: datetime
    hash: str
    parent_proposal_id: Optional[str] = None

    def compute_hash(self) -> str:
        data = f"{self.id}:{self.content}:{self.proposer_id}:{self.timestamp.isoformat()}"
        return hashlib.sha256(data.encode()).hexdigest()[:16]


@dataclass
class Vote:
    proposal_id: str
    agent_id: str
    phase: ConsensusPhase
    value: VoteValue
    confidence: float
    timestamp: datetime
    signature: str = ""  # In production: cryptographic signature

    def verify(self) -> bool:
        # Simplified verification
        return 0.0 <= self.confidence <= 1.0


class BFTConsensus:
    """Byzantine Fault Tolerant consensus using Tendermint-like mechanism."""

    def __init__(self, total_nodes: int, byzantine_threshold: float = 0.33):
        self.total_nodes = total_nodes
        self.byzantine_threshold = byzantine_threshold
        self.quorum_threshold = int(np.ceil(2 * total_nodes / 3))

        self.proposals: Dict[str, Proposal] = {}
        self.votes: Dict[str, Dict[ConsensusPhase, List[Vote]]] = {}
        self.committed: Dict[str, bool] = {}
        self.rounds: Dict[str, int] = {}

        logger.info(f"BFTConsensus initialized: {total_nodes} nodes, quorum={self.quorum_threshold}")

    def propose(self, proposal_id: str, content: str, proposer_id: str) -> Proposal:
        """Create a new proposal."""
        proposal = Proposal(
            id=proposal_id,
            content=content,
            proposer_id=proposer_id,
            timestamp=datetime.utcnow(),
            hash=""
        )
        proposal.hash = proposal.compute_hash()

        self.proposals[proposal_id] = proposal
        self.votes[proposal_id] = {phase: [] for phase in ConsensusPhase}
        self.rounds[proposal_id] = 0

        logger.info(f"Proposal {proposal_id} created by {proposer_id}")
        return proposal

    def cast_vote(self, vote: Vote) -> bool:
        """Cast a vote in a consensus round."""
        if vote.proposal_id not in self.proposals:
            logger.warning(f"Vote for unknown proposal: {vote.proposal_id}")
            return False

        if not vote.verify():
            logger.warning(f"Invalid vote from {vote.agent_id}")
            return False

        # Check for double voting in same phase
        existing = [v for v in self.votes[vote.proposal_id][vote.phase]
                    if v.agent_id == vote.agent_id]
        if existing:
            logger.warning(f"Double vote detected from {vote.agent_id} in phase {vote.phase.value}")
            return False

        self.votes[vote.proposal_id][vote.phase].append(vote)
        logger.debug(f"Vote recorded: {vote.agent_id} -> {vote.value.value} ({vote.phase.value})")
        return True

    def check_quorum(self, proposal_id: str, phase: ConsensusPhase) -> Tuple[bool, float]:
        """Check if quorum is reached for a phase."""
        if proposal_id not in self.votes:
            return False, 0.0

        phase_votes = self.votes[proposal_id][phase]
        if len(phase_votes) < self.quorum_threshold:
            return False, 0.0

        # Count weighted votes (by confidence)
        yes_weight = sum(v.confidence for v in phase_votes if v.value == VoteValue.YES)
        no_weight = sum(v.confidence for v in phase_votes if v.value == VoteValue.NO)
        total_weight = yes_weight + no_weight

        if total_weight == 0:
            return False, 0.0

        yes_ratio = yes_weight / total_weight
        reached = len(phase_votes) >= self.quorum_threshold and yes_ratio >= 0.5

        return reached, yes_ratio

    def run_consensus_round(self, proposal_id: str) -> Tuple[bool, str]:
        """Execute a full consensus round (Propose -> Prevote -> Precommit -> Commit)."""
        if proposal_id not in self.proposals:
            return False, "Proposal not found"

        proposal = self.proposals[proposal_id]
        round_num = self.rounds[proposal_id]

        logger.info(f"Starting consensus round {round_num} for {proposal_id}")

        # Phase 1: Propose (already done when proposal created)

        # Phase 2: Prevote
        prevote_reached, prevote_ratio = self.check_quorum(proposal_id, ConsensusPhase.PREVOTE)
        if not prevote_reached:
            self.rounds[proposal_id] += 1
            return False, f"Prevote quorum not reached (ratio={prevote_ratio:.2f})"

        logger.info(f"Prevote quorum reached: {prevote_ratio:.2f}")

        # Phase 3: Precommit
        precommit_reached, precommit_ratio = self.check_quorum(proposal_id, ConsensusPhase.PRECOMMIT)
        if not precommit_reached:
            self.rounds[proposal_id] += 1
            return False, f"Precommit quorum not reached (ratio={precommit_ratio:.2f})"

        logger.info(f"Precommit quorum reached: {precommit_ratio:.2f}")

        # Phase 4: Commit
        self.committed[proposal_id] = True
        logger.info(f"Consensus reached for {proposal_id} in round {round_num}")
        return True, f"Committed with {precommit_ratio:.2f} agreement"

    def get_consensus_result(self, proposal_id: str) -> Dict:
        """Get detailed consensus result for a proposal."""
        if proposal_id not in self.proposals:
            return {"error": "Proposal not found"}

        result = {
            "proposal_id": proposal_id,
            "proposal_hash": self.proposals[proposal_id].hash,
            "committed": self.committed.get(proposal_id, False),
            "rounds": self.rounds.get(proposal_id, 0),
            "votes": {}
        }

        for phase in ConsensusPhase:
            phase_votes = self.votes[proposal_id][phase]
            yes_count = sum(1 for v in phase_votes if v.value == VoteValue.YES)
            no_count = sum(1 for v in phase_votes if v.value == VoteValue.NO)
            abstain_count = sum(1 for v in phase_votes if v.value == VoteValue.ABSTAIN)

            result["votes"][phase.value] = {
                "total": len(phase_votes),
                "yes": yes_count,
                "no": no_count,
                "abstain": abstain_count,
                "quorum_reached": len(phase_votes) >= self.quorum_threshold
            }

        return result

    def detect_byzantine_behavior(self, proposal_id: str) -> List[str]:
        """Identify potentially malicious agents through vote pattern analysis."""
        suspicious = []

        if proposal_id not in self.votes:
            return suspicious

        # Check for agents who voted differently in different phases for same proposal
        agent_votes: Dict[str, Dict[ConsensusPhase, VoteValue]] = {}
        for phase in ConsensusPhase:
            for vote in self.votes[proposal_id][phase]:
                if vote.agent_id not in agent_votes:
                    agent_votes[vote.agent_id] = {}
                agent_votes[vote.agent_id][phase] = vote.value

        # Inconsistent voting: YES in prevote but NO in precommit (without justification)
        for agent_id, votes in agent_votes.items():
            prevote = votes.get(ConsensusPhase.PREVOTE)
            precommit = votes.get(ConsensusPhase.PRECOMMIT)

            if prevote and precommit and prevote != precommit:
                # Check if confidence dropped significantly (possible attack)
                prevote_conf = next(v.confidence for v in self.votes[proposal_id][ConsensusPhase.PREVOTE] if v.agent_id == agent_id)
                precommit_conf = next(v.confidence for v in self.votes[proposal_id][ConsensusPhase.PRECOMMIT] if v.agent_id == agent_id)

                if prevote_conf > 0.8 and precommit_conf < 0.3:
                    suspicious.append(agent_id)
                    logger.warning(f"Potential Byzantine agent detected: {agent_id}")

        return suspicious


class WeightedConsensus(BFTConsensus):
    """Extended BFT with reputation-weighted voting."""

    def __init__(self, total_nodes: int, byzantine_threshold: float = 0.33):
        super().__init__(total_nodes, byzantine_threshold)
        self.reputations: Dict[str, float] = {}  # agent_id -> reputation score
        self.reputation_decay: float = 0.95  # Daily decay factor

    def set_reputation(self, agent_id: str, score: float):
        """Set initial reputation for an agent."""
        self.reputations[agent_id] = max(0.0, min(1.0, score))

    def update_reputation(self, agent_id: str, vote_correct: bool):
        """Update reputation based on voting accuracy."""
        current = self.reputations.get(agent_id, 0.5)
        if vote_correct:
            self.reputations[agent_id] = min(1.0, current + 0.05)
        else:
            self.reputations[agent_id] = max(0.0, current - 0.1)

    def check_quorum(self, proposal_id: str, phase: ConsensusPhase) -> Tuple[bool, float]:
        """Check quorum with reputation-weighted votes."""
        if proposal_id not in self.votes:
            return False, 0.0

        phase_votes = self.votes[proposal_id][phase]

        # Calculate weighted vote counts
        yes_weight = sum(
            v.confidence * self.reputations.get(v.agent_id, 0.5)
            for v in phase_votes if v.value == VoteValue.YES
        )
        no_weight = sum(
            v.confidence * self.reputations.get(v.agent_id, 0.5)
            for v in phase_votes if v.value == VoteValue.NO
        )
        total_weight = yes_weight + no_weight

        # Weighted quorum: sum of reputations of voters must exceed threshold
        total_reputation = sum(self.reputations.get(v.agent_id, 0.5) for v in phase_votes)
        quorum_reputation = sum(self.reputations.values()) * (2/3) if self.reputations else self.quorum_threshold

        if total_weight == 0 or total_reputation < quorum_reputation:
            return False, 0.0

        yes_ratio = yes_weight / total_weight
        reached = yes_ratio >= 0.5

        return reached, yes_ratio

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
