"""
Agent generation and JSON database I/O for Experiment 1.1.

Agents are initialized from Gaussian clusters centered on ideological
centroids (progressive, conservative, centrist). Their profiles are
persisted to agents_db.json for inspection and reproducibility.
"""

import json
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional

from .config import (
    CLUSTER_CENTROIDS, CLUSTER_STD,
    TRAIT_ADAPTABILITY, TRAIT_SELF_PRESERVATION,
)


@dataclass
class Agent:
    """
    A single agent in the coalition simulation.

    Attributes:
        agent_id:            Permanent 0-indexed identifier (never changes).
        belief_vector:       5D — care, fairness, loyalty, authority, purity.
        political_alignment: 2D — economic (0=left, 1=right), social (0=conservative, 1=liberal).
        interests:           4D — career, mobility, lifestyle, technology.
        strategic_traits:    5D — adaptability, self_preservation, aggression,
                             coalition_seeking, risk_tolerance.
        cluster_id:          Which Gaussian cluster this agent was sampled from.
        eliminated_round:    Round in which eliminated (1-indexed), or -1 if survived all rounds.
    """
    agent_id: int
    belief_vector: np.ndarray
    political_alignment: np.ndarray
    interests: np.ndarray
    strategic_traits: np.ndarray
    cluster_id: int
    eliminated_round: int = -1


def initialize_agents(
    n_agents: int,
    n_clusters: int,
    cluster_std: float,
    rng: np.random.Generator,
) -> List[Agent]:
    """
    Generate agents by sampling from Gaussian clusters.

    Args:
        n_agents:    Total number of agents to create.
        n_clusters:  Number of ideological clusters to use (max 3).
        cluster_std: Standard deviation for Gaussian sampling around centroids.
        rng:         NumPy random generator for reproducibility.

    Returns:
        List of Agent objects with initialized profiles.
    """
    agents = []

    # Assign agents to clusters as evenly as possible (e.g., 17/17/16 for 50 agents, 3 clusters)
    cluster_assignments = []
    base_size = n_agents // n_clusters
    remainder = n_agents % n_clusters
    for c in range(n_clusters):
        size = base_size + (1 if c < remainder else 0)
        cluster_assignments.extend([c] * size)

    # Shuffle so cluster membership isn't correlated with agent_id order
    rng.shuffle(cluster_assignments)

    for agent_id in range(n_agents):
        cluster_id = cluster_assignments[agent_id]
        centroid = CLUSTER_CENTROIDS[cluster_id]

        # Sample belief, political, interest vectors from Gaussian around centroid, clip to [0,1]
        belief = rng.normal(centroid["belief"], cluster_std)
        belief = np.clip(belief, 0.0, 1.0)

        political = rng.normal(centroid["political"], cluster_std)
        political = np.clip(political, 0.0, 1.0)

        interest = rng.normal(centroid["interest"], cluster_std)
        interest = np.clip(interest, 0.0, 1.0)

        # Strategic traits are uniform random — no cluster structure (individual variation)
        strategic = rng.uniform(0.0, 1.0, size=5)

        agents.append(Agent(
            agent_id=agent_id,
            belief_vector=belief,
            political_alignment=political,
            interests=interest,
            strategic_traits=strategic,
            cluster_id=cluster_id,
        ))

    return agents


def save_agents_db(agents: List[Agent], path: str) -> None:
    """
    Serialize agent profiles to a JSON file.

    NumPy arrays are converted to plain lists for JSON compatibility.
    This file serves as the canonical agent roster for the simulation.

    Args:
        agents: List of Agent objects to serialize.
        path:   Output file path (e.g., "exp1_1/agents_db.json").
    """
    records = []
    for a in agents:
        records.append({
            "agent_id": a.agent_id,
            "cluster_id": a.cluster_id,
            "cluster_label": CLUSTER_CENTROIDS[a.cluster_id]["label"],
            "belief_vector": a.belief_vector.tolist(),
            "political_alignment": a.political_alignment.tolist(),
            "interests": a.interests.tolist(),
            "strategic_traits": a.strategic_traits.tolist(),
        })

    with open(path, "w") as f:
        json.dump(records, f, indent=2)


def load_agents_db(path: str) -> List[Agent]:
    """
    Load agent profiles from a previously saved JSON database.

    Args:
        path: Path to agents_db.json.

    Returns:
        List of Agent objects reconstructed from JSON.
    """
    with open(path, "r") as f:
        records = json.load(f)

    agents = []
    for r in records:
        agents.append(Agent(
            agent_id=r["agent_id"],
            belief_vector=np.array(r["belief_vector"]),
            political_alignment=np.array(r["political_alignment"]),
            interests=np.array(r["interests"]),
            strategic_traits=np.array(r["strategic_traits"]),
            cluster_id=r["cluster_id"],
        ))

    return agents
