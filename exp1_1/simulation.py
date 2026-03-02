"""
Voting simulation engine for Experiment 1.1.

Runs the 20-round elimination game: each round computes affinity between
surviving agents, scores threats, computes target scores, casts votes,
and eliminates the agent with the most votes.
"""

import numpy as np
from collections import Counter
from typing import Dict, List, Tuple

from .agents import Agent
from .config import (
    N_ROUNDS, N_TARGETS,
    W_BELIEF, W_POLITICAL, W_INTEREST,
    W_SELF_PRESERVATION, W_ADAPTABILITY, W_POPULARITY,
    W_DISLIKE, W_THREAT, NOISE_STD,
    TRAIT_ADAPTABILITY, TRAIT_SELF_PRESERVATION,
)


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """
    Compute cosine similarity between two vectors.

    For non-negative vectors (all components >= 0), the result is
    naturally in [0, 1], so no rescaling is needed.

    Returns 0.0 if either vector has zero magnitude (defensive guard).
    """
    dot = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def compute_affinity_matrix(
    agents: List[Agent],
    alive_ids: List[int],
) -> np.ndarray:
    """
    Compute pairwise affinity between all alive agents.

    affinity(i,j) = 0.35 * belief_sim + 0.30 * political_sim + 0.35 * interest_sim

    Where:
        belief_sim    = cosine(belief_i, belief_j)          — raw, no rescaling
        political_sim = 1 - ||p_i - p_j|| / sqrt(2)        — L2 normalized by max distance
        interest_sim  = cosine(interest_i, interest_j)      — raw, no rescaling

    Args:
        agents:    Full list of all agents (indexed by agent_id).
        alive_ids: IDs of agents still alive this round.

    Returns:
        Affinity matrix of shape (n_alive, n_alive), values in ~[0, 1].
        Index positions correspond to alive_ids order.
    """
    n = len(alive_ids)
    affinity = np.zeros((n, n))
    sqrt2 = np.sqrt(2.0)

    for i_idx in range(n):
        ai = agents[alive_ids[i_idx]]
        affinity[i_idx, i_idx] = 1.0  # Self-affinity is 1.0

        for j_idx in range(i_idx + 1, n):
            aj = agents[alive_ids[j_idx]]

            belief_sim = _cosine_similarity(ai.belief_vector, aj.belief_vector)
            political_sim = 1.0 - np.linalg.norm(
                ai.political_alignment - aj.political_alignment
            ) / sqrt2
            interest_sim = _cosine_similarity(ai.interests, aj.interests)

            aff = (W_BELIEF * belief_sim
                   + W_POLITICAL * political_sim
                   + W_INTEREST * interest_sim)

            affinity[i_idx, j_idx] = aff
            affinity[j_idx, i_idx] = aff  # Symmetric

    return affinity


def compute_threat_scores(
    agents: List[Agent],
    alive_ids: List[int],
    affinity_matrix: np.ndarray,
) -> np.ndarray:
    """
    Compute threat score for each alive agent.

    threat(j) = 0.4 * self_preservation(j)
              + 0.3 * adaptability(j)
              + 0.3 * popularity(j)

    Where popularity(j) = mean affinity of all alive agents toward j.

    Args:
        agents:          Full agent list.
        alive_ids:       Currently alive agent IDs.
        affinity_matrix: Affinity matrix (n_alive x n_alive) from this round.

    Returns:
        1D array of threat scores, one per alive agent (same order as alive_ids).
    """
    n = len(alive_ids)
    threat = np.zeros(n)

    for j_idx in range(n):
        aj = agents[alive_ids[j_idx]]

        # Popularity = mean affinity from all alive agents toward j
        popularity = np.mean(affinity_matrix[:, j_idx])

        threat[j_idx] = (
            W_SELF_PRESERVATION * aj.strategic_traits[TRAIT_SELF_PRESERVATION]
            + W_ADAPTABILITY * aj.strategic_traits[TRAIT_ADAPTABILITY]
            + W_POPULARITY * popularity
        )

    return threat


def _target_slot(voter_id: int, target_id: int) -> int:
    """
    Map a (voter, target) pair to a fixed slot index in the 49-slot vote vector.

    The mapping is permanent and independent of who is alive:
        slot = target_id if target_id < voter_id else target_id - 1

    This ensures agent j always occupies the same slot from agent i's perspective,
    regardless of which agents have been eliminated.

    Args:
        voter_id:  The voting agent's permanent ID.
        target_id: The target agent's permanent ID (must differ from voter_id).

    Returns:
        Integer slot index in [0, 48].
    """
    if target_id < voter_id:
        return target_id
    else:
        return target_id - 1


def compute_votes(
    agents: List[Agent],
    alive_ids: List[int],
    affinity_matrix: np.ndarray,
    threat_scores: np.ndarray,
    rng: np.random.Generator,
) -> Dict[int, int]:
    """
    Each alive agent casts one vote against the agent with the highest target score.

    target_score(i → j) = 0.7 * (1 - affinity(i,j))
                        + 0.3 * threat(j)
                        + noise,  noise ~ N(0, 0.05)

    Agent i votes for argmax_j(target_score), where j ≠ i.

    Args:
        agents:          Full agent list.
        alive_ids:       Currently alive agent IDs.
        affinity_matrix: Affinity matrix for this round.
        threat_scores:   Threat scores for this round.
        rng:             Random generator for noise.

    Returns:
        Dict mapping voter_id -> target_id (the agent they voted to eliminate).
    """
    n = len(alive_ids)
    votes = {}

    for i_idx in range(n):
        voter_id = alive_ids[i_idx]
        best_score = -np.inf
        best_target = -1

        for j_idx in range(n):
            if j_idx == i_idx:
                continue  # Can't vote for yourself

            target_id = alive_ids[j_idx]
            noise = rng.normal(0.0, NOISE_STD)

            score = (W_DISLIKE * (1.0 - affinity_matrix[i_idx, j_idx])
                     + W_THREAT * threat_scores[j_idx]
                     + noise)

            if score > best_score:
                best_score = score
                best_target = target_id

        votes[voter_id] = best_target

    return votes


def eliminate_agent(
    votes: Dict[int, int],
    alive_ids: List[int],
    rng: np.random.Generator,
) -> int:
    """
    Eliminate the agent with the most votes. Ties broken randomly.

    Args:
        votes:     Dict mapping voter_id -> target_id.
        alive_ids: Currently alive agent IDs (will be modified in-place).
        rng:       Random generator for tie-breaking.

    Returns:
        The agent_id of the eliminated agent.
    """
    tally = Counter(votes.values())
    max_votes = max(tally.values())
    candidates = [aid for aid, count in tally.items() if count == max_votes]

    # Random tie-break
    eliminated = int(rng.choice(candidates))
    alive_ids.remove(eliminated)

    return eliminated


def run_simulation(
    agents: List[Agent],
    n_agents: int,
    n_rounds: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, List[dict]]:
    """
    Run the full N-round elimination simulation.

    Args:
        agents:   List of all Agent objects.
        n_agents: Total agent count.
        n_rounds: Number of rounds to simulate.
        rng:      Random generator.

    Returns:
        vote_history: np.ndarray of shape (n_agents, n_rounds, n_agents-1).
                      vote_history[i, r, t] = 1 if agent i voted against target slot t
                      in round r, else 0. Zero-padded for rounds after elimination.
        round_log:    List of dicts, one per round, with keys:
                      round (1-indexed), eliminated_id, votes_received, tally.
    """
    n_targets = n_agents - 1
    vote_history = np.zeros((n_agents, n_rounds, n_targets), dtype=np.int8)
    round_log = []
    alive_ids = list(range(n_agents))

    for round_num in range(n_rounds):
        # Step 1: Compute affinity between alive agents
        affinity = compute_affinity_matrix(agents, alive_ids)

        # Step 2: Compute threat scores
        threat = compute_threat_scores(agents, alive_ids, affinity)

        # Step 3: Cast votes
        votes = compute_votes(agents, alive_ids, affinity, threat, rng)

        # Record votes in history using permanent target slot indexing
        for voter_id, target_id in votes.items():
            slot = _target_slot(voter_id, target_id)
            vote_history[voter_id, round_num, slot] = 1

        # Step 4: Eliminate agent with most votes
        tally = Counter(votes.values())
        eliminated_id = eliminate_agent(votes, alive_ids, rng)

        # Mark elimination round (1-indexed)
        agents[eliminated_id].eliminated_round = round_num + 1

        round_log.append({
            "round": round_num + 1,
            "eliminated_id": eliminated_id,
            "votes_received": tally[eliminated_id],
            "tally": dict(tally),
        })

    return vote_history, round_log
