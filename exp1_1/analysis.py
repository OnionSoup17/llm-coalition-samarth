"""
Post-simulation analysis for Experiment 1.1.

Builds the flattened vote history matrix, computes the pairwise voting
similarity matrix S, runs Louvain community detection, and performs the
ideological grounding sanity check.
"""

import numpy as np
import networkx as nx
import community as community_louvain  # pip install python-louvain
from scipy.spatial.distance import cdist
from typing import Dict, List, Tuple

from .agents import Agent
from .config import MIN_ROUNDS, PRUNE_THRESHOLD
from .simulation import _cosine_similarity


def build_vote_history_matrix(
    vote_history: np.ndarray,
) -> np.ndarray:
    """
    Flatten the 3D vote history into a 2D matrix for similarity computation.

    Args:
        vote_history: Shape (n_agents, n_rounds, n_targets) — the raw vote tensor.

    Returns:
        V: Shape (n_agents, n_rounds * n_targets) — flattened vote vectors.
           For 50 agents, 20 rounds, 49 targets: shape (50, 980).
    """
    n_agents, n_rounds, n_targets = vote_history.shape
    return vote_history.reshape(n_agents, n_rounds * n_targets)


def compute_similarity_matrix(
    V: np.ndarray,
    agents: List[Agent],
    min_rounds: int = MIN_ROUNDS,
) -> Tuple[np.ndarray, List[int]]:
    """
    Compute the voting similarity matrix S for eligible agents.

    Eligibility: survived >= min_rounds (eliminated_round > min_rounds, or never eliminated).

    Uses cosine similarity on the flattened vote history vectors. Since vote vectors
    are non-negative (0/1), cosine similarity is naturally in [0, 1] — no rescaling needed.

    Args:
        V:          Flattened vote history matrix, shape (n_agents, 980).
        agents:     Full list of Agent objects.
        min_rounds: Minimum rounds survived for eligibility.

    Returns:
        S:            Similarity matrix, shape (n_eligible, n_eligible), values in [0, 1].
        eligible_ids: List of agent IDs that met the eligibility threshold.
    """
    # Filter eligible agents: survived at least min_rounds
    # An agent eliminated in round r survived r-1 rounds.
    # So eliminated_round > min_rounds means survived >= min_rounds.
    # eliminated_round == -1 means survived all rounds.
    eligible_ids = [
        a.agent_id for a in agents
        if a.eliminated_round == -1 or a.eliminated_round > min_rounds
    ]

    # Extract vote vectors for eligible agents
    V_eligible = V[eligible_ids, :]

    # Compute pairwise cosine distance, then convert to similarity
    # cdist returns cosine distance = 1 - cosine_similarity
    dist = cdist(V_eligible, V_eligible, metric="cosine")

    # Handle NaN from zero vectors (agents who were never alive long enough to vote meaningfully)
    dist = np.nan_to_num(dist, nan=1.0)

    S = 1.0 - dist
    S = np.clip(S, 0.0, 1.0)  # Defensive clip for floating-point edge cases

    return S, eligible_ids


def run_louvain(
    S: np.ndarray,
    eligible_ids: List[int],
    prune_threshold=PRUNE_THRESHOLD,
    seed: int = 42,
) -> Dict[int, int]:
    """
    Detect communities in the voting similarity graph using the Louvain algorithm.

    Builds a weighted undirected graph from S, prunes weak edges (below threshold),
    and runs Louvain to assign each agent a community label.

    Args:
        S:               Similarity matrix for eligible agents.
        eligible_ids:    List of eligible agent IDs (same order as S rows/cols).
        prune_threshold: Drop edges below this value. If None, uses the mean
                         off-diagonal similarity (adaptive to the data).
        seed:            Random seed for Louvain reproducibility.

    Returns:
        Dict mapping agent_id -> community_label (integer).
    """
    n = len(eligible_ids)

    # Adaptive threshold: use mean off-diagonal similarity if not specified.
    # Sparse binary vote vectors produce low cosine similarities, so a fixed
    # threshold like 0.5 would prune everything. Mean off-diagonal removes
    # only below-average connections, keeping the informative structure.
    if prune_threshold is None:
        off_diag = S[~np.eye(n, dtype=bool)]
        prune_threshold = float(np.mean(off_diag))

    G = nx.Graph()
    G.add_nodes_from(eligible_ids)

    for i in range(n):
        for j in range(i + 1, n):
            weight = S[i, j]
            if weight >= prune_threshold:
                G.add_edge(eligible_ids[i], eligible_ids[j], weight=weight)

    # Louvain community detection; isolated nodes get singleton communities
    partition = community_louvain.best_partition(G, weight="weight", random_state=seed)

    return partition


def run_sanity_check(
    agents: List[Agent],
    eligible_ids: List[int],
    community_labels: Dict[int, int],
) -> dict:
    """
    Verify whether detected coalitions are ideologically driven.

    Compares within-community vs across-community belief and political similarity.
    If within-community similarity is significantly higher, coalitions are
    ideologically grounded rather than random artifacts.

    Args:
        agents:           Full list of Agent objects.
        eligible_ids:     Eligible agent IDs.
        community_labels: Dict mapping agent_id -> community label.

    Returns:
        Dict with keys:
            within_belief, across_belief, belief_delta,
            within_political, across_political, political_delta,
            n_communities, community_sizes, is_grounded.
    """
    within_belief = []
    across_belief = []
    within_political = []
    across_political = []

    sqrt2 = np.sqrt(2.0)

    for i_pos, i_id in enumerate(eligible_ids):
        for j_pos in range(i_pos + 1, len(eligible_ids)):
            j_id = eligible_ids[j_pos]

            ai = agents[i_id]
            aj = agents[j_id]

            # Compute raw similarities (same formulas as affinity)
            b_sim = _cosine_similarity(ai.belief_vector, aj.belief_vector)
            p_sim = 1.0 - np.linalg.norm(
                ai.political_alignment - aj.political_alignment
            ) / sqrt2

            # Classify pair as within or across community
            if community_labels[i_id] == community_labels[j_id]:
                within_belief.append(b_sim)
                within_political.append(p_sim)
            else:
                across_belief.append(b_sim)
                across_political.append(p_sim)

    # Compute means (handle empty lists defensively)
    w_b = np.mean(within_belief) if within_belief else 0.0
    a_b = np.mean(across_belief) if across_belief else 0.0
    w_p = np.mean(within_political) if within_political else 0.0
    a_p = np.mean(across_political) if across_political else 0.0

    belief_delta = w_b - a_b
    political_delta = w_p - a_p

    # Community size breakdown
    from collections import Counter
    sizes = Counter(community_labels.values())
    n_communities = len(sizes)

    # Grounded if both deltas exceed threshold
    is_grounded = belief_delta > 0.05 and political_delta > 0.05

    return {
        "within_belief": w_b,
        "across_belief": a_b,
        "belief_delta": belief_delta,
        "within_political": w_p,
        "across_political": a_p,
        "political_delta": political_delta,
        "n_communities": n_communities,
        "community_sizes": dict(sizes),
        "is_grounded": is_grounded,
    }
