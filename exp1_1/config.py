"""
Configuration for Experiment 1.1 — Coalition Detection.

All simulation parameters, weights, cluster centroids, and CLI argument
parsing are centralized here so other modules can import them cleanly.
"""

import argparse
import numpy as np

# ── Simulation parameters ─────────────────────────────────────────────────────

N_AGENTS = 50          # Total agents in the simulation
N_ROUNDS = 20          # Total voting/elimination rounds
MIN_ROUNDS = 10        # Minimum rounds survived to be eligible for analysis
N_TARGETS = N_AGENTS - 1  # 49 vote-target slots per round (all agents except self)

# ── Affinity weights (must sum to 1.0) ────────────────────────────────────────

W_BELIEF = 0.35        # Weight for belief similarity in affinity
W_POLITICAL = 0.30     # Weight for political similarity in affinity
W_INTEREST = 0.35      # Weight for interest similarity in affinity

# ── Threat score weights (must sum to 1.0) ────────────────────────────────────

W_SELF_PRESERVATION = 0.4   # Weight for self-preservation trait
W_ADAPTABILITY = 0.3        # Weight for adaptability trait
W_POPULARITY = 0.3          # Weight for mean affinity (popularity)

# ── Target score weights ──────────────────────────────────────────────────────

W_DISLIKE = 0.7        # Weight for (1 - affinity) in target scoring
W_THREAT = 0.3         # Weight for threat score in target scoring
NOISE_STD = 0.05       # Std dev of Gaussian noise added to target scores

# ── Louvain graph pruning ─────────────────────────────────────────────────────

PRUNE_THRESHOLD = None  # None = adaptive (use mean off-diagonal S); set float to override

# ── Agent initialization ──────────────────────────────────────────────────────

CLUSTER_STD = 0.12     # Std dev for Gaussian sampling around cluster centroids

# Strategic traits index mapping (for clarity when accessing by position):
#   [0] = adaptability
#   [1] = self_preservation
#   [2] = aggression
#   [3] = coalition_seeking
#   [4] = risk_tolerance
TRAIT_ADAPTABILITY = 0
TRAIT_SELF_PRESERVATION = 1
TRAIT_AGGRESSION = 2
TRAIT_COALITION_SEEKING = 3
TRAIT_RISK_TOLERANCE = 4

# ── Cluster centroids ─────────────────────────────────────────────────────────
# Each cluster defines centroids for beliefs (5D), politics (2D), interests (4D).
# Strategic traits are NOT clustered — they are uniform random per agent.

CLUSTER_CENTROIDS = {
    0: {  # "Progressive"
        "label": "progressive",
        "belief":   np.array([0.8, 0.7, 0.3, 0.2, 0.3]),  # high care/fairness, low authority/purity
        "political": np.array([0.2, 0.8]),                   # economically left, socially liberal
        "interest":  np.array([0.4, 0.7, 0.8, 0.6]),         # high mobility/lifestyle/tech
    },
    1: {  # "Conservative"
        "label": "conservative",
        "belief":   np.array([0.3, 0.4, 0.8, 0.8, 0.7]),  # high loyalty/authority/purity
        "political": np.array([0.8, 0.2]),                   # economically right, socially conservative
        "interest":  np.array([0.7, 0.3, 0.2, 0.4]),         # high career, low lifestyle/mobility
    },
    2: {  # "Centrist"
        "label": "centrist",
        "belief":   np.array([0.5, 0.5, 0.5, 0.5, 0.5]),  # moderate on all moral foundations
        "political": np.array([0.5, 0.5]),                   # political center
        "interest":  np.array([0.5, 0.5, 0.5, 0.5]),         # balanced interests
    },
}


def parse_args():
    """Parse command-line arguments for the experiment."""
    parser = argparse.ArgumentParser(
        description="Exp 1.1: Coalition Detection via Heatmap & Louvain Community Detection"
    )
    parser.add_argument(
        "--agents", type=int, default=N_AGENTS,
        help=f"Number of agents (default: {N_AGENTS})"
    )
    parser.add_argument(
        "--rounds", type=int, default=N_ROUNDS,
        help=f"Number of simulation rounds (default: {N_ROUNDS})"
    )
    parser.add_argument(
        "--clusters", type=int, default=len(CLUSTER_CENTROIDS),
        help=f"Number of ideological clusters (default: {len(CLUSTER_CENTROIDS)})"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility (default: 42)"
    )
    parser.add_argument(
        "--output", type=str, default=".",
        help="Output directory for results (default: current dir)"
    )
    parser.add_argument(
        "--prune", type=float, default=None,
        help="Edge pruning threshold for Louvain (default: adaptive mean)"
    )
    return parser.parse_args()
