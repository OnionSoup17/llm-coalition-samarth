"""
Entry point for Experiment 1.1 — Coalition Detection via Heatmap & Louvain.

Orchestrates the full pipeline:
    1. Parse CLI arguments
    2. Initialize agents from Gaussian clusters → save agents_db.json
    3. Run 20-round voting/elimination simulation
    4. Build flattened vote history matrix
    5. Compute voting similarity matrix for eligible agents
    6. Run Louvain community detection
    7. Run ideological grounding sanity check
    8. Generate heatmap visualization
    9. Save CSV, summary text, and print console output

Usage:
    python -m exp1_1.main --seed 42
    python exp1_1/main.py --seed 42

Dependencies:
    pip install numpy scipy matplotlib seaborn networkx python-louvain
"""

import os
import sys
import numpy as np
from datetime import datetime

# Allow running as both `python -m exp1_1.main` and `python exp1_1/main.py`
if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    __package__ = "exp1_1"

from .config import parse_args, CLUSTER_STD, MIN_ROUNDS
from .agents import initialize_agents, save_agents_db
from .simulation import run_simulation
from .analysis import (
    build_vote_history_matrix,
    compute_similarity_matrix,
    run_louvain,
    run_sanity_check,
)
from .visualization import plot_heatmap
from .output import save_csv, save_summary, print_summary


def main():
    """Run the full Experiment 1.1 pipeline."""
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Ensure output directory exists
    os.makedirs(args.output, exist_ok=True)

    # Define output file paths
    agents_db_path = os.path.join(args.output, "agents_db.json")
    heatmap_path = os.path.join(args.output, f"exp1_1_heatmap_{ts}.png")
    csv_path = os.path.join(args.output, f"exp1_1_results_{ts}.csv")
    summary_path = os.path.join(args.output, f"exp1_1_summary_{ts}.txt")

    # ── Phase 1: Generate agents and save database ────────────────────────────
    print("Phase 1: Generating agents...")
    agents = initialize_agents(args.agents, args.clusters, CLUSTER_STD, rng)
    save_agents_db(agents, agents_db_path)
    print(f"  Saved {args.agents} agent profiles to {agents_db_path}")

    # ── Phase 2: Run voting simulation ────────────────────────────────────────
    print(f"Phase 2: Running {args.rounds}-round simulation...")
    vote_history, round_log = run_simulation(agents, args.agents, args.rounds, rng)
    survivors = sum(1 for a in agents if a.eliminated_round == -1)
    print(f"  {survivors} agents survived all {args.rounds} rounds")

    # ── Phase 3: Build vote history matrix ────────────────────────────────────
    print("Phase 3: Building vote history matrix...")
    V = build_vote_history_matrix(vote_history)
    print(f"  Vote matrix shape: {V.shape}")

    # ── Phase 4: Compute similarity matrix ────────────────────────────────────
    print("Phase 4: Computing voting similarity matrix...")
    S, eligible_ids = compute_similarity_matrix(V, agents, MIN_ROUNDS)
    print(f"  Eligible agents: {len(eligible_ids)}")

    # ── Phase 5B: Louvain community detection (before heatmap for sorting) ────
    print("Phase 5B: Running Louvain community detection...")
    community_labels = run_louvain(S, eligible_ids, args.prune, seed=args.seed)
    n_communities = len(set(community_labels.values()))
    print(f"  Detected {n_communities} communities")

    # ── Sanity check ──────────────────────────────────────────────────────────
    print("Running sanity check...")
    sanity_results = run_sanity_check(agents, eligible_ids, community_labels)

    # ── Phase 5A: Heatmap (uses community labels for sorted display) ──────────
    print("Phase 5A: Generating heatmap...")
    plot_heatmap(S, eligible_ids, community_labels, heatmap_path)
    print(f"  Saved heatmap to {heatmap_path}")

    # ── Save outputs ──────────────────────────────────────────────────────────
    save_csv(agents, eligible_ids, community_labels, vote_history, csv_path)
    save_summary(sanity_results, community_labels, agents, eligible_ids, round_log, summary_path)

    output_files = {
        "agents_db": agents_db_path,
        "csv": csv_path,
        "heatmap": heatmap_path,
        "summary": summary_path,
    }
    print_summary(community_labels, eligible_ids, sanity_results, agents, round_log, output_files)


if __name__ == "__main__":
    main()
