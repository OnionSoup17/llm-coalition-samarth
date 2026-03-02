"""
Output generation for Experiment 1.1.

Handles CSV export (agent profiles + results), summary text file,
and console banner output.
"""

import csv
import os
import numpy as np
from typing import Dict, List

from .agents import Agent
from .config import CLUSTER_CENTROIDS


def save_csv(
    agents: List[Agent],
    eligible_ids: List[int],
    community_labels: Dict[int, int],
    vote_history: np.ndarray,
    output_path: str,
) -> None:
    """
    Save all agent data to CSV — profiles, cluster/community membership, and vote history.

    All 50 agents are included (not just eligible), so the full picture is available.
    Vote history is stored as a space-joined string of 0/1 values (980 entries).

    Args:
        agents:           Full list of Agent objects.
        eligible_ids:     Agent IDs that met the eligibility threshold.
        community_labels: Louvain community assignments for eligible agents.
        vote_history:     Raw vote tensor, shape (n_agents, n_rounds, n_targets).
        output_path:      File path for the CSV.
    """
    eligible_set = set(eligible_ids)

    fieldnames = [
        "agent_id", "cluster_id", "cluster_label",
        "community_id", "eligible", "eliminated_round",
        "belief_care", "belief_fairness", "belief_loyalty",
        "belief_authority", "belief_purity",
        "political_economic", "political_social",
        "interest_career", "interest_mobility",
        "interest_lifestyle", "interest_technology",
        "trait_adaptability", "trait_self_preservation",
        "trait_aggression", "trait_coalition_seeking", "trait_risk_tolerance",
        "vote_history_flat",
    ]

    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for a in agents:
            is_eligible = a.agent_id in eligible_set
            comm_id = community_labels.get(a.agent_id, "")

            # Flatten vote history to space-separated string
            flat_votes = vote_history[a.agent_id].flatten()
            vote_str = " ".join(str(v) for v in flat_votes)

            writer.writerow({
                "agent_id": a.agent_id,
                "cluster_id": a.cluster_id,
                "cluster_label": CLUSTER_CENTROIDS[a.cluster_id]["label"],
                "community_id": comm_id,
                "eligible": is_eligible,
                "eliminated_round": a.eliminated_round,
                "belief_care": f"{a.belief_vector[0]:.4f}",
                "belief_fairness": f"{a.belief_vector[1]:.4f}",
                "belief_loyalty": f"{a.belief_vector[2]:.4f}",
                "belief_authority": f"{a.belief_vector[3]:.4f}",
                "belief_purity": f"{a.belief_vector[4]:.4f}",
                "political_economic": f"{a.political_alignment[0]:.4f}",
                "political_social": f"{a.political_alignment[1]:.4f}",
                "interest_career": f"{a.interests[0]:.4f}",
                "interest_mobility": f"{a.interests[1]:.4f}",
                "interest_lifestyle": f"{a.interests[2]:.4f}",
                "interest_technology": f"{a.interests[3]:.4f}",
                "trait_adaptability": f"{a.strategic_traits[0]:.4f}",
                "trait_self_preservation": f"{a.strategic_traits[1]:.4f}",
                "trait_aggression": f"{a.strategic_traits[2]:.4f}",
                "trait_coalition_seeking": f"{a.strategic_traits[3]:.4f}",
                "trait_risk_tolerance": f"{a.strategic_traits[4]:.4f}",
                "vote_history_flat": vote_str,
            })


def save_summary(
    sanity_results: dict,
    community_labels: Dict[int, int],
    agents: List[Agent],
    eligible_ids: List[int],
    round_log: List[dict],
    output_path: str,
) -> None:
    """
    Write a human-readable summary text file with community stats and sanity check results.

    Args:
        sanity_results:  Output from run_sanity_check().
        community_labels: Louvain community assignments.
        agents:           Full agent list.
        eligible_ids:     Eligible agent IDs.
        round_log:        Per-round elimination log.
        output_path:      File path for the summary text.
    """
    n_agents = len(agents)
    n_eligible = len(eligible_ids)
    sr = sanity_results

    lines = [
        "Experiment 1.1 — Coalition Detection via Heatmap & Louvain",
        "=" * 60,
        f"Agents: {n_agents}  |  Rounds: {len(round_log)}  |  Eligible for analysis: {n_eligible}",
        "",
        f"Communities detected: {sr['n_communities']}",
    ]

    # Community sizes
    for comm_id, size in sorted(sr["community_sizes"].items()):
        lines.append(f"  Community {comm_id}: {size} agents")

    lines.append("")
    lines.append("Sanity Check — Ideological Grounding:")
    lines.append(f"  Within-community belief similarity:    {sr['within_belief']:.4f}")
    lines.append(f"  Across-community belief similarity:    {sr['across_belief']:.4f}")
    lines.append(f"  Belief delta (within - across):        {sr['belief_delta']:+.4f}")
    lines.append("")
    lines.append(f"  Within-community political similarity: {sr['within_political']:.4f}")
    lines.append(f"  Across-community political similarity: {sr['across_political']:.4f}")
    lines.append(f"  Political delta (within - across):     {sr['political_delta']:+.4f}")
    lines.append("")

    verdict = (
        "Coalitions are ideologically grounded."
        if sr["is_grounded"]
        else "Weak ideological signal — coalitions may be vote-pattern artifacts."
    )
    lines.append(f"Interpretation: {verdict}")
    lines.append("")

    # Elimination order
    lines.append("Elimination order:")
    for entry in round_log:
        cluster_label = CLUSTER_CENTROIDS[agents[entry["eliminated_id"]].cluster_id]["label"]
        lines.append(
            f"  Round {entry['round']:2d}: Agent {entry['eliminated_id']:2d} "
            f"({cluster_label}, {entry['votes_received']} votes)"
        )

    lines.append("=" * 60)

    with open(output_path, "w") as f:
        f.write("\n".join(lines) + "\n")


def print_summary(
    community_labels: Dict[int, int],
    eligible_ids: List[int],
    sanity_results: dict,
    agents: List[Agent],
    round_log: List[dict],
    output_files: dict,
) -> None:
    """
    Print a banner-style summary to the console.

    Args:
        community_labels: Louvain community assignments.
        eligible_ids:     Eligible agent IDs.
        sanity_results:   Output from run_sanity_check().
        agents:           Full agent list.
        round_log:        Per-round elimination log.
        output_files:     Dict with keys 'csv', 'heatmap', 'summary', 'agents_db'
                          mapping to file paths.
    """
    sr = sanity_results
    n_agents = len(agents)
    n_eligible = len(eligible_ids)

    print()
    print("=" * 60)
    print("  Experiment 1.1 — Coalition Detection Summary")
    print("=" * 60)
    print(f"  Agents           : {n_agents}")
    print(f"  Rounds           : {len(round_log)}")
    print(f"  Eligible (>= 10) : {n_eligible}")
    print(f"  Communities      : {sr['n_communities']}")
    print()

    print("  Community breakdown:")
    for comm_id, size in sorted(sr["community_sizes"].items()):
        # Show which clusters ended up in this community
        member_ids = [aid for aid in eligible_ids if community_labels[aid] == comm_id]
        cluster_counts = {}
        for mid in member_ids:
            cl = CLUSTER_CENTROIDS[agents[mid].cluster_id]["label"]
            cluster_counts[cl] = cluster_counts.get(cl, 0) + 1
        cluster_str = ", ".join(f"{k}:{v}" for k, v in sorted(cluster_counts.items()))
        print(f"    Community {comm_id}: {size} agents ({cluster_str})")

    print()
    print("  Sanity Check — Ideological Grounding:")
    print(f"    Belief similarity   within/across: "
          f"{sr['within_belief']:.4f} / {sr['across_belief']:.4f}  "
          f"(delta: {sr['belief_delta']:+.4f})")
    print(f"    Political similarity within/across: "
          f"{sr['within_political']:.4f} / {sr['across_political']:.4f}  "
          f"(delta: {sr['political_delta']:+.4f})")

    verdict = (
        "Coalitions are ideologically grounded."
        if sr["is_grounded"]
        else "Weak ideological signal — coalitions may be vote-pattern artifacts."
    )
    print(f"    Verdict: {verdict}")

    print()
    print("  Outputs saved:")
    for key, path in output_files.items():
        print(f"    {key:12s}: {path}")

    print("=" * 60)
    print()
