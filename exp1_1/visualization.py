"""
Heatmap visualization for Experiment 1.1.

Plots the voting similarity matrix S with agents sorted by Louvain
community, including community color bars and boundary lines.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for file output
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from typing import Dict, List


def plot_heatmap(
    S: np.ndarray,
    eligible_ids: List[int],
    community_labels: Dict[int, int],
    output_path: str,
) -> None:
    """
    Plot the voting similarity heatmap, sorted by Louvain community.

    Dark blocks along the diagonal indicate groups of agents who voted
    similarly — the visual signature of coalitions.

    Args:
        S:                Similarity matrix (n_eligible x n_eligible).
        eligible_ids:     Agent IDs corresponding to S rows/columns.
        community_labels: Dict mapping agent_id -> community label.
        output_path:      File path to save the heatmap PNG.
    """
    # Sort agents by community label, then by agent_id within each community
    sorted_indices = sorted(
        range(len(eligible_ids)),
        key=lambda k: (community_labels[eligible_ids[k]], eligible_ids[k]),
    )
    S_sorted = S[np.ix_(sorted_indices, sorted_indices)]
    sorted_agent_ids = [eligible_ids[k] for k in sorted_indices]

    # Determine unique communities and assign colors
    unique_communities = sorted(set(community_labels.values()))
    n_communities = len(unique_communities)
    palette = sns.color_palette("tab10", n_communities)
    community_to_color = {c: palette[i] for i, c in enumerate(unique_communities)}

    # Build color list for sorted agents (used for color bars)
    agent_colors = [
        community_to_color[community_labels[aid]]
        for aid in sorted_agent_ids
    ]

    # Find community boundary positions (for drawing separator lines)
    boundaries = []
    for idx in range(1, len(sorted_agent_ids)):
        prev_comm = community_labels[sorted_agent_ids[idx - 1]]
        curr_comm = community_labels[sorted_agent_ids[idx]]
        if prev_comm != curr_comm:
            boundaries.append(idx)

    # Create figure with space for color bars
    fig = plt.figure(figsize=(13, 11))

    # Main heatmap axes with margins for color bars
    ax_heatmap = fig.add_axes([0.12, 0.08, 0.72, 0.72])  # [left, bottom, width, height]
    ax_top_bar = fig.add_axes([0.12, 0.81, 0.72, 0.02])  # Top color bar
    ax_left_bar = fig.add_axes([0.09, 0.08, 0.02, 0.72])  # Left color bar
    ax_cbar = fig.add_axes([0.86, 0.08, 0.02, 0.72])      # Colorbar

    # Draw the heatmap
    sns.heatmap(
        S_sorted,
        ax=ax_heatmap,
        cmap="YlOrRd",
        vmin=0.0,
        vmax=1.0,
        square=True,
        xticklabels=[f"A{aid}" for aid in sorted_agent_ids],
        yticklabels=[f"A{aid}" for aid in sorted_agent_ids],
        cbar_ax=ax_cbar,
        cbar_kws={"label": "Voting Similarity (Cosine)"},
    )
    ax_heatmap.set_xlabel("Agent ID")
    ax_heatmap.set_ylabel("Agent ID")
    ax_heatmap.tick_params(axis="both", labelsize=6)

    # Draw community boundary lines on the heatmap
    for b in boundaries:
        ax_heatmap.axhline(y=b, color="black", linewidth=1.5)
        ax_heatmap.axvline(x=b, color="black", linewidth=1.5)

    # Draw top community color bar
    n = len(sorted_agent_ids)
    for i, color in enumerate(agent_colors):
        ax_top_bar.add_patch(plt.Rectangle((i, 0), 1, 1, color=color))
    ax_top_bar.set_xlim(0, n)
    ax_top_bar.set_ylim(0, 1)
    ax_top_bar.axis("off")

    # Draw left community color bar
    for i, color in enumerate(agent_colors):
        # Draw from bottom to top to match heatmap y-axis (which is top-to-bottom)
        ax_left_bar.add_patch(plt.Rectangle((0, n - i - 1), 1, 1, color=color))
    ax_left_bar.set_xlim(0, 1)
    ax_left_bar.set_ylim(0, n)
    ax_left_bar.axis("off")

    # Add legend for communities
    legend_patches = [
        mpatches.Patch(
            color=community_to_color[c],
            label=f"Community {c} ({sum(1 for v in community_labels.values() if v == c)} agents)",
        )
        for c in unique_communities
    ]
    fig.legend(
        handles=legend_patches,
        loc="upper right",
        bbox_to_anchor=(0.99, 0.99),
        fontsize=8,
    )

    # Title
    fig.suptitle(
        "Experiment 1.1 — Voting Similarity Matrix (Louvain Communities)",
        fontsize=13,
        fontweight="bold",
        y=0.96,
    )

    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
