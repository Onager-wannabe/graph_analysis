
from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Hashable

from graph_analysis.graph_toolkit import GraphToolkit


def label_propagation(
    graph: GraphToolkit,
    weight: str = "weight",
    max_iter: int = 100,
    seed: int | None = None,
    return_info: bool = False,
) -> list[set[Hashable]] | tuple[
    list[set[Hashable]], dict[str, int | bool]
]:
    """
    Detect communities using weighted Label Propagation.

    Parameters
    ----------
    graph:
        Undirected GraphToolkit graph.
    weight:
        Edge attribute containing the weight. Missing attributes default to 1.0.
    max_iter:
        Maximum number of complete update sweeps.
    seed:
        Random seed for reproducible node ordering and tie-breaking.
    return_info:
        If True, also return iteration count and convergence status.

    Returns
    -------
    list[set[Hashable]]
        Communities containing the original graph nodes.
    """
    if graph.is_directed():
        raise ValueError("Label Propagation requires an undirected graph.")

    if (
        not isinstance(max_iter, int)
        or isinstance(max_iter, bool)
        or max_iter <= 0
    ):
        raise ValueError("max_iter must be a positive integer.")

    nx_graph = graph.graph
    nodes = list(nx_graph.nodes())

    if not nodes:
        if return_info:
            return [], {"iterations": 0, "converged": True}
        return []

    rng = random.Random(seed)

    # Every node initially belongs to its own community.
    labels = {node: index for index, node in enumerate(nodes)}

    # Build weighted adjacency lists.
    adjacency: dict[
        Hashable, list[tuple[Hashable, float]]
    ] = {node: [] for node in nodes}

    for u, v, data in nx_graph.edges(data=True):
        edge_weight = data.get(weight, 1.0)

        if not isinstance(edge_weight, (int, float)):
            raise ValueError(
                f"Edge weight must be numeric: {u!r} - {v!r}"
            )

        if not math.isfinite(edge_weight) or edge_weight < 0:
            raise ValueError(
                f"Edge weights must be finite and non-negative: "
                f"{u!r} - {v!r}"
            )

        # Self-loops do not participate in label voting.
        if u == v:
            continue

        adjacency[u].append((v, float(edge_weight)))
        adjacency[v].append((u, float(edge_weight)))

    converged = False
    iterations = 0

    # Asynchronous updates.
    for iteration in range(max_iter):
        changed = False
        order = nodes.copy()
        rng.shuffle(order)

        for node in order:
            neighbours = adjacency[node]

            if not neighbours:
                continue

            label_weights: dict[int, float] = defaultdict(float)

            for neighbour, edge_weight in neighbours:
                if edge_weight > 0.0:
                    label_weights[labels[neighbour]] += edge_weight

            if not label_weights:
                continue

            maximum = max(label_weights.values())

            # Random tie-breaking.
            candidates = [
                label
                for label, total_weight in label_weights.items()
                if math.isclose(
                    total_weight,
                    maximum,
                    rel_tol=1e-12,
                    abs_tol=1e-12,
                )
            ]

            new_label = rng.choice(candidates)

            if labels[node] != new_label:
                labels[node] = new_label
                changed = True

        iterations = iteration + 1

        if not changed:
            converged = True
            break

    # Build communities.
    communities: dict[int, set[Hashable]] = defaultdict(set)

    for node, label in labels.items():
        communities[label].add(node)

    result = list(communities.values())

    if return_info:
        return result, {
            "iterations": iterations,
            "converged": converged,
        }

    return result
