
from collections import defaultdict
import math
import random
from numbers import Real


def label_propagation_synchronous(
    graph,
    weight="weight",
    max_iter=100,
    seed=None,
    return_info=False,
):
    """Experimental synchronous Label Propagation."""

    if graph.is_directed():
        raise ValueError("Label Propagation requires an undirected graph")

    if isinstance(max_iter, bool) or not isinstance(max_iter, int):
        raise TypeError("max_iter must be an integer")

    if max_iter <= 0:
        raise ValueError("max_iter must be positive")

    nx_graph = graph.graph
    nodes = list(nx_graph.nodes())
    n = len(nodes)

    if n == 0:
        result = []
        info = {"iterations": 0, "converged": True}
        return (result, info) if return_info else result

    node_to_id = {node: i for i, node in enumerate(nodes)}
    adjacency = [[] for _ in range(n)]

    for u, v, data in nx_graph.edges(data=True):
        w = data.get(weight, 1.0)

        if isinstance(w, bool) or not isinstance(w, Real):
            raise TypeError("Edge weights must be numeric")

        if not math.isfinite(w) or w < 0:
            raise ValueError(
                "Edge weights must be finite and non-negative"
            )

        if u == v or w == 0.0:
            continue

        i = node_to_id[u]
        j = node_to_id[v]

        adjacency[i].append((j, float(w)))
        adjacency[j].append((i, float(w)))

    rng = random.Random(seed)

    # Every node initially has its own label.
    labels = list(range(n))
    converged = False
    iterations = 0

    for iteration in range(1, max_iter + 1):
        next_labels = labels.copy()

        # All votes use labels from the previous iteration.
        for node in range(n):
            label_weights = defaultdict(float)

            for neighbour, edge_weight in adjacency[node]:
                label_weights[labels[neighbour]] += edge_weight

            if not label_weights:
                continue

            max_weight = max(label_weights.values())

            candidates = [
                label
                for label, total in label_weights.items()
                if math.isclose(
                    total,
                    max_weight,
                    rel_tol=1e-12,
                    abs_tol=1e-15,
                )
            ]

            next_labels[node] = rng.choice(candidates)

        iterations = iteration

        if next_labels == labels:
            labels = next_labels
            converged = True
            break

        labels = next_labels

    communities_by_label = defaultdict(set)

    for node, label in zip(nodes, labels):
        communities_by_label[label].add(node)

    communities = list(communities_by_label.values())

    info = {
        "iterations": iterations,
        "converged": converged,
    }

    return (communities, info) if return_info else communities
