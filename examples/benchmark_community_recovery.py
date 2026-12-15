
from collections import Counter
from math import comb
from time import perf_counter
import statistics

import networkx as nx

from graph_analysis.graph_toolkit import GraphToolkit
from graph_analysis.algorithms.label_propagation import label_propagation
from graph_analysis.algorithms.label_propagation_variants import (
    label_propagation_synchronous,
)
from graph_analysis.algorithms.community import louvain_communities


GRAPH_SEEDS = range(5)
LPA_SEEDS = range(20)

SIZES = (600, 1000)

CONFIGS = {
    "Easy": (0.10, 0.01),
    "Medium": (0.06, 0.02),
    "Hard": (0.04, 0.025),
}


def adjusted_rand_index(true_labels, predicted_labels):
    contingency = Counter(zip(true_labels, predicted_labels))

    true_counts = Counter(true_labels)
    predicted_counts = Counter(predicted_labels)

    n = len(true_labels)

    if n < 2:
        return 1.0

    sum_cells = sum(comb(v, 2) for v in contingency.values())
    sum_true = sum(comb(v, 2) for v in true_counts.values())
    sum_pred = sum(comb(v, 2) for v in predicted_counts.values())

    total = comb(n, 2)

    expected = sum_true * sum_pred / total
    maximum = 0.5 * (sum_true + sum_pred)

    if maximum == expected:
        return 1.0

    return (sum_cells - expected) / (maximum - expected)


def create_graph(n, graph_seed, p_in, p_out):
    sizes = [n // 2, n - n // 2]

    nx_graph = nx.random_partition_graph(
        sizes,
        p_in=p_in,
        p_out=p_out,
        seed=graph_seed,
    )

    graph = GraphToolkit()

    for node in nx_graph.nodes:
        graph.add_node(node)

    for u, v in nx_graph.edges:
        graph.add_edge(u, v)

    # The original planted partition.
    true_labels = [
        0 if node < n // 2 else 1
        for node in range(n)
    ]

    return graph, true_labels


def evaluate(algorithm, graph, true_labels, seed=None):
    start = perf_counter()

    if seed is None:
        communities = algorithm(graph)
    else:
        communities = algorithm(
            graph,
            seed=seed,
            max_iter=100,
        )

    elapsed = (perf_counter() - start) * 1000

    predicted_labels = [None] * len(true_labels)

    for community_id, community in enumerate(communities):
        for node in community:
            predicted_labels[node] = community_id

    q = nx.community.modularity(
        graph.graph,
        communities,
        weight="weight",
    )

    ari = adjusted_rand_index(
        true_labels,
        predicted_labels,
    )

    return {
        "q": q,
        "ari": ari,
        "count": len(communities),
        "time": elapsed,
    }


def async_multistart(graph, true_labels):
    runs = [
        evaluate(label_propagation, graph, true_labels, seed)
        for seed in LPA_SEEDS
    ]

    return max(runs, key=lambda result: result["q"])


def main():
    for n in SIZES:
        for config_name, (p_in, p_out) in CONFIGS.items():

            print("\n" + "=" * 95)
            print(
                f"{config_name}: {n} nodes, "
                f"p_in={p_in}, p_out={p_out}"
            )
            print("=" * 95)

            results = {
                "Async": [],
                "Sync": [],
                "Async multi 20": [],
                "Our Louvain": [],
                "NetworkX Louvain": [],
            }

            for graph_seed in GRAPH_SEEDS:
                graph, true_labels = create_graph(
                    n, graph_seed, p_in, p_out
                )

                results["Async"].append(
                    evaluate(
                        label_propagation,
                        graph,
                        true_labels,
                        seed=0,
                    )
                )

                results["Sync"].append(
                    evaluate(
                        label_propagation_synchronous,
                        graph,
                        true_labels,
                        seed=0,
                    )
                )

                results["Async multi 20"].append(
                    async_multistart(graph, true_labels)
                )

                results["Our Louvain"].append(
                    evaluate(
                        louvain_communities,
                        graph,
                        true_labels,
                    )
                )

                results["NetworkX Louvain"].append(
                    evaluate(
                        lambda g: nx.community.louvain_communities(
                            g.graph,
                            weight="weight",
                            seed=42,
                        ),
                        graph,
                        true_labels,
                    )
                )

            print(
                f"\n{'Method':<22}"
                f"{'Mean Q':>10}"
                f"{'Mean ARI':>12}"
                f"{'Communities':>13}"
                f"{'Time ms':>12}"
            )
            print("-" * 75)

            for name, runs in results.items():
                print(
                    f"{name:<22}"
                    f"{statistics.mean(r['q'] for r in runs):>10.5f}"
                    f"{statistics.mean(r['ari'] for r in runs):>12.5f}"
                    f"{statistics.mean(r['count'] for r in runs):>13.2f}"
                    f"{statistics.mean(r['time'] for r in runs):>12.2f}"
                )


if __name__ == "__main__":
    main()
