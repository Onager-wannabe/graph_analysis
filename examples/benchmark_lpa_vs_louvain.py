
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

    return graph


def evaluate(algorithm, graph, seed=None):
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

    q = nx.community.modularity(
        graph.graph,
        communities,
        weight="weight",
    )

    return {
        "q": q,
        "count": len(communities),
        "collapsed": len(communities) == 1,
        "time": elapsed,
    }


def async_multistart(graph, restart_count=20):
    start = perf_counter()

    runs = [
        evaluate(label_propagation, graph, seed)
        for seed in range(restart_count)
    ]

    best = max(runs, key=lambda result: result["q"])

    elapsed = (perf_counter() - start) * 1000

    return {
        "q": best["q"],
        "count": best["count"],
        "collapsed": sum(
            r["collapsed"] for r in runs
        ) / len(runs),
        "time": elapsed,
    }

def main():
    for n in SIZES:
        for config_name, (p_in, p_out) in CONFIGS.items():

            print("\n" + "=" * 90)
            print(
                f"{config_name}: {n} nodes, "
                f"p_in={p_in}, p_out={p_out}"
            )
            print("=" * 90)

            results = {
                "Async": [],
                "Sync": [],
                "Async multi 20": [],
                "Our Louvain": [],
                "NetworkX Louvain": [],
            }

            for graph_seed in GRAPH_SEEDS:
                graph = create_graph(
                    n, graph_seed, p_in, p_out
                )

                results["Async"].append(
                    evaluate(label_propagation, graph, seed=0)
                )

                results["Sync"].append(
                    evaluate(
                        label_propagation_synchronous,
                        graph,
                        seed=0,
                    )
                )

                results["Async multi 20"].append(
                    async_multistart(graph)
                )

                results["Our Louvain"].append(
                    evaluate(louvain_communities, graph)
                )

                results["NetworkX Louvain"].append(
                    evaluate(
                        lambda g: nx.community.louvain_communities(
                            g.graph,
                            weight="weight",
                            seed=42,
                        ),
                        graph,
                    )
                )

            print(
                f"\n{'Method':<22}"
                f"{'Mean Q':>10}"
                f"{'Time ms':>12}"
                f"{'Communities':>13}"
                f"{'Collapse %':>13}"
            )
            print("-" * 70)

            for name, runs in results.items():
                mean_q = statistics.mean(
                    r["q"] for r in runs
                )
                mean_time = statistics.mean(
                    r["time"] for r in runs
                )
                mean_count = statistics.mean(
                    r["count"] for r in runs
                )
                collapse_pct = 100 * statistics.mean(
                    r["collapsed"] for r in runs
                )

                print(
                    f"{name:<22}"
                    f"{mean_q:>10.5f}"
                    f"{mean_time:>12.2f}"
                    f"{mean_count:>13.2f}"
                    f"{collapse_pct:>12.1f}%"
                )


if __name__ == "__main__":
    main()
