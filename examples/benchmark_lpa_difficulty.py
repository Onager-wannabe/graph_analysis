
import statistics
from time import perf_counter

import networkx as nx

from graph_analysis.graph_toolkit import GraphToolkit
from graph_analysis.algorithms.label_propagation import label_propagation
from graph_analysis.algorithms.label_propagation_variants import (
    label_propagation_synchronous,
)

GRAPH_SEEDS = range(5)
LPA_SEEDS = range(20)
RESTART_COUNTS = (1, 5, 10, 20)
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


def run_once(algorithm, graph, seed):
    start = perf_counter()

    communities, info = algorithm(
        graph,
        seed=seed,
        max_iter=100,
        return_info=True,
    )

    elapsed = (perf_counter() - start) * 1000

    q = nx.community.modularity(
        graph.graph,
        communities,
        weight="weight",
    )

    return {
        "q": q,
        "communities": communities,
        "count": len(communities),
        "collapsed": len(communities) == 1,
        "iterations": info["iterations"],
        "converged": info["converged"],
        "time": elapsed,
    }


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
                "async": [],
                "sync": [],
            }

            for graph_seed in GRAPH_SEEDS:
                graph = create_graph(
                    n, graph_seed, p_in, p_out
                )

                async_runs = [
                    run_once(label_propagation, graph, seed)
                    for seed in LPA_SEEDS
                ]

                sync_runs = [
                    run_once(
                        label_propagation_synchronous,
                        graph,
                        seed,
                    )
                    for seed in LPA_SEEDS
                ]

                results["async"].append(async_runs)
                results["sync"].append(sync_runs)

            print(
                f"\n{'Method':<18}"
                f"{'Mean Q':>10}"
                f"{'Mean time':>13}"
                f"{'Collapses':>12}"
                f"{'Best Q':>10}"
            )
            print("-" * 65)

            # Single asynchronous run, using seed 0.
            single_q = []
            single_time = []
            single_collapses = 0

            for runs in results["async"]:
                r = runs[0]
                single_q.append(r["q"])
                single_time.append(r["time"])
                single_collapses += r["collapsed"]

            print(
                f"{'Async single':<18}"
                f"{statistics.mean(single_q):>10.5f}"
                f"{statistics.mean(single_time):>13.2f}"
                f"{single_collapses:>12}"
                f"{statistics.mean(single_q):>10.5f}"
            )

            # Single synchronous run, using seed 0.
            sync_q = []
            sync_time = []
            sync_collapses = 0

            for runs in results["sync"]:
                r = runs[0]
                sync_q.append(r["q"])
                sync_time.append(r["time"])
                sync_collapses += r["collapsed"]

            print(
                f"{'Sync single':<18}"
                f"{statistics.mean(sync_q):>10.5f}"
                f"{statistics.mean(sync_time):>13.2f}"
                f"{sync_collapses:>12}"
                f"{statistics.mean(sync_q):>10.5f}"
            )

            # Async multi-start: choose best modularity.
            for k in RESTART_COUNTS[1:]:
                best_q = []
                total_time = []
                collapse_attempts = 0

                for runs in results["async"]:
                    subset = runs[:k]

                    best_q.append(
                        max(r["q"] for r in subset)
                    )

                    total_time.append(
                        sum(r["time"] for r in subset)
                    )

                    collapse_attempts += sum(
                        r["collapsed"] for r in subset
                    )

                print(
                    f"{'Async multi ' + str(k):<18}"
                    f"{statistics.mean(best_q):>10.5f}"
                    f"{statistics.mean(total_time):>13.2f}"
                    f"{collapse_attempts:>12}"
                    f"{statistics.mean(best_q):>10.5f}"
                )


if __name__ == "__main__":
    main()
