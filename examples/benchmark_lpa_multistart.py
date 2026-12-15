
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
RESTART_COUNTS = (5, 10, 20)
SIZES = (600, 1000)


def create_graph(n, graph_seed):
    sizes = [n // 2, n - n // 2]

    nx_graph = nx.random_partition_graph(
        sizes,
        p_in=0.10,
        p_out=0.01,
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
        "communities": communities,
        "q": q,
        "iterations": info["iterations"],
        "converged": info["converged"],
        "time": elapsed,
    }


def run_multistart(algorithm, graph, seeds, restart_count):
    best = None
    total_time = 0.0
    total_iterations = 0

    for seed in seeds[:restart_count]:
        result = run_once(algorithm, graph, seed)

        total_time += result["time"]
        total_iterations += result["iterations"]

        if best is None or result["q"] > best["q"]:
            best = result

    return {
        "q": best["q"],
        "communities": len(best["communities"]),
        "best_iterations": best["iterations"],
        "mean_iterations": total_iterations / restart_count,
        "time": total_time,
        "converged": best["converged"],
    }


def print_result(name, result):
    print(
        f"{name:<22}"
        f"{result['q']:>10.5f}"
        f"{result['communities']:>12}"
        f"{result['best_iterations']:>12}"
        f"{result['time']:>13.2f}"
    )


def main():
    for n in SIZES:
        print("\n" + "=" * 85)
        print(f"MULTI-START LPA: {n} nodes")
        print("=" * 85)

        aggregate = {}

        for graph_seed in GRAPH_SEEDS:
            graph = create_graph(n, graph_seed)

            print(
                f"\nGraph seed={graph_seed}, "
                f"edges={graph.number_of_edges()}"
            )

            print(
                f"{'Method':<22}"
                f"{'Q':>10}"
                f"{'Communities':>12}"
                f"{'Iterations':>12}"
                f"{'Time ms':>13}"
            )
            print("-" * 75)

            methods = [
                ("Async single", label_propagation, 1),
                ("Sync single", label_propagation_synchronous, 1),
            ]

            methods.extend(
                (
                    f"Async multi {count}",
                    label_propagation,
                    count,
                )
                for count in RESTART_COUNTS
            )

            for name, algorithm, count in methods:
                result = run_multistart(
                    algorithm,
                    graph,
                    LPA_SEEDS,
                    count,
                )

                print_result(name, result)

                aggregate.setdefault(name, []).append(result)

        print("\n" + "-" * 85)
        print("AGGREGATED RESULTS")
        print("-" * 85)

        for name, results in aggregate.items():
            print(
                f"{name:<22}"
                f"Q={statistics.mean(r['q'] for r in results):.5f}  "
                f"Time={statistics.mean(r['time'] for r in results):.2f} ms  "
                f"Communities={statistics.mean(r['communities'] for r in results):.2f}"
            )


if __name__ == "__main__":
    main()
