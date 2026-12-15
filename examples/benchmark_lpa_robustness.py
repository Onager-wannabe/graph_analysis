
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


def evaluate(algorithm, graph):
    modularities = []
    community_counts = []
    iterations = []
    times = []
    non_converged = 0
    collapsed = 0

    for seed in LPA_SEEDS:
        start = perf_counter()

        communities, info = algorithm(
            graph,
            seed=seed,
            max_iter=100,
            return_info=True,
        )

        elapsed = (perf_counter() - start) * 1000

        q = nx.community.modularity(graph.graph, communities)

        modularities.append(q)
        community_counts.append(len(communities))
        iterations.append(info["iterations"])
        times.append(elapsed)

        non_converged += not info["converged"]
        collapsed += len(communities) == 1

    return {
        "q_mean": statistics.mean(modularities),
        "q_std": statistics.pstdev(modularities),
        "q_min": min(modularities),
        "communities": statistics.mean(community_counts),
        "iterations": statistics.mean(iterations),
        "time": statistics.mean(times),
        "non_converged": non_converged,
        "collapsed": collapsed,
        "runs": len(LPA_SEEDS),
    }


def print_result(name, result):
    print(f"\n{name}")
    print(
        f"  Q mean/std/min : "
        f"{result['q_mean']:.5f} / "
        f"{result['q_std']:.5f} / "
        f"{result['q_min']:.5f}"
    )
    print(
        f"  Communities    : {result['communities']:.2f}"
    )
    print(
        f"  Iterations     : {result['iterations']:.2f}"
    )
    print(
        f"  Time           : {result['time']:.3f} ms"
    )
    print(
        f"  Collapsed      : "
        f"{result['collapsed']}/{result['runs']}"
    )
    print(
        f"  Non-converged  : "
        f"{result['non_converged']}/{result['runs']}"
    )


def main():
    algorithms = (
        ("Asynchronous", label_propagation),
        ("Synchronous", label_propagation_synchronous),
    )

    for n in SIZES:
        print("\n" + "=" * 75)
        print(f"ROBUSTNESS TEST: {n} nodes")
        print("=" * 75)

        aggregate = {
            name: []
            for name, _ in algorithms
        }

        for graph_seed in GRAPH_SEEDS:
            graph = create_graph(n, graph_seed)

            print(
                f"\nGraph seed={graph_seed}, "
                f"edges={graph.number_of_edges()}"
            )

            for name, algorithm in algorithms:
                result = evaluate(algorithm, graph)
                aggregate[name].append(result)
                print_result(name, result)

        print("\n" + "-" * 75)
        print("AGGREGATED RESULTS")
        print("-" * 75)

        for name, results in aggregate.items():
            total_runs = sum(r["runs"] for r in results)
            total_collapsed = sum(
                r["collapsed"] for r in results
            )
            total_non_converged = sum(
                r["non_converged"] for r in results
            )

            print(f"\n{name}")
            print(
                f"  Mean Q             : "
                f"{statistics.mean(r['q_mean'] for r in results):.5f}"
            )
            print(
                f"  Mean Q std         : "
                f"{statistics.mean(r['q_std'] for r in results):.5f}"
            )
            print(
                f"  Mean time          : "
                f"{statistics.mean(r['time'] for r in results):.3f} ms"
            )
            print(
                f"  Collapsed          : "
                f"{total_collapsed}/{total_runs}"
            )
            print(
                f"  Non-converged      : "
                f"{total_non_converged}/{total_runs}"
            )


if __name__ == "__main__":
    main()
