
import random
import statistics
import time

from graph_analysis import GraphToolkit
from graph_analysis.algorithms.pagerank import pagerank


def create_graph(n, p, directed, seed=42):
    rng = random.Random(seed)
    graph = GraphToolkit(directed=directed)

    for node in range(n):
        graph.add_node(node)

    if directed:
        for source in range(n):
            for target in range(n):
                if source != target and rng.random() < p:
                    graph.add_edge(source, target)
    else:
        for source in range(n):
            for target in range(source + 1, n):
                if rng.random() < p:
                    graph.add_edge(source, target)

    return graph


def profile(graph, alpha=0.85, max_iter=100, tol=1e-6):
    timings = {
        "adjacency": 0.0,
        "precompute": 0.0,
        "iteration": 0.0,
        "convergence": 0.0,
    }

    start_total = time.perf_counter()

    nodes = graph.nodes()
    n = len(nodes)

    if n == 0:
        return {}, timings

    # Build adjacency using NetworkX native structures.
    start = time.perf_counter()

    source_adjacency = (
        graph.graph.succ
        if graph.is_directed()
        else graph.graph.adj
    )

    adjacency = {
        node: list(source_adjacency[node])
        for node in nodes
    }

    timings["adjacency"] = time.perf_counter() - start

    # Precompute degrees and dangling nodes.
    start = time.perf_counter()

    out_degree = {
        node: len(adjacency[node])
        for node in nodes
    }

    dangling_nodes = [
        node for node in nodes
        if out_degree[node] == 0
    ]

    rank = {node: 1.0 / n for node in nodes}
    teleport = (1.0 - alpha) / n

    timings["precompute"] = time.perf_counter() - start

    for iteration in range(1, max_iter + 1):
        start = time.perf_counter()

        new_rank = {
            node: teleport
            for node in nodes
        }

        dangling_sum = sum(
            rank[node] for node in dangling_nodes
        )

        dangling_contribution = alpha * dangling_sum / n

        for node in nodes:
            new_rank[node] += dangling_contribution

        for source in nodes:
            degree = out_degree[source]

            if degree == 0:
                continue

            contribution = alpha * rank[source] / degree

            for target in adjacency[source]:
                new_rank[target] += contribution

        timings["iteration"] += time.perf_counter() - start

        start = time.perf_counter()

        error = sum(
            abs(new_rank[node] - rank[node])
            for node in nodes
        )

        timings["convergence"] += time.perf_counter() - start

        rank = new_rank

        if error < n * tol:
            break

    timings["total"] = time.perf_counter() - start_total
    timings["iterations"] = iteration

    return rank, timings


def median_profile(graph, repeats=7):
    results = [profile(graph) for _ in range(repeats)]

    keys = (
        "adjacency",
        "precompute",
        "iteration",
        "convergence",
        "total",
    )

    median = {
        key: statistics.median(
            result[1][key] for result in results
        )
        for key in keys
    }

    median["iterations"] = results[-1][1]["iterations"]

    return results[-1][0], median


def main():
    configurations = [
        (100, 0.01),
        (100, 0.05),
        (100, 0.20),
        (300, 0.01),
        (300, 0.05),
        (300, 0.20),
        (600, 0.01),
        (600, 0.05),
        (600, 0.20),
        (1000, 0.01),
        (1000, 0.05),
        (1000, 0.20),
    ]

    print(
        f"{'Graph':<8} {'N':>5} {'Edges':>7} {'Iter':>5} "
        f"{'Adj ms':>9} {'Pre ms':>9} "
        f"{'Iter ms':>10} {'Check ms':>10} {'Total ms':>10}"
    )
    print("-" * 100)

    for directed in (False, True):
        for n, p in configurations:
            graph = create_graph(n, p, directed)
            scores, result = median_profile(graph)

            reference = pagerank(graph)

            max_diff = max(
                (abs(scores[node] - reference[node])
                 for node in scores),
                default=0.0,
            )

            assert max_diff < 1e-10, max_diff

            print(
                f"{'Dir' if directed else 'Und':<8} "
                f"{n:>5} {graph.number_of_edges():>7} "
                f"{result['iterations']:>5} "
                f"{result['adjacency'] * 1000:>9.3f} "
                f"{result['precompute'] * 1000:>9.3f} "
                f"{result['iteration'] * 1000:>10.3f} "
                f"{result['convergence'] * 1000:>10.3f} "
                f"{result['total'] * 1000:>10.3f}"
            )


if __name__ == "__main__":
    main()
