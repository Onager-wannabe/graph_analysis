
import random
import statistics
import time

from graph_analysis import GraphToolkit
from graph_analysis.algorithms.pagerank import pagerank


def create_graph(n, p, directed, seed=42):
    """Create a reproducible random graph."""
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


def profile_pagerank(graph, alpha=0.85, max_iter=100, tol=1e-6):
    """Profile the individual phases of PageRank."""

    timings = {
        "adjacency": 0.0,
        "initialisation": 0.0,
        "iteration": 0.0,
        "convergence": 0.0,
    }

    # Phase 1: Build adjacency lists.
    start = time.perf_counter()

    nodes = graph.nodes()
    n = len(nodes)

    adjacency = {node: [] for node in nodes}

    for source, target, _ in graph.edges():
        adjacency[source].append(target)

        if not graph.is_directed() and source != target:
            adjacency[target].append(source)

    timings["adjacency"] = time.perf_counter() - start

    if n == 0:
        return {}, {
            **timings,
            "iterations": 0,
            "total": sum(timings.values()),
        }

    # Phase 2: Initialise PageRank.
    start = time.perf_counter()

    rank = {node: 1.0 / n for node in nodes}
    teleport = (1.0 - alpha) / n

    timings["initialisation"] = time.perf_counter() - start

    # Phase 3: Power iteration.
    for iteration in range(1, max_iter + 1):

        start = time.perf_counter()

        new_rank = {
            node: teleport
            for node in nodes
        }

        dangling_sum = sum(
            rank[node]
            for node in nodes
            if not adjacency[node]
        )

        dangling_contribution = alpha * dangling_sum / n

        for node in nodes:
            new_rank[node] += dangling_contribution

        for source in nodes:
            neighbours = adjacency[source]

            if not neighbours:
                continue

            contribution = (
                alpha * rank[source] / len(neighbours)
            )

            for target in neighbours:
                new_rank[target] += contribution

        timings["iteration"] += time.perf_counter() - start

        # Phase 4: Convergence check.
        start = time.perf_counter()

        error = sum(
            abs(new_rank[node] - rank[node])
            for node in nodes
        )

        timings["convergence"] += time.perf_counter() - start

        rank = new_rank

        if error < n * tol:
            break

    timings["iterations"] = iteration
    timings["total"] = sum(
        timings[key]
        for key in (
            "adjacency",
            "initialisation",
            "iteration",
            "convergence",
        )
    )

    return rank, timings


def median_profile(graph, repeats=5):
    """Return median timings over several profiling runs."""

    results = [
        profile_pagerank(graph)
        for _ in range(repeats)
    ]

    keys = (
        "adjacency",
        "initialisation",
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


def build_adjacency_from_edges(graph, nodes):
    """Original implementation using GraphToolkit.edges()."""
    adjacency = {node: [] for node in nodes}

    for source, target, _ in graph.edges():
        adjacency[source].append(target)

        if not graph.is_directed() and source != target:
            adjacency[target].append(source)

    return adjacency


def build_adjacency_native(graph, nodes):
    """Build adjacency lists directly from NetworkX."""
    source_adjacency = (
        graph.graph.succ
        if graph.is_directed()
        else graph.graph.adj
    )

    return {
        node: list(source_adjacency[node])
        for node in nodes
    }


def compare_adjacency_builders(graph, repeats=7):
    """Compare the two adjacency construction methods."""
    nodes = graph.nodes()

    timings = {
        "edges": [],
        "native": [],
    }

    for _ in range(repeats):
        start = time.perf_counter()
        adjacency_edges = build_adjacency_from_edges(graph, nodes)
        timings["edges"].append(time.perf_counter() - start)

        start = time.perf_counter()
        adjacency_native = build_adjacency_native(graph, nodes)
        timings["native"].append(time.perf_counter() - start)

        assert {  
            node: set(neighbours)
            for node, neighbours in adjacency_edges.items()
        } == {
            node: set(neighbours)
            for node, neighbours in adjacency_native.items()
        }

    return {
        name: statistics.median(values) * 1000
        for name, values in timings.items()
    }

def benchmark_adjacency():
    configurations = [
        (100, 0.01),
        (100, 0.05),
        (300, 0.01),
        (300, 0.05),
        (600, 0.01),
        (600, 0.05),
        (1000, 0.01),
        (1000, 0.05),
        (1000, 0.20),
    ]

    print(
        f"{'Graph':<8} {'N':>5} {'Edges':>8} "
        f"{'Edges ms':>12} {'Native ms':>12} "
        f"{'Speedup':>10}"
    )
    print("-" * 75)

    for directed in (False, True):
        graph_type = "Dir" if directed else "Und"

        for n, p in configurations:
            graph = create_graph(n, p, directed)

            result = compare_adjacency_builders(graph)

            speedup = result["edges"] / result["native"]

            print(
                f"{graph_type:<8} {n:>5} "
                f"{graph.number_of_edges():>8} "
                f"{result['edges']:>12.3f} "
                f"{result['native']:>12.3f} "
                f"{speedup:>10.2f}"
            )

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
        f"{'Graph':<8} {'N':>5} {'Edges':>7} "
        f"{'Iter':>5} {'Adj ms':>9} {'Init ms':>9} "
        f"{'Iter ms':>10} {'Check ms':>10} {'Total ms':>10}"
    )
    print("-" * 100)

    for directed in (False, True):
        graph_type = "Dir" if directed else "Und"

        for n, p in configurations:
            graph = create_graph(n, p, directed)

            scores, result = median_profile(graph)

            # Verify against the production implementation.
            reference = pagerank(graph)

            max_diff = max(
                abs(scores[node] - reference[node])
                for node in scores
            ) if scores else 0.0

            print(
                f"{graph_type:<8} {n:>5} "
                f"{graph.number_of_edges():>7} "
                f"{result['iterations']:>5} "
                f"{result['adjacency'] * 1000:>9.3f} "
                f"{result['initialisation'] * 1000:>9.3f} "
                f"{result['iteration'] * 1000:>10.3f} "
                f"{result['convergence'] * 1000:>10.3f} "
                f"{result['total'] * 1000:>10.3f}"
            )

            assert max_diff < 1e-10, (
                f"PageRank mismatch: {max_diff}"
            )


if __name__ == "__main__":
#    main()
    benchmark_adjacency()
