import random
import time
from statistics import median

from graph_analysis import GraphToolkit

from graph_analysis.algorithms.shortest_path import (
    _validate_nonnegative_weights,
    _dijkstra_nonnegative,
)

from graph_analysis.algorithms import (
    dijkstra,
    floyd_warshall,
)

from graph_analysis.algorithms import floyd_warshall_numpy

def create_random_graph(n, probability, seed=42):
    """Create a reproducible directed graph with positive weights."""

    rng = random.Random(seed)
    graph = GraphToolkit(directed=True)

    for node in range(n):
        graph.add_node(node)

    existing_edges = set()

    # Guarantee that every node is reachable from every other node.
    for node in range(n):
        target = (node + 1) % n
        graph.add_edge(node, target, weight=rng.randint(1, 20))
        existing_edges.add((node, target))

    # Add random edges.
    for source in range(n):
        for target in range(n):
            if source == target or (source, target) in existing_edges:
                continue

            if rng.random() < probability:
                graph.add_edge(
                    source,
                    target,
                    weight=rng.randint(1, 20),
                )
                existing_edges.add((source, target))

    return graph



def all_pairs_dijkstra(graph):
    """Run Dijkstra once from every node.

    Validate edge weights only once.
    """

    _validate_nonnegative_weights(graph)

    distances = {}

    for source in graph.nodes():
        source_distances, _ = _dijkstra_nonnegative(
            graph, source
        )
        distances[source] = source_distances

    return distances


def measure_time(function, repetitions=7):
    """Return median execution time in milliseconds."""

    measurements = []

    for _ in range(repetitions):
        start = time.perf_counter()
        function()
        elapsed = time.perf_counter() - start

        measurements.append(elapsed * 1000)

    return median(measurements)

def compare_algorithms(n, probability, seed=42):
    graph = create_random_graph(n, probability, seed)

    # Calculate results and verify correctness.
    floyd_distances, _ = floyd_warshall(graph)
    numpy_distances, _ = floyd_warshall_numpy(graph)
    dijkstra_distances = all_pairs_dijkstra(graph)

    assert floyd_distances == numpy_distances, (
        "Floyd-Warshall and Floyd-Warshall numpy produced "
        "different distance matrices"
    )

    
    assert floyd_distances == dijkstra_distances, (
        "Floyd-Warshall and repeated Dijkstra produced "
        "different distance matrices"
    )

    # Measure execution times separately.
    floyd_time = measure_time(
        lambda: floyd_warshall(graph)
    )

    dijkstra_time = measure_time(
        lambda: all_pairs_dijkstra(graph)
    )

    numpy_time = measure_time(
        lambda: floyd_warshall_numpy(graph)
    )
    
    return {
        "nodes": n,
        "edges": graph.number_of_edges(),
        "probability": probability,
        "floyd_ms": floyd_time,
        "dijkstra_ms": dijkstra_time,
        "ratio": floyd_time / dijkstra_time,
        "numpy_ms": numpy_time,
        "floyd_numpy_ratio": floyd_time / numpy_time,
        "numpy_dijkstra_ratio": numpy_time / dijkstra_time,
    }


def main():
    graph_sizes = [50, 100, 200]
    #probabilities = [0.02, 0.05]

    probabilities = [0.02, 0.05, 0.2, 0.5]
    print(
        f"{'Nodes':>7} "
        f"{'Edges':>8} "
        f"{'p':>6} "
        f"{'Floyd ms':>12} "
        f"{'NumPy ms':>11} "
        f"{'Dijkstra ms':>13} "
        f"{'F/N':>7} "
        f"{'N/D':>7}"
    )

    print("-" * 80)

    for n in graph_sizes:
        for probability in probabilities:
            result = compare_algorithms(n, probability)

            print(
                f"{result['nodes']:7d} "
                f"{result['edges']:8d} "
                f"{result['probability']:6.2f} "
                f"{result['floyd_ms']:12.3f} "
                f"{result['numpy_ms']:11.3f} "
                f"{result['dijkstra_ms']:13.3f} "
                f"{result['floyd_numpy_ratio']:7.2f} "
                f"{result['numpy_dijkstra_ratio']:7.2f}"
            )


if __name__ == "__main__":
    main()
