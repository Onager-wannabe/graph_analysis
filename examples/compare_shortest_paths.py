import random
import time
from statistics import median

from graph_analysis import GraphToolkit
from graph_analysis.algorithms import dijkstra, bellman_ford


def create_random_graph(n, probability, seed=42):
    """
    Create a reproducible directed graph with positive weights.

    A directed ring guarantees that every node is reachable
    from node 0.
    """

    rng = random.Random(seed)
    graph = GraphToolkit(directed=True)

    for node in range(n):
        graph.add_node(node)

    existing_edges = set()

    # Add a directed ring to guarantee reachability.
    for node in range(n):
        target = (node + 1) % n
        weight = rng.randint(1, 20)

        graph.add_edge(node, target, weight=weight)
        existing_edges.add((node, target))

    # Add random edges.
    for source in range(n):
        for target in range(n):
            if source == target:
                continue

            if (source, target) in existing_edges:
                continue

            if rng.random() < probability:
                weight = rng.randint(1, 20)

                graph.add_edge(source, target, weight=weight)
                existing_edges.add((source, target))

    return graph


def measure_execution_time(algorithm, graph, start, repetitions=5):
    """Return median execution time in milliseconds."""

    measurements = []

    for _ in range(repetitions):
        start_time = time.perf_counter()

        algorithm(graph, start)

        elapsed = time.perf_counter() - start_time
        measurements.append(elapsed * 1000)

    return median(measurements)


def compare_algorithms(n, probability, seed=42):
    graph = create_random_graph(n, probability, seed)

    # First verify that both algorithms give identical results.
    dijkstra_distances, _ = dijkstra(graph, 0)
    bellman_distances, _ = bellman_ford(graph, 0)

    assert dijkstra_distances == bellman_distances, (
        "Dijkstra and Bellman-Ford produced different results"
    )

    # Then measure execution times.
    dijkstra_time = measure_execution_time(
        dijkstra, graph, 0
    )

    bellman_time = measure_execution_time(
        bellman_ford, graph, 0
    )

    return {
        "nodes": n,
        "edges": graph.number_of_edges(),
        "density_parameter": probability,
        "dijkstra_ms": dijkstra_time,
        "bellman_ford_ms": bellman_time,
        "ratio": bellman_time / dijkstra_time,
    }


def main():
    graph_sizes = [100, 250, 500]
    probabilities = [0.02, 0.05]

    print(
        f"{'Nodes':>7} "
        f"{'Edges':>8} "
        f"{'p':>6} "
        f"{'Dijkstra ms':>13} "
        f"{'Bellman ms':>13} "
        f"{'BF/D ratio':>11}"
    )

    print("-" * 68)

    for n in graph_sizes:
        for probability in probabilities:
            result = compare_algorithms(n, probability)

            print(
                f"{result['nodes']:7d} "
                f"{result['edges']:8d} "
                f"{result['density_parameter']:6.2f} "
                f"{result['dijkstra_ms']:13.3f} "
                f"{result['bellman_ford_ms']:13.3f} "
                f"{result['ratio']:11.2f}"
            )


if __name__ == "__main__":
    main()
