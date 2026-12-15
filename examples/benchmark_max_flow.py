
import random
import statistics
import time

from graph_analysis.graph_toolkit import GraphToolkit
from graph_analysis.algorithms import edmonds_karp


def generate_flow_graph(node_count, density, seed):
    rng = random.Random(seed)
    graph = GraphToolkit(directed=True)

    for node in range(node_count):
        graph.add_node(node)

    # Ensure a path from source to sink.
    for node in range(node_count - 1):
        graph.add_edge(
            node,
            node + 1,
            capacity=rng.randint(10, 100),
        )

    # Add random edges.
    for u in range(node_count):
        for v in range(node_count):
            if u != v and rng.random() < density:
                if graph.graph.has_edge(u, v):
                    continue

                graph.add_edge(
                    u,
                    v,
                    capacity=rng.randint(10, 100),
                )

    return graph


def benchmark_case(node_count, density, repetitions=5):
    graph = generate_flow_graph(
        node_count,
        density,
        seed=42,
    )

    times = []
    result = None

    for _ in range(repetitions):
        start = time.perf_counter()

        result = edmonds_karp(
            graph,
            0,
            node_count - 1,
        )

        elapsed = (time.perf_counter() - start) * 1000
        times.append(elapsed)

    return {
        "nodes": node_count,
        "edges": graph.number_of_edges(),
        "flow": result,
        "mean_ms": statistics.mean(times),
        "min_ms": min(times),
        "max_ms": max(times),
    }


def run_benchmark():
    cases = [
        (100, 0.02),
        (100, 0.05),
        (100, 0.20),
        (300, 0.01),
        (300, 0.03),
        (300, 0.10),
        (600, 0.005),
        (600, 0.02),
        (600, 0.05),
    ]

    print("=" * 90)
    print("Edmonds-Karp benchmark")
    print("=" * 90)

    print(
        f"{'Nodes':>8} "
        f"{'Edges':>8} "
        f"{'Flow':>12} "
        f"{'Mean ms':>12} "
        f"{'Min ms':>12} "
        f"{'Max ms':>12}"
    )

    print("-" * 90)

    for node_count, density in cases:
        result = benchmark_case(node_count, density)

        print(
            f"{result['nodes']:8d} "
            f"{result['edges']:8d} "
            f"{result['flow']:12.2f} "
            f"{result['mean_ms']:12.3f} "
            f"{result['min_ms']:12.3f} "
            f"{result['max_ms']:12.3f}"
        )


if __name__ == "__main__":
    run_benchmark()
