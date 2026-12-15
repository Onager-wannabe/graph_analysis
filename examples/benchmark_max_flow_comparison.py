
import random
import statistics
import time

from graph_analysis.graph_toolkit import GraphToolkit
from graph_analysis.algorithms import (
    edmonds_karp,
    dinic_max_flow,
)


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


def measure(algorithm, graph, repetitions):
    times = []
    result = None

    # Warm-up
    result = algorithm(graph, 0, graph.number_of_nodes() - 1)

    for _ in range(repetitions):
        start = time.perf_counter()

        result = algorithm(
            graph,
            0,
            graph.number_of_nodes() - 1,
        )

        elapsed = (time.perf_counter() - start) * 1000
        times.append(elapsed)

    return result, statistics.mean(times), min(times)


def benchmark_case(node_count, density, repetitions=5):
    graph = generate_flow_graph(
        node_count,
        density,
        seed=42,
    )

    ek_result, ek_mean, ek_min = measure(
        edmonds_karp,
        graph,
        repetitions,
    )

    dinic_result, dinic_mean, dinic_min = measure(
        dinic_max_flow,
        graph,
        repetitions,
    )

    # Correctness check before reporting performance.
    if abs(ek_result - dinic_result) > 1e-9:
        raise AssertionError(
            f"Different results: EK={ek_result}, Dinic={dinic_result}"
        )

    return {
        "nodes": node_count,
        "edges": graph.number_of_edges(),
        "flow": ek_result,
        "ek_mean": ek_mean,
        "ek_min": ek_min,
        "dinic_mean": dinic_mean,
        "dinic_min": dinic_min,
        "speedup": ek_mean / dinic_mean if dinic_mean > 0 else 0,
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

    print("=" * 115)
    print("Maximum Flow: Edmonds-Karp vs Dinic")
    print("=" * 115)

    print(
        f"{'Nodes':>6} "
        f"{'Edges':>7} "
        f"{'Flow':>9} "
        f"{'EK ms':>10} "
        f"{'Dinic ms':>10} "
        f"{'Speedup':>10}"
    )

    print("-" * 115)

    for node_count, density in cases:
        result = benchmark_case(node_count, density)

        print(
            f"{result['nodes']:6d} "
            f"{result['edges']:7d} "
            f"{result['flow']:9.2f} "
            f"{result['ek_mean']:10.3f} "
            f"{result['dinic_mean']:10.3f} "
            f"{result['speedup']:9.2f}x"
        )

    print("=" * 115)


if __name__ == "__main__":
    run_benchmark()
