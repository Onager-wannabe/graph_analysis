
import random
import statistics
import time

from graph_analysis import GraphToolkit
from graph_analysis.algorithms import (
    edmonds_karp,
    dinic_max_flow,
)


def make_chain(length):
    graph = GraphToolkit(directed=True)

    for node in range(length):
        graph.add_edge(node, node + 1, capacity=10)

    return graph, 0, length


def make_layered(width, depth):
    graph = GraphToolkit(directed=True)

    source = "source"
    sink = "sink"

    layers = [
        [f"L{layer}_{node}" for node in range(width)]
        for layer in range(depth)
    ]

    for node in layers[0]:
        graph.add_edge(source, node, capacity=10)

    for layer in range(depth - 1):
        for u in layers[layer]:
            for v in layers[layer + 1]:
                graph.add_edge(u, v, capacity=1)

    for node in layers[-1]:
        graph.add_edge(node, sink, capacity=10)

    return graph, source, sink


def make_dense_bipartite(width):
    graph = GraphToolkit(directed=True)

    source = "source"
    sink = "sink"

    left = [f"A{i}" for i in range(width)]
    right = [f"B{i}" for i in range(width)]

    for u in left:
        graph.add_edge(source, u, capacity=10)

    for u in left:
        for v in right:
            graph.add_edge(u, v, capacity=1)

    for v in right:
        graph.add_edge(v, sink, capacity=10)

    return graph, source, sink


def make_grid(size):
    graph = GraphToolkit(directed=True)

    def node(row, col):
        return row * size + col

    for row in range(size):
        for col in range(size):
            current = node(row, col)

            if col + 1 < size:
                graph.add_edge(
                    current,
                    node(row, col + 1),
                    capacity=1,
                )

            if row + 1 < size:
                graph.add_edge(
                    current,
                    node(row + 1, col),
                    capacity=1,
                )

    return graph, node(0, 0), node(size - 1, size - 1)


def make_wide_layered(width, depth, seed=42):
    graph = GraphToolkit(directed=True)
    rng = random.Random(seed)

    source = "source"
    sink = "sink"

    layers = [
        [f"W{layer}_{node}" for node in range(width)]
        for layer in range(depth)
    ]

    for node in layers[0]:
        graph.add_edge(source, node, capacity=5)

    for layer in range(depth - 1):
        for u in layers[layer]:
            # Connect each node to several nodes in the next layer.
            targets = rng.sample(
                layers[layer + 1],
                k=min(5, width),
            )

            for v in targets:
                graph.add_edge(u, v, capacity=rng.randint(1, 5))

    for node in layers[-1]:
        graph.add_edge(node, sink, capacity=5)

    return graph, source, sink


def benchmark_algorithm(algorithm, graph, source, sink, repeats=5):
    timings = []

    for _ in range(repeats):
        start = time.perf_counter()

        result = algorithm(graph, source, sink)

        elapsed = (time.perf_counter() - start) * 1000
        timings.append(elapsed)

    return result, statistics.median(timings)


def run_case(name, builder, repeats=5):
    graph, source, sink = builder()

    ek_flow, ek_ms = benchmark_algorithm(
        edmonds_karp,
        graph,
        source,
        sink,
        repeats,
    )

    dinic_flow, dinic_ms = benchmark_algorithm(
        dinic_max_flow,
        graph,
        source,
        sink,
        repeats,
    )

    if abs(ek_flow - dinic_flow) > max(
        1e-12,
        abs(ek_flow) * 1e-10,
    ):
        raise AssertionError(
            f"Flow mismatch in {name}: "
            f"EK={ek_flow}, Dinic={dinic_flow}"
        )

    speedup = ek_ms / dinic_ms

    print(
        f"{name:<18}"
        f"{graph.number_of_nodes():>8}"
        f"{graph.number_of_edges():>9}"
        f"{ek_flow:>10.2f}"
        f"{ek_ms:>12.3f}"
        f"{dinic_ms:>12.3f}"
        f"{speedup:>10.2f}x"
    )


def main():
    print("=" * 85)
    print("Maximum Flow: topology benchmark")
    print("=" * 85)

    print(
        f"{'Topology':<18}"
        f"{'Nodes':>8}"
        f"{'Edges':>9}"
        f"{'Flow':>10}"
        f"{'EK ms':>12}"
        f"{'Dinic ms':>12}"
        f"{'Speedup':>10}"
    )

    print("-" * 85)

    cases = [
        ("Chain 1500", lambda: make_chain(1500)),
        ("Layered 20x8", lambda: make_layered(20, 8)),
        ("Layered 40x8", lambda: make_layered(40, 8)),
        ("Bipartite 30", lambda: make_dense_bipartite(30)),
        ("Bipartite 60", lambda: make_dense_bipartite(60)),
        ("Grid 20x20", lambda: make_grid(20)),
        ("Grid 40x40", lambda: make_grid(40)),
        ("Wide layered 30x8", lambda: make_wide_layered(30, 8)),
        ("Wide layered 60x8", lambda: make_wide_layered(60, 8)),
    ]

    for name, builder in cases:
        run_case(name, builder)

    print("-" * 85)
    print("Speedup > 1.0 means Dinic is faster.")


if __name__ == "__main__":
    main()
