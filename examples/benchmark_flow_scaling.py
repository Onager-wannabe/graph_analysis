
import statistics
import time

from graph_analysis import GraphToolkit
from graph_analysis.algorithms import edmonds_karp, dinic_max_flow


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


def measure(algorithm, graph, source, sink, repeats=7):
    # Warm-up
    algorithm(graph, source, sink)

    timings = []

    for _ in range(repeats):
        start = time.perf_counter()
        result = algorithm(graph, source, sink)
        timings.append((time.perf_counter() - start) * 1000)

    return result, statistics.median(timings)


def run_case(name, builder):
    graph, source, sink = builder()

    ek_flow, ek_ms = measure(
        edmonds_karp, graph, source, sink
    )

    dinic_flow, dinic_ms = measure(
        dinic_max_flow, graph, source, sink
    )

    if abs(ek_flow - dinic_flow) > max(
        1e-12, abs(ek_flow) * 1e-10
    ):
        raise AssertionError("Algorithms returned different flows")

    print(
        f"{name:<18}"
        f"{graph.number_of_nodes():>8}"
        f"{graph.number_of_edges():>9}"
        f"{ek_ms:>12.3f}"
        f"{dinic_ms:>12.3f}"
        f"{ek_ms / dinic_ms:>10.2f}x"
    )


def main():
    print("=" * 75)
    print("Maximum Flow: scaling benchmark")
    print("=" * 75)

    print(
        f"{'Topology':<18}"
        f"{'Nodes':>8}"
        f"{'Edges':>9}"
        f"{'EK ms':>12}"
        f"{'Dinic ms':>12}"
        f"{'Speedup':>10}"
    )

    print("-" * 75)

    print("\nCHAIN")
    for length in [500, 1000, 1500, 3000]:
        run_case(
            f"Chain {length}",
            lambda n=length: make_chain(n),
        )

    print("\nLAYERED")
    for width in [10, 20, 30, 40, 50]:
        run_case(
            f"Layered {width}x8",
            lambda w=width: make_layered(w, 8),
        )

    print("-" * 75)

    print("\nLAYERED — FIXED WIDTH, INCREASING DEPTH")

    for depth in [2, 4, 8, 16, 32]:
        run_case(
            f"Layered 20x{depth}",
            lambda d=depth: make_layered(20, d),
        )

if __name__ == "__main__":
    main()
