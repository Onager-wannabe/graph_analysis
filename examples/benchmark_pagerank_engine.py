
import time
import statistics

from graph_analysis.algorithms.pagerank import pagerank
from graph_analysis.algorithms.pagerank_engine import PageRankEngine

from benchmark_csr_conversion import create_graph


def median_time(function, repeats=7):
    function()

    measurements = []

    for _ in range(repeats):
        start = time.perf_counter()
        function()
        measurements.append(
            (time.perf_counter() - start) * 1000
        )

    return statistics.median(measurements)


def main():
    graph = create_graph(1000, 0.20, True)

    engine = PageRankEngine(graph)

    print("Repeated PageRank calculations")
    print("=" * 60)

    print("\nComparing one calculation:")

    normal_ms = median_time(
        lambda: pagerank(graph)
    )

    engine_ms = median_time(
        lambda: PageRankEngine(graph).calculate()
    )

    print(f"Normal PageRank : {normal_ms:.3f} ms")
    print(f"Engine, rebuild : {engine_ms:.3f} ms")

    print("\nComparing repeated calculations:")

    def repeated_normal():
        for alpha in (0.70, 0.80, 0.85, 0.90, 0.95):
            pagerank(graph, alpha=alpha)

    def repeated_engine():
        for alpha in (0.70, 0.80, 0.85, 0.90, 0.95):
            engine.calculate(alpha=alpha)

    normal_repeated_ms = median_time(repeated_normal)
    engine_repeated_ms = median_time(repeated_engine)

    print(f"Normal PageRank : {normal_repeated_ms:.3f} ms")
    print(f"Reusable engine : {engine_repeated_ms:.3f} ms")
    print(
        f"Speedup         : "
        f"{normal_repeated_ms / engine_repeated_ms:.2f}x"
    )

    # Verify numerical correctness.
    for alpha in (0.70, 0.80, 0.85, 0.90, 0.95):
        expected = pagerank(graph, alpha=alpha)
        actual = engine.calculate(alpha=alpha)

        error = max(
            abs(expected[node] - actual[node])
            for node in expected
        )

        assert error < 1e-10

    print("\nAll correctness checks passed.")


if __name__ == "__main__":
    main()
