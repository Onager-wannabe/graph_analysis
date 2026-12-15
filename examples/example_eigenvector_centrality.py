
import networkx as nx

from graph_analysis import GraphToolkit
from graph_analysis.algorithms import (
    eigenvector_centrality,
    eigenvector_centrality_csr,
)


def main():
    graph = GraphToolkit()

    edges = [
        ("A", "B"),
        ("A", "C"),
        ("B", "C"),
        ("B", "D"),
        ("C", "D"),
        ("C", "E"),
        ("D", "E"),
        ("E", "F"),
        ("F", "A"),
    ]

    for u, v in edges:
        graph.add_edge(u, v)

    python_result = eigenvector_centrality(graph)
    csr_result = eigenvector_centrality_csr(graph)

    print("Eigenvector Centrality")
    print("=" * 50)

    print(f"{'Node':<10}{'Python':>15}{'CSR':>15}")

    for node in graph.nodes():
        print(
            f"{str(node):<10}"
            f"{python_result[node]:>15.8f}"
            f"{csr_result[node]:>15.8f}"
        )

    print()
    print("Maximum absolute difference:")

    error = max(
        abs(python_result[node] - csr_result[node])
        for node in graph.nodes()
    )

    print(f"{error:.3e}")

    nx_result = nx.eigenvector_centrality(
        graph.graph,
        max_iter=20000,
        tol=1e-8,
    )

    print()
    print("Maximum error against NetworkX:")

    nx_error = max(
        abs(python_result[node] - nx_result[node])
        for node in graph.nodes()
    )

    print(f"{nx_error:.3e}")


if __name__ == "__main__":
    main()
