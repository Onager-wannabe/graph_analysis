
import time
import statistics

import networkx as nx

from sklearn.metrics import adjusted_rand_score

from graph_analysis.graph_toolkit import GraphToolkit
from graph_analysis.algorithms.community import louvain_communities


NODES_PER_GROUP = 300
P_IN = 0.06
P_OUT = 0.02
GRAPH_SEED = 42
RESOLUTION = 0.75
RUNS = 30

STRATEGIES = ("original", "sorted", "shuffled")


def to_toolkit(nx_graph):
    graph = GraphToolkit(directed=False)

    for node, attributes in nx_graph.nodes(data=True):
        graph.add_node(node, **attributes)

    for u, v, attributes in nx_graph.edges(data=True):
        graph.add_edge(u, v, **attributes)

    return graph


def partition_signature(communities):
    return frozenset(
        frozenset(community)
        for community in communities
    )


def run_variant(nx_graph, planted_labels, strategy):
    graph = to_toolkit(nx_graph)

    results = []

    for run in range(RUNS):
        start = time.perf_counter()

        communities = louvain_communities(
            graph,
            resolution=RESOLUTION,
            order_strategy=strategy,
            seed=run,
        )

        elapsed = (time.perf_counter() - start) * 1000

        labels = {}

        for index, community in enumerate(communities):
            for node in community:
                labels[node] = index

        predicted = [labels[node] for node in nx_graph.nodes()]
        expected = [planted_labels[node] for node in nx_graph.nodes()]

        ari = adjusted_rand_score(expected, predicted)

        modularity = nx.community.modularity(
            nx_graph,
            communities,
            weight="weight",
            resolution=RESOLUTION,
        )

        results.append({
            "signature": partition_signature(communities),
            "ari": ari,
            "modularity": modularity,
            "communities": len(communities),
            "time_ms": elapsed,
        })

    return results


def report_results(strategy, results):
    signatures = {
        result["signature"]
        for result in results
    }

    ari_values = [r["ari"] for r in results]
    q_values = [r["modularity"] for r in results]
    times = [r["time_ms"] for r in results]
    community_counts = [r["communities"] for r in results]

    print(f"\n{strategy.upper()}")
    print("-" * 75)

    print(f"Unique partitions: {len(signatures)}")
    print(f"Mean ARI:          {statistics.mean(ari_values):.6f}")
    print(f"Std ARI:           {statistics.pstdev(ari_values):.6f}")
    print(f"Mean modularity:   {statistics.mean(q_values):.6f}")
    print(f"Std modularity:    {statistics.pstdev(q_values):.6f}")
    print(f"Mean communities:  {statistics.mean(community_counts):.2f}")
    print(f"Mean time:         {statistics.mean(times):.2f} ms")


def main():
    nx_graph = nx.random_partition_graph(
        [NODES_PER_GROUP, NODES_PER_GROUP],
        P_IN,
        P_OUT,
        seed=GRAPH_SEED,
    )

    planted_labels = {
        node: 0 if node < NODES_PER_GROUP else 1
        for node in nx_graph.nodes()
    }

    print("=" * 75)
    print("Louvain local node-order comparison")
    print("=" * 75)

    print(f"Nodes:       {nx_graph.number_of_nodes()}")
    print(f"Edges:       {nx_graph.number_of_edges()}")
    print(f"Graph seed:  {GRAPH_SEED}")
    print(f"Resolution:  {RESOLUTION}")
    print(f"Runs:        {RUNS}")

    all_results = {}

    for strategy in STRATEGIES:
        results = run_variant(
            nx_graph,
            planted_labels,
            strategy,
        )

        all_results[strategy] = results
        report_results(strategy, results)

    print("\n" + "=" * 75)
    print("SUMMARY")
    print("=" * 75)

    print(
        f"{'Strategy':<12}"
        f"{'Partitions':>12}"
        f"{'Mean ARI':>12}"
        f"{'Mean Q':>12}"
        f"{'Time ms':>12}"
    )

    for strategy, results in all_results.items():
        print(
            f"{strategy:<12}"
            f"{len({r['signature'] for r in results}):>12}"
            f"{statistics.mean(r['ari'] for r in results):>12.6f}"
            f"{statistics.mean(r['modularity'] for r in results):>12.6f}"
            f"{statistics.mean(r['time_ms'] for r in results):>12.2f}"
        )


if __name__ == "__main__":
    main()
