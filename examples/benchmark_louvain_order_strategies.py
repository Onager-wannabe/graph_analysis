
import random
import time
from collections import Counter

import networkx as nx
import numpy as np
from sklearn.metrics import adjusted_rand_score

from graph_analysis.graph_toolkit import GraphToolkit
from graph_analysis.algorithms.community import louvain_communities


# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

N_GROUPS = [300, 300]
P_IN = 0.06
P_OUT = 0.02

GRAPH_SEED = 42
RESOLUTION = 0.75
RUNS = 30

STRATEGIES = ["original", "sorted", "shuffled"]


# ------------------------------------------------------------
# Graph construction
# ------------------------------------------------------------

def create_graph():
    nx_graph = nx.random_partition_graph(
        N_GROUPS,
        P_IN,
        P_OUT,
        seed=GRAPH_SEED,
    )

    ground_truth = {}

    for community_id, nodes in enumerate(
        nx_graph.graph["partition"]
    ):
        for node in nodes:
            ground_truth[node] = community_id

    return nx_graph, ground_truth


def reorder_graph(nx_graph, seed):
    """
    Create a GraphToolkit graph with shuffled node and edge
    insertion order.
    """

    rng = random.Random(seed)

    nodes = list(nx_graph.nodes(data=True))
    edges = list(nx_graph.edges(data=True))

    rng.shuffle(nodes)
    rng.shuffle(edges)

    graph = GraphToolkit(directed=False)

    for node, attributes in nodes:
        graph.add_node(node, **attributes)

    for source, target, attributes in edges:
        graph.add_edge(
            source,
            target,
            **attributes,
        )

    return graph


# ------------------------------------------------------------
# Partition utilities
# ------------------------------------------------------------

def partition_to_labels(partition, nodes):
    labels = {}

    for community_id, community in enumerate(partition):
        for node in community:
            labels[node] = community_id

    return [labels[node] for node in nodes]


def partition_signature(partition):
    """
    Canonical representation independent of community labels.
    """

    return tuple(
        sorted(
            tuple(sorted(community))
            for community in partition
        )
    )


# ------------------------------------------------------------
# Benchmark
# ------------------------------------------------------------

def run_strategy(
    nx_graph,
    ground_truth,
    strategy,
    nodes,
):
    results = []

    for run in range(RUNS):

        # Different insertion orders between runs.
        graph = reorder_graph(
            nx_graph,
            seed=1000 + run,
        )

        # Only shuffled uses a different random seed
        # for the local node ordering.
        louvain_seed = 2000 + run

        start = time.perf_counter()

        partition = louvain_communities(
            graph,
            resolution=RESOLUTION,
            order_strategy=strategy,
            seed=louvain_seed,
        )

        elapsed = time.perf_counter() - start

        predicted = partition_to_labels(
            partition,
            nodes,
        )

        expected = [
            ground_truth[node]
            for node in nodes
        ]

        ari = adjusted_rand_score(
            expected,
            predicted,
        )

        modularity = nx.community.modularity(
            nx_graph,
            partition,
            resolution=RESOLUTION,
        )

        results.append({
            "partition": partition,
            "signature": partition_signature(partition),
            "ari": ari,
            "modularity": modularity,
            "communities": len(partition),
            "time_ms": elapsed * 1000,
        })

    return results


# ------------------------------------------------------------
# Reporting
# ------------------------------------------------------------

def print_results(all_results):

    print("\nLouvain order strategy comparison")
    print("=" * 105)

    print(
        f"{'Strategy':<12}"
        f"{'Mean Q':>12}"
        f"{'Std Q':>12}"
        f"{'Mean ARI':>12}"
        f"{'Std ARI':>12}"
        f"{'Communities':>14}"
        f"{'Partitions':>12}"
        f"{'Time ms':>12}"
    )

    print("-" * 105)

    for strategy, results in all_results.items():

        q_values = [
            result["modularity"]
            for result in results
        ]

        ari_values = [
            result["ari"]
            for result in results
        ]

        community_counts = [
            result["communities"]
            for result in results
        ]

        times = [
            result["time_ms"]
            for result in results
        ]

        unique_partitions = len({
            result["signature"]
            for result in results
        })

        print(
            f"{strategy:<12}"
            f"{np.mean(q_values):>12.5f}"
            f"{np.std(q_values):>12.5f}"
            f"{np.mean(ari_values):>12.5f}"
            f"{np.std(ari_values):>12.5f}"
            f"{np.mean(community_counts):>14.2f}"
            f"{unique_partitions:>12}"
            f"{np.mean(times):>12.2f}"
        )


def print_partition_frequencies(all_results):

    print("\nPartition frequencies")
    print("=" * 70)

    for strategy, results in all_results.items():

        frequencies = Counter(
            result["signature"]
            for result in results
        )

        print(f"\n{strategy}:")

        for partition, count in frequencies.most_common():

            matching = next(
                result
                for result in results
                if result["signature"] == partition
            )

            print(
                f"  Count={count:2d}/{RUNS} "
                f"ARI={matching['ari']:.5f} "
                f"Q={matching['modularity']:.5f} "
                f"Communities={matching['communities']}"
            )


def print_best_results(all_results):

    print("\nBest results per strategy")
    print("=" * 70)

    for strategy, results in all_results.items():

        best = max(
            results,
            key=lambda result: result["modularity"],
        )

        print(
            f"{strategy:<12}"
            f"Q={best['modularity']:.5f} "
            f"ARI={best['ari']:.5f} "
            f"Communities={best['communities']} "
            f"Time={best['time_ms']:.2f} ms"
        )


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def run_experiment():

    nx_graph, ground_truth = create_graph()

    nodes = sorted(nx_graph.nodes())

    print("Graph information")
    print("=" * 70)
    print(f"Nodes       : {nx_graph.number_of_nodes()}")
    print(f"Edges       : {nx_graph.number_of_edges()}")
    print(f"Groups      : {N_GROUPS}")
    print(f"p_in        : {P_IN}")
    print(f"p_out       : {P_OUT}")
    print(f"Resolution  : {RESOLUTION}")
    print(f"Runs        : {RUNS}")

    all_results = {}

    for strategy in STRATEGIES:

        print(f"\nRunning strategy: {strategy}")

        results = run_strategy(
            nx_graph,
            ground_truth,
            strategy,
            nodes,
        )

        all_results[strategy] = results

    print_results(all_results)
    print_partition_frequencies(all_results)
    print_best_results(all_results)


if __name__ == "__main__":
    run_experiment()
