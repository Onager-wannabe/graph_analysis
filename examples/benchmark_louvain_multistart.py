
import time
from collections import defaultdict

import networkx as nx
import numpy as np
from sklearn.metrics import adjusted_rand_score

from graph_analysis.graph_toolkit import GraphToolkit
from graph_analysis.algorithms.community import louvain_communities


# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

N_GROUPS = [300, 300]

GRAPH_TYPES = {
    "Medium": (0.06, 0.02),
    "Hard": (0.04, 0.025),
}

GRAPH_SEEDS = range(20)

STRATEGIES = ["original", "shuffled"]
RESTART_COUNTS = [1, 5, 10, 20]

RESOLUTION = 0.75
MAX_RESTARTS = max(RESTART_COUNTS)


# ------------------------------------------------------------
# Graph construction
# ------------------------------------------------------------

def create_graph(p_in, p_out, graph_seed):

    nx_graph = nx.random_partition_graph(
        N_GROUPS,
        p_in,
        p_out,
        seed=graph_seed,
    )

    graph = GraphToolkit(directed=False)

    for node, attributes in nx_graph.nodes(data=True):
        graph.add_node(node, **attributes)

    for source, target, attributes in nx_graph.edges(data=True):
        graph.add_edge(
            source,
            target,
            **attributes,
        )

    ground_truth = {}

    for community_id, group in enumerate(
        nx_graph.graph["partition"]
    ):
        for node in group:
            ground_truth[node] = community_id

    return graph, nx_graph, ground_truth


# ------------------------------------------------------------
# Partition utilities
# ------------------------------------------------------------

def partition_to_labels(partition, nodes):

    labels = {}

    for community_id, community in enumerate(partition):
        for node in community:
            labels[node] = community_id

    return [
        labels[node]
        for node in nodes
    ]


def partition_signature(partition):

    return tuple(
        sorted(
            tuple(sorted(community))
            for community in partition
        )
    )


# ------------------------------------------------------------
# Generate independent candidates
# ------------------------------------------------------------

def generate_candidates(
    graph,
    nx_graph,
    ground_truth,
    nodes,
    strategy,
    graph_index,
):

    expected = [
        ground_truth[node]
        for node in nodes
    ]

    candidates = []

    for run in range(MAX_RESTARTS):

        seed = (
            100000
            + graph_index * MAX_RESTARTS
            + run
        )

        start = time.perf_counter()

        partition = louvain_communities(
            graph,
            resolution=RESOLUTION,
            order_strategy=strategy,
            seed=seed,
        )

        elapsed = time.perf_counter() - start

        predicted = partition_to_labels(
            partition,
            nodes,
        )

        ari = adjusted_rand_score(
            expected,
            predicted,
        )

        q = nx.community.modularity(
            nx_graph,
            partition,
            resolution=RESOLUTION,
        )

        candidates.append({
            "partition": partition,
            "signature": partition_signature(partition),
            "q": q,
            "ari": ari,
            "communities": len(partition),
            "time_ms": elapsed * 1000,
        })

    return candidates


# ------------------------------------------------------------
# Evaluate cumulative multi-start results
# ------------------------------------------------------------

def evaluate_restarts(candidates, restart_counts):

    results = {}

    for count in restart_counts:

        selected_candidates = candidates[:count]

        # Select the partition with highest modularity.
        best = max(
            selected_candidates,
            key=lambda candidate: candidate["q"],
        )

        results[count] = {
            "q": best["q"],
            "ari": best["ari"],
            "communities": best["communities"],
            "signature": best["signature"],
            "time_ms": sum(
                candidate["time_ms"]
                for candidate in selected_candidates
            ),
        }

    return results


# ------------------------------------------------------------
# Run experiment
# ------------------------------------------------------------

def run_experiment():

    all_results = defaultdict(
        lambda: defaultdict(
            lambda: defaultdict(list)
        )
    )

    total_start = time.perf_counter()

    graph_index = 0

    total_graphs = (
        len(GRAPH_TYPES) * len(GRAPH_SEEDS)
    )

    print("Louvain multi-start experiment")
    print("=" * 75)
    print(f"Nodes          : {sum(N_GROUPS)}")
    print(f"Graph types    : {len(GRAPH_TYPES)}")
    print(f"Graphs/type    : {len(GRAPH_SEEDS)}")
    print(f"Strategies     : {STRATEGIES}")
    print(f"Restarts       : {RESTART_COUNTS}")
    print(f"Resolution     : {RESOLUTION}")

    for graph_type, probabilities in GRAPH_TYPES.items():

        p_in, p_out = probabilities

        print(f"\n{'=' * 75}")
        print(
            f"{graph_type}: "
            f"p_in={p_in}, p_out={p_out}"
        )
        print(f"{'=' * 75}")

        for graph_seed in GRAPH_SEEDS:

            graph, nx_graph, ground_truth = create_graph(
                p_in,
                p_out,
                graph_seed=42 + graph_seed,
            )

            nodes = sorted(nx_graph.nodes())

            for strategy in STRATEGIES:

                candidates = generate_candidates(
                    graph,
                    nx_graph,
                    ground_truth,
                    nodes,
                    strategy,
                    graph_index,
                )

                restart_results = evaluate_restarts(
                    candidates,
                    RESTART_COUNTS,
                )

                for count, result in restart_results.items():

                    all_results[
                        graph_type
                    ][
                        strategy
                    ][
                        count
                    ].append(result)

            graph_index += 1

            print(
                f"Graph {graph_index:2d}/"
                f"{total_graphs} completed"
            )

    print_results(all_results)
    print_improvement_analysis(all_results)

    elapsed = time.perf_counter() - total_start

    print("\nExperiment completed")
    print("=" * 75)
    print(f"Total time: {elapsed:.2f} seconds")


# ------------------------------------------------------------
# Reporting
# ------------------------------------------------------------

def print_results(all_results):

    print("\nMulti-start results")
    print("=" * 115)

    print(
        f"{'Graph':<9}"
        f"{'Strategy':<12}"
        f"{'Runs':>7}"
        f"{'Mean Q':>12}"
        f"{'Mean ARI':>12}"
        f"{'Std ARI':>12}"
        f"{'Mean comm.':>12}"
        f"{'Unique':>9}"
        f"{'Time ms':>12}"
    )

    print("-" * 115)

    for graph_type, strategies in all_results.items():

        for strategy, restart_results in strategies.items():

            for count in RESTART_COUNTS:

                results = restart_results[count]

                q = np.array([
                    result["q"]
                    for result in results
                ])

                ari = np.array([
                    result["ari"]
                    for result in results
                ])

                communities = np.array([
                    result["communities"]
                    for result in results
                ])

                times = np.array([
                    result["time_ms"]
                    for result in results
                ])

                unique = len({
                    result["signature"]
                    for result in results
                })

                print(
                    f"{graph_type:<9}"
                    f"{strategy:<12}"
                    f"{count:>7}"
                    f"{np.mean(q):>12.5f}"
                    f"{np.mean(ari):>12.5f}"
                    f"{np.std(ari):>12.5f}"
                    f"{np.mean(communities):>12.2f}"
                    f"{unique:>9}"
                    f"{np.mean(times):>12.2f}"
                )

            print("-" * 115)


def print_improvement_analysis(all_results):

    print("\nImprovement compared with one restart")
    print("=" * 100)

    for graph_type, strategies in all_results.items():

        print(f"\n{graph_type}:")

        for strategy, restart_results in strategies.items():

            baseline = restart_results[1]

            baseline_q = np.array([
                result["q"]
                for result in baseline
            ])

            baseline_ari = np.array([
                result["ari"]
                for result in baseline
            ])

            print(f"\n  {strategy}:")

            for count in RESTART_COUNTS[1:]:

                results = restart_results[count]

                q = np.array([
                    result["q"]
                    for result in results
                ])

                ari = np.array([
                    result["ari"]
                    for result in results
                ])

                improved_q = np.sum(
                    q > baseline_q + 1e-10
                )

                improved_ari = np.sum(
                    ari > baseline_ari + 1e-10
                )

                print(
                    f"    {count:2d} runs: "
                    f"Delta Q={np.mean(q - baseline_q):+.6f}, "
                    f"Delta ARI={np.mean(ari - baseline_ari):+.6f}, "
                    f"Q improved={improved_q:2d}/20, "
                    f"ARI improved={improved_ari:2d}/20"
                )


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

if __name__ == "__main__":
    run_experiment()
