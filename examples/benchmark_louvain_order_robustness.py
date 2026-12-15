
import time
from collections import Counter, defaultdict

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
    "Easy": (0.10, 0.01),
    "Medium": (0.06, 0.02),
    "Hard": (0.04, 0.025),
}

GRAPH_SEEDS = range(20)
RUNS = 30

RESOLUTION = 0.75

STRATEGIES = [
    "original",
    "sorted",
    "shuffled",
]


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

    # Preserve node insertion order.
    for node, attributes in nx_graph.nodes(data=True):
        graph.add_node(node, **attributes)

    # Preserve edge insertion order.
    for source, target, attributes in nx_graph.edges(data=True):
        graph.add_edge(
            source,
            target,
            **attributes,
        )

    ground_truth = {}

    for community_id, nodes in enumerate(
        nx_graph.graph["partition"]
    ):
        for node in nodes:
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
# Single graph benchmark
# ------------------------------------------------------------

def run_strategy(
    graph,
    nx_graph,
    ground_truth,
    nodes,
    strategy,
    graph_index,
):

    results = []

    expected = [
        ground_truth[node]
        for node in nodes
    ]

    for run in range(RUNS):

        # Each shuffled run gets its own deterministic seed.
        # Original and sorted do not use the RNG.
        local_seed = (
            100000
            + graph_index * RUNS
            + run
        )

        start = time.perf_counter()

        partition = louvain_communities(
            graph,
            resolution=RESOLUTION,
            order_strategy=strategy,
            seed=local_seed,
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

        results.append({
            "signature": partition_signature(partition),
            "ari": ari,
            "q": q,
            "communities": len(partition),
            "time_ms": elapsed * 1000,
        })

    return results


# ------------------------------------------------------------
# Statistics
# ------------------------------------------------------------

def summarise_graph(results):

    q_values = np.array([
        result["q"]
        for result in results
    ])

    ari_values = np.array([
        result["ari"]
        for result in results
    ])

    times = np.array([
        result["time_ms"]
        for result in results
    ])

    frequencies = Counter(
        result["signature"]
        for result in results
    )

    best_q = np.max(q_values)

    # Number of runs that reach the best Q.
    best_q_count = np.sum(
        np.isclose(
            q_values,
            best_q,
            rtol=0.0,
            atol=1e-10,
        )
    )

    return {
        "mean_q": float(np.mean(q_values)),
        "std_q": float(np.std(q_values)),
        "mean_ari": float(np.mean(ari_values)),
        "std_ari": float(np.std(ari_values)),
        "mean_time": float(np.mean(times)),
        "unique_partitions": len(frequencies),
        "best_q_fraction": best_q_count / len(results),
        "best_q": float(best_q),
    }


# ------------------------------------------------------------
# Reporting
# ------------------------------------------------------------

def print_results(all_results):

    print("\nOverall results")
    print("=" * 125)

    header = (
        f"{'Graph':<10}"
        f"{'Strategy':<12}"
        f"{'Mean Q':>11}"
        f"{'Std Q':>10}"
        f"{'Mean ARI':>11}"
        f"{'Std ARI':>10}"
        f"{'Unique':>9}"
        f"{'Best Q %':>11}"
        f"{'Time ms':>12}"
    )

    print(header)
    print("-" * 125)

    for graph_type, strategies in all_results.items():

        for strategy, graph_summaries in strategies.items():

            means = {
                key: np.mean([
                    summary[key]
                    for summary in graph_summaries
                ])
                for key in (
                    "mean_q",
                    "std_q",
                    "mean_ari",
                    "std_ari",
                    "mean_time",
                    "unique_partitions",
                    "best_q_fraction",
                )
            }

            print(
                f"{graph_type:<10}"
                f"{strategy:<12}"
                f"{means['mean_q']:>11.5f}"
                f"{means['std_q']:>10.5f}"
                f"{means['mean_ari']:>11.5f}"
                f"{means['std_ari']:>10.5f}"
                f"{means['unique_partitions']:>9.2f}"
                f"{means['best_q_fraction'] * 100:>10.1f}%"
                f"{means['mean_time']:>12.2f}"
            )

        print("-" * 125)


def print_strategy_comparison(all_results):

    print("\nStrategy comparison")
    print("=" * 85)

    for graph_type, strategies in all_results.items():

        print(f"\n{graph_type}:")

        original = strategies["original"]
        shuffled = strategies["shuffled"]

        q_difference = np.mean([
            s["mean_q"] - o["mean_q"]
            for o, s in zip(original, shuffled)
        ])

        ari_difference = np.mean([
            s["mean_ari"] - o["mean_ari"]
            for o, s in zip(original, shuffled)
        ])

        time_ratio = np.mean([
            s["mean_time"] / o["mean_time"]
            for o, s in zip(original, shuffled)
        ])

        print(
            f"  Shuffled - Original mean Q : "
            f"{q_difference:+.6f}"
        )

        print(
            f"  Shuffled - Original ARI    : "
            f"{ari_difference:+.6f}"
        )

        print(
            f"  Shuffled / Original time   : "
            f"{time_ratio:.2f}x"
        )


# ------------------------------------------------------------
# Main experiment
# ------------------------------------------------------------

def run_experiment():

    all_results = defaultdict(
        lambda: defaultdict(list)
    )

    total_start = time.perf_counter()

    graph_index = 0

    print("Louvain order robustness experiment")
    print("=" * 75)
    print(f"Nodes per graph : {sum(N_GROUPS)}")
    print(f"Graph seeds     : {len(GRAPH_SEEDS)}")
    print(f"Graph types     : {len(GRAPH_TYPES)}")
    print(f"Runs per graph  : {RUNS}")
    print(f"Strategies      : {len(STRATEGIES)}")
    print(
        f"Total runs      : "
        f"{len(GRAPH_SEEDS) * len(GRAPH_TYPES) * RUNS * len(STRATEGIES)}"
    )
    print(f"Resolution      : {RESOLUTION}")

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

                results = run_strategy(
                    graph,
                    nx_graph,
                    ground_truth,
                    nodes,
                    strategy,
                    graph_index,
                )

                summary = summarise_graph(results)

                all_results[graph_type][strategy].append(
                    summary
                )

            graph_index += 1

            print(
                f"Graph {graph_seed + 1:2d}/"
                f"{len(GRAPH_SEEDS)} completed"
            )

    print_results(all_results)
    print_strategy_comparison(all_results)

    elapsed = time.perf_counter() - total_start

    print("\nExperiment completed")
    print("=" * 75)
    print(f"Total time: {elapsed:.2f} seconds")


if __name__ == "__main__":
    run_experiment()
