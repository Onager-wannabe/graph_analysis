
import statistics
import time
from itertools import combinations

import networkx as nx
from scipy.stats import spearmanr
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

RESTARTS = 20

RESOLUTION = 0.75


# ------------------------------------------------------------
# Graph construction
# ------------------------------------------------------------

def make_graph(p_in, p_out, seed):
    nx_graph = nx.random_partition_graph(
        N_GROUPS,
        p_in,
        p_out,
        seed=seed,
    )

    graph = GraphToolkit()

    for node in nx_graph.nodes:
        graph.add_node(node)

    for u, v in nx_graph.edges:
        graph.add_edge(u, v)

    labels = {
        node: 0 if node < N_GROUPS[0] else 1
        for node in nx_graph.nodes
    }

    return nx_graph, graph, labels


# ------------------------------------------------------------
# Partition utilities
# ------------------------------------------------------------

def partition_to_labels(partition, nodes):
    predicted = {}

    for community_id, community in enumerate(partition):
        for node in community:
            predicted[node] = community_id

    return [
        predicted[node]
        for node in nodes
    ]


def partition_signature(partition):
    communities = [
        tuple(sorted(community))
        for community in partition
    ]

    return tuple(sorted(communities))


def calculate_q(nx_graph, partition):
    return nx.community.modularity(
        nx_graph,
        partition,
        resolution=RESOLUTION,
    )


def calculate_ari(partition, true_labels, nodes):
    true = [
        true_labels[node]
        for node in nodes
    ]

    predicted = partition_to_labels(
        partition,
        nodes,
    )

    return adjusted_rand_score(true, predicted)


# ------------------------------------------------------------
# Generate candidate partitions
# ------------------------------------------------------------

def run_candidates(
    graph,
    nx_graph,
    true_labels,
    strategy,
    graph_index,
):
    nodes = sorted(nx_graph.nodes)
    candidates = []

    for run in range(RESTARTS):
        seed = (
            100000
            + graph_index * RESTARTS
            + run
        )

        start = time.perf_counter()

        partition = louvain_communities(
            graph,
            resolution=RESOLUTION,
            order_strategy=strategy,
            seed=seed,
        )

        elapsed = (
            time.perf_counter() - start
        ) * 1000.0

        candidates.append({
            "partition": partition,
            "signature": partition_signature(partition),
            "labels": partition_to_labels(
                partition,
                nodes,
            ),
            "q": calculate_q(nx_graph, partition),
            "ari": calculate_ari(
                partition,
                true_labels,
                nodes,
            ),
            "time_ms": elapsed,
        })

    return candidates


# ------------------------------------------------------------
# Pairwise partition similarity
# ------------------------------------------------------------

def calculate_pairwise_similarity(candidates):
    similarities = []

    for first, second in combinations(candidates, 2):
        similarity = adjusted_rand_score(
            first["labels"],
            second["labels"],
        )

        similarities.append(similarity)

    return {
        "mean": statistics.mean(similarities),
        "std": statistics.pstdev(similarities),
        "min": min(similarities),
        "max": max(similarities),
    }


# ------------------------------------------------------------
# Q versus ARI correlation
# ------------------------------------------------------------

def calculate_q_ari_correlation(candidates):
    q_values = [
        candidate["q"]
        for candidate in candidates
    ]

    ari_values = [
        candidate["ari"]
        for candidate in candidates
    ]

    # Correlation is undefined if either variable is constant.
    if len(set(q_values)) < 2:
        return None

    if len(set(ari_values)) < 2:
        return None

    result = spearmanr(q_values, ari_values)

    return float(result.statistic)


# ------------------------------------------------------------
# Analyse one graph
# ------------------------------------------------------------

def analyse_graph(candidates):
    q_values = [
        candidate["q"]
        for candidate in candidates
    ]

    ari_values = [
        candidate["ari"]
        for candidate in candidates
    ]

    signatures = [
        candidate["signature"]
        for candidate in candidates
    ]

    unique_partitions = len(set(signatures))

    best_q_candidate = max(
        candidates,
        key=lambda candidate: candidate["q"],
    )

    best_ari_candidate = max(
        candidates,
        key=lambda candidate: candidate["ari"],
    )

    pairwise = calculate_pairwise_similarity(
        candidates
    )

    correlation = calculate_q_ari_correlation(
        candidates
    )

    return {
        "unique": unique_partitions,
        "pairwise_mean": pairwise["mean"],
        "pairwise_std": pairwise["std"],
        "pairwise_min": pairwise["min"],
        "pairwise_max": pairwise["max"],
        "mean_q": statistics.mean(q_values),
        "std_q": statistics.pstdev(q_values),
        "mean_ari": statistics.mean(ari_values),
        "std_ari": statistics.pstdev(ari_values),
        "best_q": best_q_candidate["q"],
        "best_q_ari": best_q_candidate["ari"],
        "best_ari": best_ari_candidate["ari"],
        "ari_gap": (
            best_ari_candidate["ari"]
            - best_q_candidate["ari"]
        ),
        "q_ari_correlation": correlation,
        "time_ms": sum(
            candidate["time_ms"]
            for candidate in candidates
        ),
    }


# ------------------------------------------------------------
# Main experiment
# ------------------------------------------------------------

def run_experiment():
    results = []

    print("=" * 100)
    print("Louvain partition similarity experiment")
    print("=" * 100)
    print(f"Nodes          : {sum(N_GROUPS)}")
    print(f"Graphs/type    : {len(GRAPH_SEEDS)}")
    print(f"Strategies     : {STRATEGIES}")
    print(f"Restarts       : {RESTARTS}")
    print(f"Resolution     : {RESOLUTION}")
    print(
        f"Pairwise tests : "
        f"{RESTARTS * (RESTARTS - 1) // 2} per graph"
    )

    total_graphs = (
        len(GRAPH_TYPES) * len(GRAPH_SEEDS)
    )

    graph_counter = 0

    for graph_name, (p_in, p_out) in GRAPH_TYPES.items():
        print()
        print("=" * 100)
        print(
            f"{graph_name}: "
            f"p_in={p_in}, p_out={p_out}"
        )
        print("=" * 100)

        for graph_seed in GRAPH_SEEDS:
            graph_counter += 1

            nx_graph, graph, true_labels = make_graph(
                p_in,
                p_out,
                seed=42 + graph_seed,
            )

            for strategy in STRATEGIES:
                candidates = run_candidates(
                    graph,
                    nx_graph,
                    true_labels,
                    strategy,
                    graph_index=graph_counter,
                )

                analysis = analyse_graph(candidates)

                results.append({
                    "graph": graph_name,
                    "graph_seed": graph_seed,
                    "strategy": strategy,
                    "analysis": analysis,
                })

            print(
                f"Graph {graph_counter:2d}/{total_graphs} "
                f"completed"
            )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print()
    print("=" * 145)
    print("Partition similarity summary")
    print("=" * 145)

    header = (
        f"{'Graph':<9}"
        f"{'Strategy':<12}"
        f"{'Unique':>8}"
        f"{'Pair ARI':>11}"
        f"{'Min ARI':>10}"
        f"{'Max ARI':>10}"
        f"{'Mean Q':>11}"
        f"{'Best Q':>11}"
        f"{'BestQ ARI':>11}"
        f"{'Best ARI':>11}"
        f"{'ARI gap':>10}"
        f"{'Q-ARI rho':>11}"
    )

    print(header)
    print("-" * len(header))

    metric_names = [
        "unique",
        "pairwise_mean",
        "pairwise_min",
        "pairwise_max",
        "mean_q",
        "best_q",
        "best_q_ari",
        "best_ari",
        "ari_gap",
    ]

    for graph_name in GRAPH_TYPES:
        for strategy in STRATEGIES:
            selected = [
                result["analysis"]
                for result in results
                if result["graph"] == graph_name
                and result["strategy"] == strategy
            ]

            means = {
                name: statistics.mean(
                    item[name] for item in selected
                )
                for name in metric_names
            }

            correlations = [
                item["q_ari_correlation"]
                for item in selected
                if item["q_ari_correlation"] is not None
            ]

            mean_correlation = (
                statistics.mean(correlations)
                if correlations
                else float("nan")
            )

            print(
                f"{graph_name:<9}"
                f"{strategy:<12}"
                f"{means['unique']:>8.2f}"
                f"{means['pairwise_mean']:>11.5f}"
                f"{means['pairwise_min']:>10.5f}"
                f"{means['pairwise_max']:>10.5f}"
                f"{means['mean_q']:>11.5f}"
                f"{means['best_q']:>11.5f}"
                f"{means['best_q_ari']:>11.5f}"
                f"{means['best_ari']:>11.5f}"
                f"{means['ari_gap']:>10.5f}"
                f"{mean_correlation:>11.5f}"
            )

        print("-" * len(header))

    # --------------------------------------------------------
    # Detailed interpretation data
    # --------------------------------------------------------

    print()
    print("=" * 110)
    print("Per-graph Q versus ARI correlation")
    print("=" * 110)

    for graph_name in GRAPH_TYPES:
        for strategy in STRATEGIES:
            selected = [
                result
                for result in results
                if result["graph"] == graph_name
                and result["strategy"] == strategy
            ]

            valid = [
                result["analysis"]["q_ari_correlation"]
                for result in selected
                if result["analysis"]["q_ari_correlation"]
                is not None
            ]

            print()
            print(f"{graph_name} / {strategy}")
            print(
                f"Valid correlations: "
                f"{len(valid)}/{len(selected)}"
            )

            if valid:
                print(
                    f"Mean Spearman rho : "
                    f"{statistics.mean(valid):.5f}"
                )
                print(
                    f"Min rho           : "
                    f"{min(valid):.5f}"
                )
                print(
                    f"Max rho           : "
                    f"{max(valid):.5f}"
                )

    print()
    print("=" * 100)
    print("Experiment completed")
    print("=" * 100)


if __name__ == "__main__":
    run_experiment()
