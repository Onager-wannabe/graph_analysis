
import statistics
import time
from collections import Counter

import networkx as nx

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

def partition_signature(partition):
    """Create a canonical, hashable partition representation."""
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


def calculate_ari(partition, labels):
    from sklearn.metrics import adjusted_rand_score

    nodes = sorted(labels)

    true_labels = [labels[node] for node in nodes]

    predicted = {}

    for community_id, community in enumerate(partition):
        for node in community:
            predicted[node] = community_id

    predicted_labels = [
        predicted[node]
        for node in nodes
    ]

    return adjusted_rand_score(
        true_labels,
        predicted_labels,
    )


# ------------------------------------------------------------
# Run candidates
# ------------------------------------------------------------

def run_candidates(
    graph,
    nx_graph,
    labels,
    strategy,
    graph_index,
):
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

        q = calculate_q(nx_graph, partition)
        ari = calculate_ari(partition, labels)

        candidates.append({
            "partition": partition,
            "signature": partition_signature(partition),
            "q": q,
            "ari": ari,
            "time_ms": elapsed,
        })

    return candidates


# ------------------------------------------------------------
# Analyse one graph
# ------------------------------------------------------------

def analyse_candidates(candidates):
    signatures = [
        candidate["signature"]
        for candidate in candidates
    ]

    frequencies = Counter(signatures)

    q_values = [
        candidate["q"]
        for candidate in candidates
    ]

    ari_values = [
        candidate["ari"]
        for candidate in candidates
    ]

    best_index = max(
        range(len(candidates)),
        key=lambda i: candidates[i]["q"],
    )

    best = candidates[best_index]

    best_signature_frequency = frequencies[
        best["signature"]
    ]

    most_common_signature, most_common_count = (
        frequencies.most_common(1)[0]
    )

    most_common_candidate = next(
        candidate
        for candidate in candidates
        if candidate["signature"] == most_common_signature
    )

    return {
        "unique": len(frequencies),
        "modal_frequency": most_common_count,
        "best_frequency": best_signature_frequency,
        "q_mean": statistics.mean(q_values),
        "q_std": statistics.pstdev(q_values),
        "q_min": min(q_values),
        "q_max": max(q_values),
        "q_range": max(q_values) - min(q_values),
        "ari_mean": statistics.mean(ari_values),
        "ari_std": statistics.pstdev(ari_values),
        "best_q": best["q"],
        "best_ari": best["ari"],
        "modal_q": most_common_candidate["q"],
        "modal_ari": most_common_candidate["ari"],
        "best_communities": len(best["partition"]),
        "total_time_ms": sum(
            candidate["time_ms"]
            for candidate in candidates
        ),
        "best_signature": best["signature"],
    }


# ------------------------------------------------------------
# Convergence / best-so-far analysis
# ------------------------------------------------------------

def analyse_progress(candidates):
    best_q = float("-inf")
    best_candidate = None

    checkpoints = {}

    for i, candidate in enumerate(candidates, start=1):
        if candidate["q"] > best_q:
            best_q = candidate["q"]
            best_candidate = candidate

        if i in (1, 2, 5, 10, 15, 20):
            checkpoints[i] = {
                "q": best_candidate["q"],
                "ari": best_candidate["ari"],
            }

    return checkpoints


# ------------------------------------------------------------
# Main experiment
# ------------------------------------------------------------

def run_experiment():
    results = []

    print("=" * 90)
    print("Louvain candidate variation experiment")
    print("=" * 90)
    print(f"Nodes          : {sum(N_GROUPS)}")
    print(f"Graphs/type    : {len(GRAPH_SEEDS)}")
    print(f"Strategies     : {STRATEGIES}")
    print(f"Restarts       : {RESTARTS}")
    print(f"Resolution     : {RESOLUTION}")

    total_graphs = (
        len(GRAPH_TYPES) * len(GRAPH_SEEDS)
    )

    graph_counter = 0

    for graph_name, (p_in, p_out) in GRAPH_TYPES.items():
        print()
        print("=" * 90)
        print(
            f"{graph_name}: "
            f"p_in={p_in}, p_out={p_out}"
        )
        print("=" * 90)

        for graph_seed in GRAPH_SEEDS:
            graph_counter += 1

            nx_graph, graph, labels = make_graph(
                p_in,
                p_out,
                seed=42 + graph_seed,
            )

            for strategy in STRATEGIES:
                candidates = run_candidates(
                    graph,
                    nx_graph,
                    labels,
                    strategy,
                    graph_index=graph_counter,
                )

                analysis = analyse_candidates(candidates)
                progress = analyse_progress(candidates)

                results.append({
                    "graph": graph_name,
                    "graph_seed": graph_seed,
                    "strategy": strategy,
                    "analysis": analysis,
                    "progress": progress,
                })

            print(
                f"Graph {graph_counter:2d}/{total_graphs} "
                f"completed"
            )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print()
    print("=" * 125)
    print("Candidate variation summary")
    print("=" * 125)

    header = (
        f"{'Graph':<9}"
        f"{'Strategy':<12}"
        f"{'Unique':>9}"
        f"{'Modal freq':>12}"
        f"{'Best freq':>11}"
        f"{'Mean Q':>11}"
        f"{'Std Q':>10}"
        f"{'Q range':>11}"
        f"{'Best Q':>11}"
        f"{'Best ARI':>11}"
        f"{'Time ms':>11}"
    )

    print(header)
    print("-" * len(header))

    for graph_name in GRAPH_TYPES:
        for strategy in STRATEGIES:
            selected = [
                result["analysis"]
                for result in results
                if result["graph"] == graph_name
                and result["strategy"] == strategy
            ]

            def mean(key):
                return statistics.mean(
                    item[key] for item in selected
                )

            print(
                f"{graph_name:<9}"
                f"{strategy:<12}"
                f"{mean('unique'):>9.2f}"
                f"{mean('modal_frequency'):>12.2f}"
                f"{mean('best_frequency'):>11.2f}"
                f"{mean('q_mean'):>11.5f}"
                f"{mean('q_std'):>10.5f}"
                f"{mean('q_range'):>11.5f}"
                f"{mean('best_q'):>11.5f}"
                f"{mean('best_ari'):>11.5f}"
                f"{mean('total_time_ms'):>11.2f}"
            )

        print("-" * len(header))

    # --------------------------------------------------------
    # Best-so-far progression
    # --------------------------------------------------------

    print()
    print("=" * 110)
    print("Best-so-far progression")
    print("=" * 110)

    checkpoints = (1, 2, 5, 10, 15, 20)

    for graph_name in GRAPH_TYPES:
        for strategy in STRATEGIES:
            selected = [
                result
                for result in results
                if result["graph"] == graph_name
                and result["strategy"] == strategy
            ]

            print()
            print(f"{graph_name} / {strategy}")
            print(
                f"{'Runs':>6}"
                f"{'Mean best Q':>16}"
                f"{'Mean best ARI':>17}"
            )
            print("-" * 39)

            for checkpoint in checkpoints:
                q_values = [
                    result["progress"][checkpoint]["q"]
                    for result in selected
                ]

                ari_values = [
                    result["progress"][checkpoint]["ari"]
                    for result in selected
                ]

                print(
                    f"{checkpoint:>6}"
                    f"{statistics.mean(q_values):>16.5f}"
                    f"{statistics.mean(ari_values):>17.5f}"
                )

    # --------------------------------------------------------
    # Partition recurrence
    # --------------------------------------------------------

    print()
    print("=" * 110)
    print("Best partition recurrence")
    print("=" * 110)

    for graph_name in GRAPH_TYPES:
        for strategy in STRATEGIES:
            selected = [
                result["analysis"]
                for result in results
                if result["graph"] == graph_name
                and result["strategy"] == strategy
            ]

            best_frequencies = [
                item["best_frequency"]
                for item in selected
            ]

            modal_frequencies = [
                item["modal_frequency"]
                for item in selected
            ]

            print(
                f"{graph_name:<9} {strategy:<12}"
                f"Best partition frequency:"
                f" {statistics.mean(best_frequencies):5.2f}/20"
                f" | Most common frequency:"
                f" {statistics.mean(modal_frequencies):5.2f}/20"
            )

    print()
    print("=" * 90)
    print("Experiment completed")
    print("=" * 90)


if __name__ == "__main__":
    run_experiment()
