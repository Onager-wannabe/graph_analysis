
import statistics
import time
from itertools import combinations

import networkx as nx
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

RESTARTS = 20

RESOLUTION = 0.75

CONSENSUS_THRESHOLDS = [0.40, 0.50, 0.60]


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

    return [predicted[node] for node in nodes]


def partition_signature(partition):
    return tuple(sorted(
        tuple(sorted(community))
        for community in partition
    ))


def calculate_ari(partition, true_labels, nodes):
    true = [true_labels[node] for node in nodes]

    predicted = partition_to_labels(
        partition,
        nodes,
    )

    return adjusted_rand_score(true, predicted)


def calculate_q(nx_graph, partition):
    return nx.community.modularity(
        nx_graph,
        partition,
        weight="weight",
        resolution=RESOLUTION,
    )


# ------------------------------------------------------------
# Generate Louvain candidates
# ------------------------------------------------------------

def generate_candidates(
    graph,
    nx_graph,
    true_labels,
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
            order_strategy="shuffled",
            seed=seed,
        )

        elapsed = (
            time.perf_counter() - start
        ) * 1000.0

        candidates.append({
            "partition": partition,
            "labels": partition_to_labels(
                partition,
                nodes,
            ),
            "signature": partition_signature(
                partition
            ),
            "q": calculate_q(
                nx_graph,
                partition,
            ),
            "ari": calculate_ari(
                partition,
                true_labels,
                nodes,
            ),
            "time_ms": elapsed,
        })

    return candidates


# ------------------------------------------------------------
# Co-association counts
# ------------------------------------------------------------

def calculate_coassociation(candidates):
    """
    Count how often each node pair belongs
    to the same community.
    """

    counts = {}

    for candidate in candidates:
        for community in candidate["partition"]:
            for u, v in combinations(
                sorted(community),
                2,
            ):
                pair = (u, v)
                counts[pair] = counts.get(pair, 0) + 1

    return counts


# ------------------------------------------------------------
# Build consensus graph
# ------------------------------------------------------------

def build_consensus_graph(
    nodes,
    coassociation,
    threshold,
):
    graph = GraphToolkit()

    for node in nodes:
        graph.add_node(node)

    edge_count = 0

    for (u, v), count in coassociation.items():
        weight = count / RESTARTS

        if weight >= threshold:
            graph.add_edge(
                u,
                v,
                weight=weight,
            )
            edge_count += 1

    return graph, edge_count


# ------------------------------------------------------------
# Run consensus Louvain
# ------------------------------------------------------------

def run_consensus(
    nodes,
    coassociation,
    threshold,
):
    consensus_graph, edge_count = build_consensus_graph(
        nodes,
        coassociation,
        threshold,
    )

    start = time.perf_counter()

    partition = louvain_communities(
        consensus_graph,
        resolution=RESOLUTION,
        order_strategy="original",
    )

    elapsed = (
        time.perf_counter() - start
    ) * 1000.0

    return {
        "partition": partition,
        "edge_count": edge_count,
        "time_ms": elapsed,
    }


# ------------------------------------------------------------
# Stability against candidate partitions
# ------------------------------------------------------------

def mean_similarity_to_candidates(
    partition,
    candidates,
    nodes,
):
    labels = partition_to_labels(
        partition,
        nodes,
    )

    similarities = []

    for candidate in candidates:
        similarities.append(
            adjusted_rand_score(
                labels,
                candidate["labels"],
            )
        )

    return statistics.mean(similarities)


# ------------------------------------------------------------
# Analyse one graph
# ------------------------------------------------------------

def analyse_one_graph(
    graph,
    nx_graph,
    true_labels,
    graph_index,
):
    nodes = sorted(nx_graph.nodes)

    original_partition = louvain_communities(
        graph,
        resolution=RESOLUTION,
        order_strategy="original",
    )

    original = {
        "partition": original_partition,
        "q": calculate_q(nx_graph, original_partition),
        "ari": calculate_ari(
            original_partition,
            true_labels,
            nodes,
        ),
    }

    candidates = generate_candidates(
        graph,
        nx_graph,
        true_labels,
        graph_index,
    )

    best_candidate = max(
        candidates,
        key=lambda item: item["q"],
    )

    coassociation = calculate_coassociation(
        candidates
    )

    results = []

    for method, partition in [
        ("original", original["partition"]),
        ("best_q", best_candidate["partition"]),
    ]:
        results.append({
            "method": method,
            "threshold": None,
            "partition": partition,
            "q": calculate_q(nx_graph, partition),
            "ari": calculate_ari(
                partition,
                true_labels,
                nodes,
            ),
            "similarity": mean_similarity_to_candidates(
                partition,
                candidates,
                nodes,
            ),
            "edges": None,
            "time_ms": None,
        })

    for threshold in CONSENSUS_THRESHOLDS:
        consensus = run_consensus(
            nodes,
            coassociation,
            threshold,
        )

        partition = consensus["partition"]

        results.append({
            "method": "consensus",
            "threshold": threshold,
            "partition": partition,
            "q": calculate_q(nx_graph, partition),
            "ari": calculate_ari(
                partition,
                true_labels,
                nodes,
            ),
            "similarity": mean_similarity_to_candidates(
                partition,
                candidates,
                nodes,
            ),
            "edges": consensus["edge_count"],
            "time_ms": consensus["time_ms"],
        })

    return {
        "original": original,
        "best_candidate": best_candidate,
        "candidates": candidates,
        "results": results,
    }


# ------------------------------------------------------------
# Main experiment
# ------------------------------------------------------------

def run_experiment():
    all_results = []

    total_graphs = (
        len(GRAPH_TYPES) * len(GRAPH_SEEDS)
    )

    graph_counter = 0

    print("=" * 100)
    print("Louvain consensus clustering experiment")
    print("=" * 100)
    print(f"Nodes          : {sum(N_GROUPS)}")
    print(f"Graphs/type    : {len(GRAPH_SEEDS)}")
    print(f"Restarts       : {RESTARTS}")
    print(f"Resolution     : {RESOLUTION}")
    print(f"Thresholds     : {CONSENSUS_THRESHOLDS}")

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

            analysis = analyse_one_graph(
                graph,
                nx_graph,
                true_labels,
                graph_counter,
            )

            for result in analysis["results"]:
                all_results.append({
                    "graph": graph_name,
                    "graph_seed": graph_seed,
                    **result,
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
    print("Consensus comparison")
    print("=" * 125)

    header = (
        f"{'Graph':<9}"
        f"{'Method':<13}"
        f"{'Threshold':>10}"
        f"{'Mean Q':>11}"
        f"{'Mean ARI':>11}"
        f"{'Mean comm.':>12}"
        f"{'Similarity':>12}"
        f"{'Edges':>10}"
        f"{'Time ms':>11}"
    )

    print(header)
    print("-" * len(header))

    methods = [
        ("original", None),
        ("best_q", None),
    ]

    methods.extend(
        ("consensus", threshold)
        for threshold in CONSENSUS_THRESHOLDS
    )

    for graph_name in GRAPH_TYPES:
        for method, threshold in methods:
            selected = [
                result
                for result in all_results
                if result["graph"] == graph_name
                and result["method"] == method
                and result["threshold"] == threshold
            ]

            mean_q = statistics.mean(
                item["q"] for item in selected
            )

            mean_ari = statistics.mean(
                item["ari"] for item in selected
            )

            mean_communities = statistics.mean(
                len(item["partition"])
                for item in selected
            )

            mean_similarity = statistics.mean(
                item["similarity"]
                for item in selected
            )

            edge_values = [
                item["edges"]
                for item in selected
                if item["edges"] is not None
            ]

            time_values = [
                item["time_ms"]
                for item in selected
                if item["time_ms"] is not None
            ]

            mean_edges = (
                statistics.mean(edge_values)
                if edge_values else 0
            )

            mean_time = (
                statistics.mean(time_values)
                if time_values else 0
            )

            threshold_text = (
                f"{threshold:.2f}"
                if threshold is not None
                else "-"
            )

            print(
                f"{graph_name:<9}"
                f"{method:<13}"
                f"{threshold_text:>10}"
                f"{mean_q:>11.5f}"
                f"{mean_ari:>11.5f}"
                f"{mean_communities:>12.2f}"
                f"{mean_similarity:>12.5f}"
                f"{mean_edges:>10.1f}"
                f"{mean_time:>11.2f}"
            )

        print("-" * len(header))

    # --------------------------------------------------------
    # Best Q versus consensus
    # --------------------------------------------------------

    print()
    print("=" * 110)
    print("Consensus improvement over best-Q candidate")
    print("=" * 110)

    for graph_name in GRAPH_TYPES:
        print()
        print(graph_name)

        baseline = [
            item
            for item in all_results
            if item["graph"] == graph_name
            and item["method"] == "best_q"
        ]

        for threshold in CONSENSUS_THRESHOLDS:
            consensus = [
                item
                for item in all_results
                if item["graph"] == graph_name
                and item["method"] == "consensus"
                and item["threshold"] == threshold
            ]

            q_deltas = [
                c["q"] - b["q"]
                for b, c in zip(baseline, consensus)
            ]

            ari_deltas = [
                c["ari"] - b["ari"]
                for b, c in zip(baseline, consensus)
            ]

            q_improved = sum(
                delta > 1e-12
                for delta in q_deltas
            )

            ari_improved = sum(
                delta > 1e-12
                for delta in ari_deltas
            )

            print(
                f"Threshold {threshold:.2f}: "
                f"Delta Q={statistics.mean(q_deltas):+.5f}, "
                f"Delta ARI={statistics.mean(ari_deltas):+.5f}, "
                f"Q improved={q_improved:2d}/20, "
                f"ARI improved={ari_improved:2d}/20"
            )

    print()
    print("=" * 100)
    print("Experiment completed")
    print("=" * 100)


if __name__ == "__main__":
    run_experiment()
