
from collections import defaultdict
from itertools import combinations
from time import perf_counter

import networkx as nx
from sklearn.metrics import adjusted_rand_score

from graph_analysis.graph_toolkit import GraphToolkit
from graph_analysis.algorithms.community import louvain_communities


# ---------------------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------------------

N_GROUPS = [300, 300]
N_NODES = sum(N_GROUPS)

GRAPH_TYPES = {
    "Medium": (0.06, 0.02),
    "Hard": (0.04, 0.025),
}

GRAPH_SEEDS = list(range(42, 62))

RESTARTS = 40
OLD_RESTARTS = 20

RESOLUTION = 0.75

THRESHOLDS = [
    0.400,
    0.425,
    0.450,
    0.475,
    0.500,
    0.525,
    0.550,
    0.575,
    0.600,
    0.625,
    0.650,
]


# ---------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------

def planted_labels():
    return (
        [0] * N_GROUPS[0]
        + [1] * N_GROUPS[1]
    )


def partition_labels(partition):
    labels = [None] * N_NODES

    for community_id, community in enumerate(partition):
        for node in community:
            labels[node] = community_id

    if any(label is None for label in labels):
        raise ValueError("Partition does not contain every graph node.")

    return labels


def calculate_ari(partition, true_labels):
    return adjusted_rand_score(
        true_labels,
        partition_labels(partition),
    )


def calculate_q(nx_graph, partition):
    return nx.algorithms.community.modularity(
        nx_graph,
        partition,
        weight="weight",
        resolution=RESOLUTION,
    )


def make_toolkit(nx_graph):
    graph = GraphToolkit(directed=False)

    graph.add_nodes_from(nx_graph.nodes()) if hasattr(
        graph, "add_nodes_from"
    ) else None

    # GraphToolkit does not necessarily expose add_nodes_from.
    # Add nodes individually to keep the conversion independent
    # of NetworkX-specific wrapper methods.
    for node in nx_graph.nodes():
        if not graph.has_node(node):
            graph.add_node(node)

    for u, v, data in nx_graph.edges(data=True):
        graph.add_edge(
            u,
            v,
            weight=data.get("weight", 1.0),
        )

    return graph


def consensus_graph_from_counts(nodes, counts, threshold):
    graph = GraphToolkit(directed=False)

    for node in nodes:
        graph.add_node(node)

    for (u, v), count in counts.items():
        frequency = count / RESTARTS

        if frequency >= threshold:
            graph.add_edge(
                u,
                v,
                weight=frequency,
            )

    return graph


# ---------------------------------------------------------------------
# Candidate generation
# ---------------------------------------------------------------------

def candidate_seed(graph_index, run):
    """
    Preserve the old 20-run seed sequence.

    Runs 0-19 use the same seeds as the previous experiment.
    Runs 20-39 use a separate seed range.
    """
    if run < OLD_RESTARTS:
        return 100000 + graph_index * OLD_RESTARTS + run

    return (
        1000000
        + graph_index * OLD_RESTARTS
        + (run - OLD_RESTARTS)
    )


def generate_candidates(graph, graph_index):
    candidates = []

    for run in range(RESTARTS):
        partition = louvain_communities(
            graph,
            resolution=RESOLUTION,
            order_strategy="shuffled",
            seed=candidate_seed(graph_index, run),
        )

        candidates.append(partition)

    return candidates


# ---------------------------------------------------------------------
# Co-association matrix
# ---------------------------------------------------------------------

def calculate_coassociation_counts(candidates):
    counts = defaultdict(int)

    for partition in candidates:
        for community in partition:
            members = sorted(community)

            for u, v in combinations(members, 2):
                counts[(u, v)] += 1

    return counts


# ---------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------

def run_experiment():
    true_labels = planted_labels()

    results = {
        graph_type: defaultdict(list)
        for graph_type in GRAPH_TYPES
    }

    total_graphs = len(GRAPH_TYPES) * len(GRAPH_SEEDS)
    graph_counter = 0

    print("=" * 110)
    print("Louvain fine-grained consensus threshold experiment")
    print("=" * 110)
    print(f"Nodes          : {N_NODES}")
    print(f"Graphs/type    : {len(GRAPH_SEEDS)}")
    print(f"Restarts       : {RESTARTS}")
    print(f"Old baseline   : {OLD_RESTARTS}")
    print(f"Resolution     : {RESOLUTION}")
    print(f"Thresholds     : {THRESHOLDS}")
    print()

    for graph_type, (p_in, p_out) in GRAPH_TYPES.items():
        print("=" * 110)
        print(
            f"{graph_type}: "
            f"p_in={p_in}, p_out={p_out}"
        )
        print("=" * 110)

        for graph_index, graph_seed in enumerate(GRAPH_SEEDS):
            graph_counter += 1

            nx_graph = nx.random_partition_graph(
                N_GROUPS,
                p_in,
                p_out,
                seed=graph_seed,
            )

            graph = make_toolkit(nx_graph)

            # ---------------------------------------------------------
            # Original deterministic Louvain
            # ---------------------------------------------------------

            original_partition = louvain_communities(
                graph,
                resolution=RESOLUTION,
                order_strategy="original",
            )

            original_q = calculate_q(
                nx_graph,
                original_partition,
            )

            original_ari = calculate_ari(
                original_partition,
                true_labels,
            )

            results[graph_type]["original_q"].append(original_q)
            results[graph_type]["original_ari"].append(original_ari)
            results[graph_type]["original_communities"].append(
                len(original_partition)
            )

            # ---------------------------------------------------------
            # Generate 40 shuffled candidates
            # ---------------------------------------------------------

            candidates = generate_candidates(
                graph,
                graph_index,
            )

            candidate_metrics = []

            for partition in candidates:
                q = calculate_q(nx_graph, partition)
                ari = calculate_ari(partition, true_labels)

                candidate_metrics.append({
                    "partition": partition,
                    "q": q,
                    "ari": ari,
                })

            best_q_20 = max(
                candidate_metrics[:OLD_RESTARTS],
                key=lambda item: item["q"],
            )

            best_q_40 = max(
                candidate_metrics,
                key=lambda item: item["q"],
            )

            for suffix, candidate in (
                ("best_q_20", best_q_20),
                ("best_q_40", best_q_40),
            ):
                results[graph_type][f"{suffix}_q"].append(
                    candidate["q"]
                )
                results[graph_type][f"{suffix}_ari"].append(
                    candidate["ari"]
                )
                results[graph_type][f"{suffix}_communities"].append(
                    len(candidate["partition"])
                )

            # ---------------------------------------------------------
            # Co-association counts
            # ---------------------------------------------------------

            counts = calculate_coassociation_counts(candidates)

            # ---------------------------------------------------------
            # Consensus at each threshold
            # ---------------------------------------------------------

            for threshold in THRESHOLDS:
                build_start = perf_counter()

                consensus_graph = consensus_graph_from_counts(
                    nx_graph.nodes(),
                    counts,
                    threshold,
                )

                build_ms = (
                    perf_counter() - build_start
                ) * 1000.0

                louvain_start = perf_counter()

                consensus_partition = louvain_communities(
                    consensus_graph,
                    resolution=RESOLUTION,
                    order_strategy="original",
                )

                louvain_ms = (
                    perf_counter() - louvain_start
                ) * 1000.0

                q = calculate_q(
                    nx_graph,
                    consensus_partition,
                )

                ari = calculate_ari(
                    consensus_partition,
                    true_labels,
                )

                edge_count = consensus_graph.number_of_edges()

                max_edges = N_NODES * (N_NODES - 1) / 2
                density = edge_count / max_edges

                key = f"consensus_{threshold:.3f}"

                results[graph_type][f"{key}_q"].append(q)
                results[graph_type][f"{key}_ari"].append(ari)
                results[graph_type][f"{key}_communities"].append(
                    len(consensus_partition)
                )
                results[graph_type][f"{key}_edges"].append(edge_count)
                results[graph_type][f"{key}_density"].append(density)
                results[graph_type][f"{key}_build_ms"].append(build_ms)
                results[graph_type][f"{key}_louvain_ms"].append(
                    louvain_ms
                )

            print(
                f"Graph {graph_counter:2d}/{total_graphs} completed"
            )

    # -----------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------

    def mean(values):
        return sum(values) / len(values) if values else 0.0

    print()
    print("=" * 145)
    print("Fine-grained consensus comparison")
    print("=" * 145)

    print(
        f"{'Graph':<8}"
        f"{'Method':<17}"
        f"{'Threshold':>10}"
        f"{'Mean Q':>11}"
        f"{'Mean ARI':>11}"
        f"{'Communities':>13}"
        f"{'Edges':>12}"
        f"{'Density %':>11}"
        f"{'Build ms':>11}"
        f"{'Louvain ms':>12}"
    )
    print("-" * 145)

    for graph_type in GRAPH_TYPES:
        data = results[graph_type]

        methods = [
            ("original", "Original", None),
            ("best_q_20", "Best Q (20)", None),
            ("best_q_40", "Best Q (40)", None),
        ]

        for threshold in THRESHOLDS:
            methods.append((
                f"consensus_{threshold:.3f}",
                "Consensus",
                threshold,
            ))

        for key, label, threshold in methods:
            q_values = data[f"{key}_q"]
            ari_values = data[f"{key}_ari"]
            community_values = data[f"{key}_communities"]

            if threshold is None:
                edges = 0.0
                density = 0.0
                build_ms = 0.0
                louvain_ms = 0.0
                threshold_text = "-"
            else:
                edges = mean(data[f"{key}_edges"])
                density = mean(data[f"{key}_density"]) * 100.0
                build_ms = mean(data[f"{key}_build_ms"])
                louvain_ms = mean(data[f"{key}_louvain_ms"])
                threshold_text = f"{threshold:.3f}"

            print(
                f"{graph_type:<8}"
                f"{label:<17}"
                f"{threshold_text:>10}"
                f"{mean(q_values):>11.5f}"
                f"{mean(ari_values):>11.5f}"
                f"{mean(community_values):>13.2f}"
                f"{edges:>12.1f}"
                f"{density:>11.2f}"
                f"{build_ms:>11.2f}"
                f"{louvain_ms:>12.2f}"
            )

        print("-" * 145)

    # -----------------------------------------------------------------
    # Improvement over best-Q with 40 candidates
    # -----------------------------------------------------------------

    print()
    print("=" * 120)
    print("Consensus improvement over best-Q (40 candidates)")
    print("=" * 120)

    for graph_type in GRAPH_TYPES:
        data = results[graph_type]

        baseline_q = data["best_q_40_q"]
        baseline_ari = data["best_q_40_ari"]

        print()
        print(graph_type)

        print(
            f"{'Threshold':>10}"
            f"{'Delta Q':>12}"
            f"{'Delta ARI':>12}"
            f"{'Q improved':>14}"
            f"{'ARI improved':>16}"
            f"{'Both improved':>16}"
        )
        print("-" * 85)

        for threshold in THRESHOLDS:
            key = f"consensus_{threshold:.3f}"

            consensus_q = data[f"{key}_q"]
            consensus_ari = data[f"{key}_ari"]

            delta_q = [
                q - base
                for q, base in zip(consensus_q, baseline_q)
            ]

            delta_ari = [
                ari - base
                for ari, base in zip(consensus_ari, baseline_ari)
            ]

            q_improved = sum(
                q > base + 1e-12
                for q, base in zip(consensus_q, baseline_q)
            )

            ari_improved = sum(
                ari > base + 1e-12
                for ari, base in zip(consensus_ari, baseline_ari)
            )

            both_improved = sum(
                q > base_q + 1e-12
                and ari > base_ari_value + 1e-12
                for q, base_q, ari, base_ari_value in zip(
                    consensus_q,
                    baseline_q,
                    consensus_ari,
                    baseline_ari,
                )
            )

            print(
                f"{threshold:>10.3f}"
                f"{mean(delta_q):>12.5f}"
                f"{mean(delta_ari):>12.5f}"
                f"{q_improved:>11d}/20"
                f"{ari_improved:>13d}/20"
                f"{both_improved:>13d}/20"
            )

    print()
    print("=" * 110)
    print("Experiment completed")
    print("=" * 110)


if __name__ == "__main__":
    run_experiment()
