
import random
import statistics
from collections import Counter

import networkx as nx

from sklearn.metrics import adjusted_rand_score

from graph_analysis.graph_toolkit import GraphToolkit
from graph_analysis.algorithms.community import louvain_communities


# ============================================================
# Configuration
# ============================================================

N = 600
P_IN = 0.06
P_OUT = 0.02

GRAPH_SEED = 42
RESOLUTION = 0.75
RUNS = 30


# ============================================================
# Graph generation
# ============================================================

def create_graph(n, p_in, p_out, seed):
    """
    Create one graph with two planted communities.
    """

    nx_graph = nx.random_partition_graph(
        [n // 2, n - n // 2],
        p_in,
        p_out,
        seed=seed,
    )

    graph = GraphToolkit(directed=False)

    graph.graph.add_nodes_from(
        nx_graph.nodes(data=True)
    )

    graph.graph.add_edges_from(
        nx_graph.edges(data=True)
    )

    ground_truth = [
        set(range(n // 2)),
        set(range(n // 2, n)),
    ]

    return graph, ground_truth


# ============================================================
# Reordering
# ============================================================

def reorder_graph(nx_graph, seed):
    """
    Create an equivalent graph with shuffled node and edge
    insertion order.

    The graph structure and edge attributes are preserved.
    """

    rng = random.Random(seed)

    nodes = list(nx_graph.nodes(data=True))
    edges = list(nx_graph.edges(data=True))

    rng.shuffle(nodes)
    rng.shuffle(edges)

    result = GraphToolkit(directed=False)

    # Insert nodes in shuffled order.
    result.graph.add_nodes_from(nodes)

    # Insert edges in shuffled order.
    result.graph.add_edges_from(
        (u, v, dict(attributes))
        for u, v, attributes in edges
    )

    return result


# ============================================================
# Evaluation helpers
# ============================================================

def partition_signature(communities):
    """
    Canonical representation of a partition.

    Independent of the ordering of communities and nodes.
    """

    return frozenset(
        frozenset(community)
        for community in communities
    )


def calculate_ari(communities, ground_truth, nodes):
    """
    Calculate Adjusted Rand Index against planted groups.
    """

    true_labels = {}

    for index, community in enumerate(ground_truth):
        for node in community:
            true_labels[node] = index

    predicted_labels = {}

    for index, community in enumerate(communities):
        for node in community:
            predicted_labels[node] = index

    y_true = [
        true_labels[node]
        for node in nodes
    ]

    y_pred = [
        predicted_labels[node]
        for node in nodes
    ]

    return adjusted_rand_score(y_true, y_pred)


def calculate_modularity(nx_graph, communities, resolution):
    """
    Calculate modularity using NetworkX.
    """

    return nx.community.modularity(
        nx_graph,
        communities,
        weight="weight",
        resolution=resolution,
    )

def signature_to_labels(signature, nodes):
    """Convert a partition signature to node labels."""

    labels = {}

    for index, community in enumerate(signature):
        for node in community:
            labels[node] = index

    return [labels[node] for node in nodes]


def compare_partitions(results, nodes):
    """Compare all unique partitions pairwise."""

    unique_signatures = sorted(
        {r["signature"] for r in results},
        key=lambda sig: tuple(
            sorted(tuple(sorted(c)) for c in sig)
        ),
    )

    print()
    print("=" * 75)
    print("Pairwise partition comparison")
    print("=" * 75)

    print("ARI between partitions:")

    for i, first in enumerate(unique_signatures):
        row = []

        labels_first = signature_to_labels(first, nodes)

        for second in unique_signatures:
            labels_second = signature_to_labels(second, nodes)

            ari = adjusted_rand_score(
                labels_first,
                labels_second,
            )

            row.append(f"{ari:.6f}")

        print(f"Partition {i + 1}: " + "  ".join(row))

    print()
    print("Community sizes:")

    for index, signature in enumerate(unique_signatures):
        sizes = sorted(
            len(community)
            for community in signature
        )

        print(f"Partition {index + 1}: {sizes}")

    return unique_signatures


from collections import Counter


def compare_node_assignments(results, nodes):
    """
    Find nodes whose community assignment changes
    between different insertion orders.

    The most frequently occurring partition is used
    as the reference partition.
    """

    signatures = [
        result["signature"]
        for result in results
    ]

    # Most frequently occurring partition.
    reference_signature, frequency = Counter(
        signatures
    ).most_common(1)[0]

    reference_communities = sorted(
        reference_signature,
        key=lambda c: min(c),
    )

    reference_labels = {}

    for label, community in enumerate(reference_communities):
        for node in community:
            reference_labels[node] = label

    disagreement_counts = Counter()
    total_disagreements = 0

    print()
    print("=" * 75)
    print("Node assignment sensitivity")
    print("=" * 75)

    print(
        f"Reference partition frequency: "
        f"{frequency}/{len(results)}"
    )

    for result in results:

        candidate_communities = sorted(
            result["signature"],
            key=lambda c: min(c),
        )

        candidate_labels = {}

        for label, community in enumerate(candidate_communities):
            for node in community:
                candidate_labels[node] = label

        # Find the best label alignment.
        direct_matches = sum(
            reference_labels[node] == candidate_labels[node]
            for node in nodes
        )

        swapped_matches = sum(
            reference_labels[node] != candidate_labels[node]
            for node in nodes
        )

        # For two communities, swapping labels is equivalent
        # to reversing all binary assignments.
        invert_labels = swapped_matches > direct_matches

        disagreements = []

        for node in nodes:
            candidate_label = candidate_labels[node]

            if invert_labels:
                candidate_label = 1 - candidate_label

            if candidate_label != reference_labels[node]:
                disagreement_counts[node] += 1
                disagreements.append(node)

        total_disagreements += len(disagreements)

        print(
            f"Seed {result['seed']:2d}: "
            f"{len(disagreements):3d} differing nodes"
        )

    print()
    print(f"Total node disagreements: {total_disagreements}")
    print(
        f"Nodes that ever changed community: "
        f"{len(disagreement_counts)}"
    )

    print()
    print("Most order-sensitive nodes:")
    print("Node       Different runs")

    for node, count in disagreement_counts.most_common(30):
        print(f"{node:4d}       {count:4d}/{len(results)}")

    print("=" * 75)

def analyse_sensitive_nodes(nx_graph):
    sensitive_nodes = [388, 305, 186, 61, 69]

    # random_partition_graph([300, 300], ...)
    # ger noderna 0–299 respektive 300–599.
    planted_group = {
        node: 0 if node < 300 else 1
        for node in nx_graph.nodes()
    }

    print("\n" + "=" * 85)
    print("Structural analysis of order-sensitive nodes")
    print("=" * 85)

    print(
        f"{'Node':>6} "
        f"{'Degree':>8} "
        f"{'Internal':>10} "
        f"{'External':>10} "
        f"{'External %':>12}"
    )

    for node in sensitive_nodes:
        own_group = planted_group[node]

        internal = 0
        external = 0

        for neighbour in nx_graph.neighbors(node):
            if planted_group[neighbour] == own_group:
                internal += 1
            else:
                external += 1

        degree = internal + external
        external_ratio = external / degree if degree else 0.0

        print(
            f"{node:6d} "
            f"{degree:8d} "
            f"{internal:10d} "
            f"{external:10d} "
            f"{100 * external_ratio:11.2f}%"
        )

    # Jämför med samtliga noder.
    ratios = []

    for node in nx_graph.nodes():
        own_group = planted_group[node]
        neighbours = list(nx_graph.neighbors(node))

        if not neighbours:
            continue

        external = sum(
            planted_group[n] != own_group
            for n in neighbours
        )

        ratios.append(external / len(neighbours))

    sensitive_ratios = []

    for node in sensitive_nodes:
        neighbours = list(nx_graph.neighbors(node))

        if not neighbours:
            continue

        external = sum(
            planted_group[n] != planted_group[node]
            for n in neighbours
        )

        sensitive_ratios.append(external / len(neighbours))

    print("\nExternal-neighbour ratio:")
    print(f"All nodes mean:       {sum(ratios) / len(ratios):.4f}")
    print(
        "Sensitive nodes mean: "
        f"{sum(sensitive_ratios) / len(sensitive_ratios):.4f}"
    )



def calculate_node_sensitivity(results, nodes):
    from collections import Counter

    # Extract partition signatures from result dictionaries.
    signatures = [
        result["signature"]
        for result in results
    ]

    reference_signature, frequency = Counter(
        signatures
    ).most_common(1)[0]

    if len(reference_signature) != 2:
        raise ValueError("This analysis expects exactly two communities.")

    def make_labels(signature):
        communities = sorted(
            signature,
            key=lambda community: min(community)
        )

        labels = {}

        for label, community in enumerate(communities):
            for node in community:
                labels[node] = label

        return labels

    reference_labels = make_labels(reference_signature)

    disagreements = {
        node: 0
        for node in nodes
    }

    for signature in signatures:
        candidate_labels = make_labels(signature)

        direct = sum(
            reference_labels[node] == candidate_labels[node]
            for node in nodes
        )

        swapped = sum(
            reference_labels[node] != candidate_labels[node]
            for node in nodes
        )

        if swapped > direct:
            candidate_labels = {
                node: 1 - label
                for node, label in candidate_labels.items()
            }

        for node in nodes:
            if reference_labels[node] != candidate_labels[node]:
                disagreements[node] += 1

    return disagreements, frequency


def analyse_order_sensitivity(nx_graph, results, nodes):
    from scipy.stats import spearmanr

    disagreements, reference_frequency = calculate_node_sensitivity(
        results, nodes
    )

    # The planted partition in random_partition_graph([300, 300], ...).
    planted_group = {
        node: 0 if node < 300 else 1
        for node in nodes
    }

    node_data = {}

    for node in nodes:
        neighbours = list(nx_graph.neighbors(node))

        degree = len(neighbours)

        external = sum(
            planted_group[neighbour] != planted_group[node]
            for neighbour in neighbours
        )

        external_ratio = external / degree if degree else 0.0

        node_data[node] = {
            "degree": degree,
            "external_ratio": external_ratio,
            "disagreements": disagreements[node],
            "sensitive": disagreements[node] > 0,
        }

    print("\n" + "=" * 85)
    print("ORDER SENSITIVITY ANALYSIS")
    print("=" * 85)

    print(f"Runs:                    {len(results)}")
    print(f"Reference partition:     {reference_frequency}/{len(results)}")
    print(
        "Sensitive nodes:         "
        f"{sum(d['sensitive'] for d in node_data.values())}/{len(nodes)}"
    )

    # ---------------------------------------------------------
    # 1. External-neighbour ratio bins
    # ---------------------------------------------------------

    ratio_bins = [
        (0.0, 0.1),
        (0.1, 0.2),
        (0.2, 0.3),
        (0.3, 0.4),
        (0.4, 0.5),
        (0.5, 0.6),
        (0.6, 1.01),
    ]

    print("\n" + "-" * 85)
    print("Sensitivity by external-neighbour ratio")
    print("-" * 85)

    print(
        f"{'External %':>14} "
        f"{'Nodes':>8} "
        f"{'Sensitive':>11} "
        f"{'Sensitive %':>13} "
        f"{'Mean degree':>13}"
    )

    for lower, upper in ratio_bins:
        group = [
            d for d in node_data.values()
            if lower <= d["external_ratio"] < upper
        ]

        if not group:
            continue

        count = len(group)
        sensitive = sum(d["sensitive"] for d in group)
        percentage = 100.0 * sensitive / count
        mean_degree = sum(d["degree"] for d in group) / count

        print(
            f"{lower * 100:5.0f}-{upper * 100:3.0f}%"
            f"{count:9d}"
            f"{sensitive:11d}"
            f"{percentage:12.2f}%"
            f"{mean_degree:13.2f}"
        )

    # ---------------------------------------------------------
    # 2. Degree bins
    # ---------------------------------------------------------

    degree_bins = [
        (0, 9),
        (10, 14),
        (15, 19),
        (20, 24),
        (25, 29),
        (30, 100000),
    ]

    print("\n" + "-" * 85)
    print("Sensitivity by node degree")
    print("-" * 85)

    print(
        f"{'Degree':>14} "
        f"{'Nodes':>8} "
        f"{'Sensitive':>11} "
        f"{'Sensitive %':>13} "
        f"{'Mean external %':>17}"
    )

    for lower, upper in degree_bins:
        group = [
            d for d in node_data.values()
            if lower <= d["degree"] <= upper
        ]

        if not group:
            continue

        count = len(group)
        sensitive = sum(d["sensitive"] for d in group)
        percentage = 100.0 * sensitive / count
        mean_external = (
            100.0 * sum(d["external_ratio"] for d in group) / count
        )

        print(
            f"{lower:5d}-{upper:<8d}"
            f"{count:8d}"
            f"{sensitive:11d}"
            f"{percentage:12.2f}%"
            f"{mean_external:16.2f}%"
        )

    # ---------------------------------------------------------
    # 3. Correlations
    # ---------------------------------------------------------

    ratios = [
        node_data[node]["external_ratio"]
        for node in nodes
    ]

    degrees = [
        node_data[node]["degree"]
        for node in nodes
    ]

    disagreement_counts = [
        node_data[node]["disagreements"]
        for node in nodes
    ]

    print("\n" + "-" * 85)
    print("Spearman rank correlations")
    print("-" * 85)

    for name, values in [
        ("External ratio vs disagreements", ratios),
        ("Degree vs disagreements", degrees),
    ]:
        result = spearmanr(values, disagreement_counts)

        print(
            f"{name:38s}: "
            f"rho={result.statistic: .4f}, "
            f"p={result.pvalue:.6f}"
        )

    # ---------------------------------------------------------
    # 4. Most sensitive nodes
    # ---------------------------------------------------------

    print("\n" + "-" * 85)
    print("Most sensitive nodes")
    print("-" * 85)

    print(
        f"{'Node':>6} "
        f"{'Disagreements':>14} "
        f"{'Degree':>8} "
        f"{'External %':>12}"
    )

    ordered = sorted(
        nodes,
        key=lambda node: node_data[node]["disagreements"],
        reverse=True,
    )

    for node in ordered[:15]:
        d = node_data[node]

        if d["disagreements"] == 0:
            break

        print(
            f"{node:6d} "
            f"{d['disagreements']:14d} "
            f"{d['degree']:8d} "
            f"{100 * d['external_ratio']:11.2f}%"
        )

    print("=" * 85)

# ============================================================
# Experiment
# ============================================================

def run_experiment():

    print("=" * 85)
    print("Louvain order sensitivity experiment")
    print("=" * 85)

    print(f"Nodes:       {N}")
    print(f"p_in:        {P_IN}")
    print(f"p_out:       {P_OUT}")
    print(f"Graph seed:  {GRAPH_SEED}")
    print(f"Resolution:  {RESOLUTION}")
    print(f"Runs:        {RUNS}")

    # Create the original graph exactly once.
    original_graph, ground_truth = create_graph(
        N,
        P_IN,
        P_OUT,
        GRAPH_SEED,
    )

    original_nx = original_graph.graph
    original_nodes = list(original_nx.nodes())

    print()
    print(f"Original nodes: {original_nx.number_of_nodes()}")
    print(f"Original edges: {original_nx.number_of_edges()}")

    results = []

    # --------------------------------------------------------
    # Run Louvain with different insertion orders.
    # --------------------------------------------------------

    for seed in range(RUNS):

        graph = reorder_graph(
            original_nx,
            seed,
        )

        communities = louvain_communities(
            graph,
            resolution=RESOLUTION,
        )

        ari = calculate_ari(
            communities,
            ground_truth,
            original_nodes,
        )

        q = calculate_modularity(
            original_nx,
            communities,
            RESOLUTION,
        )

        signature = partition_signature(communities)

        results.append({
            "seed": seed,
            "ari": ari,
            "q": q,
            "count": len(communities),
            "signature": signature,
        })

    # --------------------------------------------------------
    # Aggregate statistics.
    # --------------------------------------------------------

    ari_values = [r["ari"] for r in results]
    q_values = [r["q"] for r in results]

    unique_partitions = {
        r["signature"]
        for r in results
    }

    community_counts = Counter(
        r["count"]
        for r in results
    )

    print()
    print("-" * 85)
    print("Summary")
    print("-" * 85)

    print(f"Runs:                  {RUNS}")
    print(f"Unique partitions:     {len(unique_partitions)}")
    print(f"Community counts:      {dict(sorted(community_counts.items()))}")

    print()
    print("ARI:")
    print(f"  Mean:                {statistics.mean(ari_values):.6f}")
    print(f"  Std:                 {statistics.pstdev(ari_values):.6f}")
    print(f"  Min:                 {min(ari_values):.6f}")
    print(f"  Max:                 {max(ari_values):.6f}")

    print()
    print("Modularity:")
    print(f"  Mean:                {statistics.mean(q_values):.6f}")
    print(f"  Std:                 {statistics.pstdev(q_values):.6f}")
    print(f"  Min:                 {min(q_values):.6f}")
    print(f"  Max:                 {max(q_values):.6f}")

    # --------------------------------------------------------
    # Individual runs.
    # --------------------------------------------------------

    print()
    print("-" * 85)
    print("Individual runs")
    print("-" * 85)

    print(
        f"{'Seed':>5} "
        f"{'ARI':>10} "
        f"{'Q':>10} "
        f"{'Communities':>12} "
        f"{'Partition ID':>14}"
    )

    signature_ids = {
        signature: index + 1
        for index, signature in enumerate(unique_partitions)
    }

    for result in results:

        partition_id = signature_ids[result["signature"]]

        print(
            f"{result['seed']:5d} "
            f"{result['ari']:10.6f} "
            f"{result['q']:10.6f} "
            f"{result['count']:12d} "
            f"{partition_id:14d}"
        )

    # --------------------------------------------------------
    # Final interpretation.
    # --------------------------------------------------------

    print()
    print("-" * 85)

    if len(unique_partitions) == 1:
        print(
            "RESULT: The partition is invariant under "
            "the tested insertion-order changes."
        )
    else:
        print(
            "RESULT: Different insertion orders produce "
            "different partitions."
        )

    print("=" * 85)

    unique_signatures = compare_partitions(
        results,
        original_nodes,
    )

    compare_node_assignments(
        results,
        original_nodes,
    )

    analyse_sensitive_nodes(original_graph)

    analyse_order_sensitivity(
        original_graph,
        results,
        original_nodes,
    )

# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    run_experiment()
