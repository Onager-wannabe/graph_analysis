
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean, median, stdev
import csv
import random
import warnings

import networkx as nx
from scipy.stats import wilcoxon
from sklearn.metrics import adjusted_rand_score

from graph_analysis.graph_toolkit import GraphToolkit
from graph_analysis.algorithms.community import louvain_communities


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

N_GROUPS = [300, 300]
N_NODES = sum(N_GROUPS)

GRAPH_TYPES = {
    "Medium": (0.06, 0.02),
    "Hard": (0.04, 0.025),
}

GRAPH_SEEDS = list(range(42, 62))

RESTARTS = 40
RESOLUTION = 0.75

THRESHOLDS = [0.475, 0.500, 0.525]

BOOTSTRAP_SAMPLES = 20_000
BOOTSTRAP_SEED = 20261215

OUTPUT_DIR = Path("results")
RAW_CSV = OUTPUT_DIR / "louvain_consensus_validation_raw.csv"
SUMMARY_CSV = OUTPUT_DIR / "louvain_consensus_validation_summary.csv"


# ---------------------------------------------------------------------
# Basic helpers
# ---------------------------------------------------------------------

def planted_labels():
    return [0] * N_GROUPS[0] + [1] * N_GROUPS[1]


def partition_labels(partition):
    labels = [None] * N_NODES

    for community_id, community in enumerate(partition):
        for node in community:
            labels[node] = community_id

    if any(label is None for label in labels):
        raise ValueError("Partition does not contain every node.")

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

    for node in nx_graph.nodes():
        graph.add_node(node)

    for u, v, data in nx_graph.edges(data=True):
        graph.add_edge(
            u,
            v,
            weight=data.get("weight", 1.0),
        )

    return graph


# ---------------------------------------------------------------------
# Candidate generation
# ---------------------------------------------------------------------

def candidate_seed(graph_index, run):
    # Same seed scheme as the previous 40-restart experiment.
    if run < 20:
        return 100000 + graph_index * 20 + run

    return 1000000 + graph_index * 20 + (run - 20)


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
# Consensus graph
# ---------------------------------------------------------------------

def calculate_coassociation_counts(candidates):
    counts = defaultdict(int)

    for partition in candidates:
        for community in partition:
            for u, v in combinations(sorted(community), 2):
                counts[(u, v)] += 1

    return counts


def make_consensus_graph(nodes, counts, threshold):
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
# Statistics
# ---------------------------------------------------------------------

def bootstrap_mean_ci(values, samples, seed):
    """
    Percentile bootstrap confidence interval for the mean.

    The resampling unit is the graph, not the Louvain restart.
    """
    rng = random.Random(seed)
    n = len(values)

    if n == 0:
        raise ValueError("Cannot bootstrap an empty sample.")

    estimates = []

    for _ in range(samples):
        resample = [
            values[rng.randrange(n)]
            for _ in range(n)
        ]
        estimates.append(mean(resample))

    estimates.sort()

    lower_index = int(0.025 * samples)
    upper_index = int(0.975 * samples)

    return estimates[lower_index], estimates[upper_index]


def paired_test(values):
    """
    Wilcoxon signed-rank test against zero.

    Returns None for p-value when the differences are all zero.
    """
    if all(abs(value) < 1e-12 for value in values):
        return None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        result = wilcoxon(
            values,
            zero_method="wilcox",
            alternative="two-sided",
            method="auto",
        )

    return float(result.pvalue)


def describe_differences(values, bootstrap_seed):
    lower, upper = bootstrap_mean_ci(
        values,
        BOOTSTRAP_SAMPLES,
        bootstrap_seed,
    )

    return {
        "mean": mean(values),
        "median": median(values),
        "std": stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
        "ci95_low": lower,
        "ci95_high": upper,
        "positive": sum(value > 1e-12 for value in values),
        "negative": sum(value < -1e-12 for value in values),
        "unchanged": sum(abs(value) <= 1e-12 for value in values),
        "wilcoxon_p": paired_test(values),
    }


# ---------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------

def run_experiment():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    true_labels = planted_labels()
    raw_rows = []

    total_graphs = len(GRAPH_TYPES) * len(GRAPH_SEEDS)
    graph_counter = 0

    print("=" * 110)
    print("Louvain consensus paired validation")
    print("=" * 110)
    print(f"Nodes              : {N_NODES}")
    print(f"Graphs/type        : {len(GRAPH_SEEDS)}")
    print(f"Restarts           : {RESTARTS}")
    print(f"Resolution         : {RESOLUTION}")
    print(f"Thresholds         : {THRESHOLDS}")
    print(f"Bootstrap samples  : {BOOTSTRAP_SAMPLES}")
    print()

    for graph_type, (p_in, p_out) in GRAPH_TYPES.items():
        print("=" * 110)
        print(f"{graph_type}: p_in={p_in}, p_out={p_out}")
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

            # Generate the same 40 candidate partitions for all
            # threshold comparisons on this graph.
            candidates = generate_candidates(
                graph,
                graph_index,
            )

            candidate_metrics = []

            for partition in candidates:
                candidate_metrics.append({
                    "partition": partition,
                    "q": calculate_q(nx_graph, partition),
                    "ari": calculate_ari(partition, true_labels),
                })

            best_candidate = max(
                candidate_metrics,
                key=lambda item: item["q"],
            )

            baseline_q = best_candidate["q"]
            baseline_ari = best_candidate["ari"]

            raw_rows.append({
                "graph_type": graph_type,
                "graph_seed": graph_seed,
                "method": "best_q_40",
                "threshold": "",
                "q": baseline_q,
                "ari": baseline_ari,
                "communities": len(best_candidate["partition"]),
                "edges": "",
                "density": "",
                "build_ms": "",
                "louvain_ms": "",
            })

            counts = calculate_coassociation_counts(candidates)
            max_edges = N_NODES * (N_NODES - 1) / 2

            for threshold in THRESHOLDS:
                build_start = __import__("time").perf_counter()

                consensus_graph = make_consensus_graph(
                    nx_graph.nodes(),
                    counts,
                    threshold,
                )

                build_ms = (
                    __import__("time").perf_counter() - build_start
                ) * 1000.0

                louvain_start = __import__("time").perf_counter()

                consensus_partition = louvain_communities(
                    consensus_graph,
                    resolution=RESOLUTION,
                    order_strategy="original",
                )

                louvain_ms = (
                    __import__("time").perf_counter() - louvain_start
                ) * 1000.0

                q = calculate_q(
                    nx_graph,
                    consensus_partition,
                )

                ari = calculate_ari(
                    consensus_partition,
                    true_labels,
                )

                edges = consensus_graph.number_of_edges()
                density = edges / max_edges

                raw_rows.append({
                    "graph_type": graph_type,
                    "graph_seed": graph_seed,
                    "method": "consensus",
                    "threshold": threshold,
                    "q": q,
                    "ari": ari,
                    "communities": len(consensus_partition),
                    "edges": edges,
                    "density": density,
                    "build_ms": build_ms,
                    "louvain_ms": louvain_ms,
                })

            print(
                f"Graph {graph_counter:2d}/{total_graphs} completed"
            )

    # -----------------------------------------------------------------
    # Write per-graph data
    # -----------------------------------------------------------------

    fieldnames = list(raw_rows[0].keys())

    with RAW_CSV.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(raw_rows)

    # -----------------------------------------------------------------
    # Paired analysis
    # -----------------------------------------------------------------

    summary_rows = []

    print()
    print("=" * 125)
    print("Paired consensus comparison against best-Q (40)")
    print("=" * 125)

    print(
        f"{'Graph':<8}"
        f"{'Threshold':>10}"
        f"{'Delta ARI':>11}"
        f"{'Median':>10}"
        f"{'95% CI':>23}"
        f"{'Positive':>11}"
        f"{'Negative':>11}"
        f"{'p-value':>12}"
    )
    print("-" * 125)

    for graph_type in GRAPH_TYPES:
        baseline_by_seed = {
            row["graph_seed"]: row
            for row in raw_rows
            if row["graph_type"] == graph_type
            and row["method"] == "best_q_40"
        }

        print()
        print(graph_type)

        for threshold_index, threshold in enumerate(THRESHOLDS):
            consensus_by_seed = {
                row["graph_seed"]: row
                for row in raw_rows
                if row["graph_type"] == graph_type
                and row["method"] == "consensus"
                and row["threshold"] == threshold
            }

            paired_rows = [
                (
                    baseline_by_seed[seed],
                    consensus_by_seed[seed],
                )
                for seed in GRAPH_SEEDS
            ]

            delta_ari = [
                consensus["ari"] - baseline["ari"]
                for baseline, consensus in paired_rows
            ]

            delta_q = [
                consensus["q"] - baseline["q"]
                for baseline, consensus in paired_rows
            ]

            ari_stats = describe_differences(
                delta_ari,
                BOOTSTRAP_SEED + threshold_index,
            )

            q_stats = describe_differences(
                delta_q,
                BOOTSTRAP_SEED + 100 + threshold_index,
            )

            p_value = ari_stats["wilcoxon_p"]
            p_text = "n/a" if p_value is None else f"{p_value:.5f}"

            print(
                f"{graph_type:<8}"
                f"{threshold:>10.3f}"
                f"{ari_stats['mean']:>11.5f}"
                f"{ari_stats['median']:>10.5f}"
                f"{ari_stats['ci95_low']:>10.5f}"
                f" to {ari_stats['ci95_high']:<10.5f}"
                f"{ari_stats['positive']:>7d}/20"
                f"{ari_stats['negative']:>8d}/20"
                f"{p_text:>12}"
            )

            consensus_rows = [
                consensus
                for _, consensus in paired_rows
            ]

            summary_rows.append({
                "graph_type": graph_type,
                "threshold": threshold,
                "mean_delta_ari": ari_stats["mean"],
                "median_delta_ari": ari_stats["median"],
                "std_delta_ari": ari_stats["std"],
                "min_delta_ari": ari_stats["min"],
                "max_delta_ari": ari_stats["max"],
                "ari_ci95_low": ari_stats["ci95_low"],
                "ari_ci95_high": ari_stats["ci95_high"],
                "ari_positive": ari_stats["positive"],
                "ari_negative": ari_stats["negative"],
                "ari_unchanged": ari_stats["unchanged"],
                "ari_wilcoxon_p": p_value,
                "mean_delta_q": q_stats["mean"],
                "q_ci95_low": q_stats["ci95_low"],
                "q_ci95_high": q_stats["ci95_high"],
                "q_wilcoxon_p": q_stats["wilcoxon_p"],
                "mean_communities": mean(
                    row["communities"] for row in consensus_rows
                ),
                "mean_density": mean(
                    row["density"] for row in consensus_rows
                ),
                "mean_build_ms": mean(
                    row["build_ms"] for row in consensus_rows
                ),
                "mean_louvain_ms": mean(
                    row["louvain_ms"] for row in consensus_rows
                ),
            })

    # -----------------------------------------------------------------
    # Write summary
    # -----------------------------------------------------------------

    summary_fields = list(summary_rows[0].keys())

    with SUMMARY_CSV.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summary_rows)

    print()
    print("=" * 110)
    print("Files written")
    print("=" * 110)
    print(f"Per-graph results : {RAW_CSV}")
    print(f"Summary results   : {SUMMARY_CSV}")
    print()
    print("Experiment completed")


if __name__ == "__main__":
    run_experiment()
