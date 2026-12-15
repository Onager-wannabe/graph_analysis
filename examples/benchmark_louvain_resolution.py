
from time import perf_counter
import statistics

import networkx as nx
from sklearn.metrics import adjusted_rand_score

from graph_analysis.graph_toolkit import GraphToolkit
from graph_analysis.algorithms.community import louvain_communities


#GRAPH_SEEDS = range(5)
#SIZES = (600, 1000)

#RESOLUTIONS = (
#    0.25, 0.50, 0.75, 1.00,
#    1.25, 1.50, 2.00, 3.00,
#)

#CONFIGS = {
#    "Easy": (0.10, 0.01),
#    "Medium": (0.06, 0.02),
#    "Hard": (0.04, 0.025),
#}

GRAPH_SEEDS = range(20)

SIZES = (600, 1000)

RESOLUTIONS = (
    0.60, 0.65, 0.70, 0.75,
    0.80, 0.85, 0.90, 0.95,
    1.00, 1.05,
)

CONFIGS = {
    "Medium": (0.06, 0.02),
}

def create_graph(n, graph_seed, p_in, p_out):
    sizes = [n // 2, n - n // 2]

    nx_graph = nx.random_partition_graph(
        sizes,
        p_in=p_in,
        p_out=p_out,
        seed=graph_seed,
    )

    graph = GraphToolkit()

    for node in nx_graph.nodes:
        graph.add_node(node)

    for u, v in nx_graph.edges:
        graph.add_edge(u, v)

    ground_truth = [
        0 if node < sizes[0] else 1
        for node in nx_graph.nodes
    ]

    return graph, ground_truth


def evaluate(graph, ground_truth, resolution):
    start = perf_counter()

    communities = louvain_communities(
        graph,
        resolution=resolution,
    )

    elapsed = (perf_counter() - start) * 1000

    predicted = [None] * len(ground_truth)

    for community_id, community in enumerate(communities):
        for node in community:
            predicted[node] = community_id

    q = nx.community.modularity(
        graph.graph,
        communities,
        weight="weight",
        resolution=resolution,
    )

    ari = adjusted_rand_score(
        ground_truth,
        predicted,
    )

    return {
        "q": q,
        "ari": ari,
        "count": len(communities),
        "time": elapsed,
    }


def main():
    for n in SIZES:
        for config_name, (p_in, p_out) in CONFIGS.items():

            print("\n" + "=" * 95)
            print(
                f"{config_name}: {n} nodes, "
                f"p_in={p_in}, p_out={p_out}"
            )
            print("=" * 95)

            for resolution in RESOLUTIONS:
                runs = []

                for graph_seed in GRAPH_SEEDS:
                    graph, ground_truth = create_graph(
                        n,
                        graph_seed,
                        p_in,
                        p_out,
                    )

                    runs.append(
                        evaluate(
                            graph,
                            ground_truth,
                            resolution,
                        )
                    )

                ari_values = [r["ari"] for r in runs]
                community_counts = [r["count"] for r in runs]

                exact_recovery = sum(
                    ari >= 0.999999
                    for ari in ari_values
                )

                exact_two = sum(
                    ari >= 0.999999 and count == 2
                    for ari, count in zip(
                        ari_values,
                        community_counts,
                    )
                )

                print(
                    f"resolution={resolution:<5.2f} "
                    f"ARI={statistics.mean(ari_values):.5f} "
                    f"min={min(ari_values):.5f} "
                    f"max={max(ari_values):.5f} "
                    f"ARI=1.0: {exact_recovery}/20 "
                    f"exact 2 groups: {exact_two}/20"
                )
if __name__ == "__main__":
    main()
