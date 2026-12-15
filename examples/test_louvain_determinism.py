
import networkx as nx

from graph_analysis.graph_toolkit import GraphToolkit
from graph_analysis.algorithms.community import louvain_communities


# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

N = 600
P_IN = 0.06
P_OUT = 0.02

GRAPH_SEED = 42
RESOLUTION = 0.75
RUNS = 30


# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------

def partition_signature(communities):
    """
    Create a canonical representation of a partition.

    Community ordering and node ordering do not matter.
    """
    return frozenset(
        frozenset(community)
        for community in communities
    )


def create_graph(n, p_in, p_out, seed):
    """
    Create a random graph with two planted communities.
    """

    nx_graph = nx.random_partition_graph(
        [n // 2, n - n // 2],
        p_in,
        p_out,
        seed=seed,
    )

    graph = GraphToolkit(directed=False)

    # Preserve nodes and their insertion order.
    graph.graph.add_nodes_from(nx_graph.nodes(data=True))

    # Preserve edges and their attributes.
    graph.graph.add_edges_from(nx_graph.edges(data=True))

    ground_truth = [
        set(range(n // 2)),
        set(range(n // 2, n)),
    ]

    return graph, ground_truth


# ------------------------------------------------------------
# Experiment
# ------------------------------------------------------------

def run_experiment():

    print("=" * 75)
    print("Louvain determinism experiment")
    print("=" * 75)

    print(f"Nodes:       {N}")
    print(f"p_in:        {P_IN}")
    print(f"p_out:       {P_OUT}")
    print(f"Graph seed:  {GRAPH_SEED}")
    print(f"Resolution:  {RESOLUTION}")
    print(f"Runs:        {RUNS}")

    # Create the graph exactly once.
    graph, ground_truth = create_graph(
        N,
        P_IN,
        P_OUT,
        GRAPH_SEED,
    )

    print()
    print(f"Graph nodes: {graph.number_of_nodes()}")
    print(f"Graph edges: {graph.number_of_edges()}")

    # Run Louvain repeatedly on the same graph.
    results = []

    for run in range(RUNS):

        communities = louvain_communities(
            graph,
            resolution=RESOLUTION,
        )

        signature = partition_signature(communities)

        results.append({
            "run": run + 1,
            "signature": signature,
            "communities": communities,
            "count": len(communities),
        })

    # --------------------------------------------------------
    # Analyse results
    # --------------------------------------------------------

    unique_partitions = {
        result["signature"]
        for result in results
    }

    unique_counts = {
        result["count"]
        for result in results
    }

    print()
    print("-" * 75)
    print("Results")
    print("-" * 75)

    print(f"Total runs:          {RUNS}")
    print(f"Unique partitions:   {len(unique_partitions)}")
    print(f"Unique community counts: {sorted(unique_counts)}")

    print()
    print("Run       Communities       Same as first run")

    reference = results[0]["signature"]

    for result in results:
        same = result["signature"] == reference

        print(
            f"{result['run']:3d}   "
            f"{result['count']:10d}   "
            f"{str(same):>10s}"
        )

    print()
    print("-" * 75)

    if len(unique_partitions) == 1:
        print("PASS: All runs produced exactly the same partition.")
    else:
        print(
            "RESULT: Louvain produced different partitions "
            "on the same graph."
        )

    print("=" * 75)


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

if __name__ == "__main__":
    run_experiment()
