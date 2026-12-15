from collections import defaultdict
import math
import random

def _calculate_degrees(adjacency, self_loops):
    return {
        node: sum(adjacency[node].values()) + 2.0 * self_loops[node]
        for node in adjacency
    }


def _modularity(
    adjacency,
    self_loops,
    degrees,
    communities,
    total_weight,
    resolution,
):
    community_degree = defaultdict(float)
    internal_weight = defaultdict(float)

    for node, degree in degrees.items():
        community_degree[communities[node]] += degree
        internal_weight[communities[node]] += self_loops[node]

    # Each undirected edge is counted exactly once.
    for node, neighbours in adjacency.items():
        for neighbour, weight in neighbours.items():
            if node < neighbour and communities[node] == communities[neighbour]:
                internal_weight[communities[node]] += weight

    return sum(
        internal_weight[community] / total_weight
        - resolution
        * (degree / (2.0 * total_weight)) ** 2
        for community, degree in community_degree.items()
    )


def _local_move(
    adjacency,
    self_loops,
    degrees,
    communities,
    total_weight,
    resolution,
    order_strategy="original",
    rng=None,
    max_iter=100,
):
    totals = defaultdict(float)

    for node, community in communities.items():
        totals[community] += degrees[node]

    next_community = max(communities.values(), default=-1) + 1
    epsilon = 1e-12

    for _ in range(max_iter):
        moved = False

        node_order = list(adjacency)

        if order_strategy == "sorted":
            node_order.sort()

        elif order_strategy == "shuffled":
            if rng is None:
                raise ValueError("An RNG is required for shuffled order.")
            rng.shuffle(node_order)

        for node in node_order:
            old_community = communities[node]
            degree = degrees[node]

            # Temporarily remove the node from its current community.
            totals[old_community] -= degree

            neighbour_weights = defaultdict(float)

            for neighbour, weight in adjacency[node].items():
                neighbour_community = communities[neighbour]
                neighbour_weights[neighbour_community] += weight

            # Insertion score for the original community.
            old_score = (
                neighbour_weights.get(old_community, 0.0)
                - resolution
                * totals[old_community]
                * degree
                / (2.0 * total_weight)
            )

            # A new singleton community has insertion score zero.
            best_score = 0.0
            best_community = None

            for community, weight in neighbour_weights.items():
                score = (
                    weight
                    - resolution
                    * totals[community]
                    * degree
                    / (2.0 * total_weight)
                )

                if score > best_score + epsilon:
                    best_score = score
                    best_community = community

            if best_score > old_score + epsilon:
                if best_community is None:
                    best_community = next_community
                    next_community += 1

                communities[node] = best_community
                totals[best_community] += degree
                moved = True
            else:
                totals[old_community] += degree

        if not moved:
            break

    return communities


def _aggregate_graph(adjacency, self_loops, communities, members):
    community_ids = sorted(set(communities.values()))
    community_to_index = {
        community: index
        for index, community in enumerate(community_ids)
    }

    new_adjacency = {
        index: {}
        for index in range(len(community_ids))
    }
    new_self_loops = {
        index: 0.0
        for index in range(len(community_ids))
    }
    new_members = {
        index: set()
        for index in range(len(community_ids))
    }

    for node, community in communities.items():
        index = community_to_index[community]
        new_self_loops[index] += self_loops[node]
        new_members[index].update(members[node])

    # Aggregate each undirected edge once.
    for node, neighbours in adjacency.items():
        for neighbour, weight in neighbours.items():
            if node >= neighbour:
                continue

            source = community_to_index[communities[node]]
            target = community_to_index[communities[neighbour]]

            if source == target:
                new_self_loops[source] += weight
            else:
                new_adjacency[source][target] = (
                    new_adjacency[source].get(target, 0.0) + weight
                )
                new_adjacency[target][source] = (
                    new_adjacency[target].get(source, 0.0) + weight
                )

    new_degrees = _calculate_degrees(
        new_adjacency,
        new_self_loops,
    )

    return (
        new_adjacency,
        new_self_loops,
        new_degrees,
        new_members,
    )


def louvain_communities(
    graph,
    weight="weight",
    resolution=1.0,
    threshold=1e-7,
    max_iter=100,
    max_levels=100,
    order_strategy="original",
    seed=None,
):
    """
    Detect communities using the Louvain algorithm.

    Parameters
    ----------
    graph:
        An undirected GraphToolkit graph.
    weight:
        Edge attribute used as edge weight.
    resolution:
        Resolution parameter. Higher values tend to produce
        smaller communities.
    threshold:
        Minimum modularity improvement between aggregation levels.
    max_iter:
        Maximum local-moving iterations per level.
    max_levels:
        Maximum number of aggregation levels.

    Returns
    -------
    list[set]
        A list of communities, each represented by a set of nodes.

    Notes
    -----
    The implementation supports non-negative edge weights.
    Directed graphs are not supported.
    """

    if not math.isfinite(resolution) or resolution <= 0:
        raise ValueError("resolution must be positive and finite")

    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("threshold must be non-negative and finite")

    if not isinstance(max_iter, int) or max_iter <= 0:
        raise ValueError("max_iter must be a positive integer")

    if not isinstance(max_levels, int) or max_levels <= 0:
        raise ValueError("max_levels must be a positive integer")

    nx_graph = graph.graph

    if nx_graph.is_directed():
        raise ValueError("Louvain requires an undirected graph")

    if order_strategy not in ("original", "sorted", "shuffled"):
        raise ValueError(
            "order_strategy must be 'original', 'sorted' or 'shuffled'"
        )

    rng = random.Random(seed)

    original_nodes = list(nx_graph.nodes())
    node_count = len(original_nodes)

    if node_count == 0:
        return []

    node_to_index = {
        node: index
        for index, node in enumerate(original_nodes)
    }

    adjacency = {
        index: {}
        for index in range(node_count)
    }
    self_loops = {
        index: 0.0
        for index in range(node_count)
    }

    for source, target, attributes in nx_graph.edges(data=True):
        edge_weight = float(attributes.get(weight, 1.0))

        if not math.isfinite(edge_weight) or edge_weight < 0:
            raise ValueError("Edge weights must be non-negative and finite")

        if edge_weight == 0:
            continue

        u = node_to_index[source]
        v = node_to_index[target]

        if u == v:
            self_loops[u] += edge_weight
        else:
            adjacency[u][v] = adjacency[u].get(v, 0.0) + edge_weight
            adjacency[v][u] = adjacency[v].get(u, 0.0) + edge_weight

    total_weight = (
        sum(self_loops.values())
        + sum(sum(neighbours.values()) for neighbours in adjacency.values()) / 2.0
    )

    if total_weight == 0:
        return [{node} for node in original_nodes]

    degrees = _calculate_degrees(adjacency, self_loops)

    # Each current node represents a set of original graph nodes.
    members = {
        index: {node}
        for index, node in enumerate(original_nodes)
    }

    previous_modularity = _modularity(
        adjacency,
        self_loops,
        degrees,
        {node: node for node in adjacency},
        total_weight,
        resolution,
    )

    final_communities = None

    for level in range(max_levels):
        communities = {
            node: node
            for node in adjacency
        }


        communities = _local_move(
            adjacency,
            self_loops,
            degrees,
            communities,
            total_weight,
            resolution,
            order_strategy=order_strategy,
            rng=rng,
            max_iter=max_iter,
        )

        current_modularity = _modularity(
            adjacency,
            self_loops,
            degrees,
            communities,
            total_weight,
            resolution,
        )

        final_communities = communities

        community_count = len(set(communities.values()))

        if (
            current_modularity <= previous_modularity + threshold
            or community_count == len(adjacency)
            or level == max_levels - 1
        ):
            break

        (
            adjacency,
            self_loops,
            degrees,
            members,
        ) = _aggregate_graph(
            adjacency,
            self_loops,
            communities,
            members,
        )

        previous_modularity = current_modularity

    result = defaultdict(set)

    for node, community in final_communities.items():
        result[community].update(members[node])

    original_order = {
        node: index
        for index, node in enumerate(original_nodes)
    }

    return sorted(
        result.values(),
        key=lambda community: min(original_order[node] for node in community),
    )
