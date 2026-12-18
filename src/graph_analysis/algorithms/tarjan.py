
def tarjan(graph):
    """
    Find strongly connected components using Tarjan's algorithm.

    Uses an iterative depth-first search with discovery indices
    and low-link values to identify strongly connected components.

    Parameters
    ----------
    graph : GraphToolkit
        Directed graph to analyse.

    Returns
    -------
    list[set]
        A list of strongly connected components. Each component
        is represented as a set of nodes.

    Raises
    ------
    ValueError
        If the graph is undirected.

    Notes
    -----
    An empty graph returns an empty list.
    Isolated nodes are returned as components containing one node.
    The order of components is not guaranteed.

    The implementation uses explicit stacks instead of recursion,
    avoiding Python's recursion-depth limit.

    Time complexity: O(V + E).
    Space complexity: O(V + E).

    Here, V is the number of vertices and E is the number of edges.
    """
    if not graph.is_directed():
        raise ValueError(
            "Strongly connected components require a directed graph"
        )

    index = {}
    low_link = {}
    on_stack = set()

    component_stack = []
    components = []

    next_index = 0

    for start in graph.nodes():
        if start in index:
            continue

        # Discover the starting node.
        index[start] = next_index
        low_link[start] = next_index
        next_index += 1

        component_stack.append(start)
        on_stack.add(start)

        # Each DFS frame contains a node and its neighbour iterator.
        dfs_stack = [
            (start, iter(graph.neighbors(start)))
        ]

        while dfs_stack:
            node, neighbours = dfs_stack[-1]

            try:
                neighbour = next(neighbours)

                if neighbour not in index:
                    # Tree edge: discover the neighbour.
                    index[neighbour] = next_index
                    low_link[neighbour] = next_index
                    next_index += 1

                    component_stack.append(neighbour)
                    on_stack.add(neighbour)

                    dfs_stack.append(
                        (neighbour, iter(graph.neighbors(neighbour)))
                    )

                elif neighbour in on_stack:
                    # Back edge to a node still in the SCC stack.
                    low_link[node] = min(
                        low_link[node],
                        index[neighbour]
                    )

            except StopIteration:
                # All outgoing edges have been examined.
                dfs_stack.pop()

                # Propagate the child's low-link value to its parent.
                if dfs_stack:
                    parent = dfs_stack[-1][0]
                    low_link[parent] = min(
                        low_link[parent],
                        low_link[node]
                    )

                # Is this node the root of an SCC?
                if low_link[node] == index[node]:
                    component = set()

                    while True:
                        member = component_stack.pop()
                        on_stack.remove(member)
                        component.add(member)

                        if member == node:
                            break

                    components.append(component)

    return components
