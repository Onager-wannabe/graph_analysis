
def strongly_connected_components(graph):
    """
    Find strongly connected components using Kosaraju's algorithm.

    The algorithm performs two iterative depth-first searches.
    The first pass calculates DFS finishing order in the original
    graph. The second pass traverses the transposed graph in reverse
    finishing order to identify strongly connected components.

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

    Both DFS passes use explicit stacks instead of recursion.

    Time complexity: O(V + E).
    Space complexity: O(V + E).

    Here, V is the number of vertices and E is the number of edges.
    """
    if not graph.is_directed():
        raise ValueError(
            "Strongly connected components require a directed graph"
        )

    nodes = graph.nodes()

    # Build the transposed graph as reverse adjacency lists.
    reverse_adjacency = {node: [] for node in nodes}

    for source, target, _ in graph.edges():
        reverse_adjacency[target].append(source)

    # First pass: calculate DFS finishing order.
    visited = set()
    finishing_order = []

    for start in nodes:
        if start in visited:
            continue

        visited.add(start)
        stack = [(start, iter(graph.neighbors(start)))]

        while stack:
            node, neighbours = stack[-1]

            try:
                neighbour = next(neighbours)

                if neighbour not in visited:
                    visited.add(neighbour)
                    stack.append(
                        (neighbour, iter(graph.neighbors(neighbour)))
                    )

            except StopIteration:
                finishing_order.append(node)
                stack.pop()

    # Second pass: DFS on the transposed graph.
    visited.clear()
    components = []

    for start in reversed(finishing_order):
        if start in visited:
            continue

        component = set()
        stack = [start]
        visited.add(start)

        while stack:
            node = stack.pop()
            component.add(node)

            for neighbour in reverse_adjacency[node]:
                if neighbour not in visited:
                    visited.add(neighbour)
                    stack.append(neighbour)

        components.append(component)

    return components
