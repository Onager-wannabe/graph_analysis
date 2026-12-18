
def articulation_points_and_bridges(graph):
    """
    Find articulation points and bridges in an undirected graph.

    Uses an iterative depth-first search with discovery times
    and low-link values to identify articulation points and bridges.

    Parameters
    ----------
    graph : GraphToolkit
        Undirected graph to analyse.

    Returns
    -------
    tuple[set, list]
        A tuple containing:
        - A set of articulation points.
        - A list of bridges represented as (parent, child) tuples.

    Raises
    ------
    ValueError
        If the graph is directed.

    Notes
    -----
    An empty graph returns (set(), []).
    Isolated nodes are supported.
    Disconnected graphs are supported.

    The DFS uses an explicit stack instead of recursion,
    avoiding Python's recursion-depth limit.

    Time complexity: O(V + E).
    Space complexity: O(V).

    Here, V is the number of vertices and E is the number of edges.
    """
    if graph.is_directed():
        raise ValueError(
            "Articulation points and bridges require an undirected graph"
        )

    discovery = {}
    low = {}
    parent = {}
    child_count = {}

    articulation_points = set()
    bridges = []

    time = 0

    for start in graph.nodes():
        if start in discovery:
            continue

        parent[start] = None
        child_count[start] = 0

        time += 1
        discovery[start] = time
        low[start] = time

        stack = [(start, iter(graph.neighbors(start)))]

        while stack:
            node, neighbours = stack[-1]

            try:
                neighbour = next(neighbours)

                if neighbour not in discovery:
                    # Tree edge.
                    parent[neighbour] = node
                    child_count[neighbour] = 0
                    child_count[node] += 1

                    time += 1
                    discovery[neighbour] = time
                    low[neighbour] = time

                    stack.append(
                        (neighbour, iter(graph.neighbors(neighbour)))
                    )

                elif neighbour != parent[node]:
                    # Back edge.
                    low[node] = min(
                        low[node],
                        discovery[neighbour]
                    )

            except StopIteration:
                # Finish processing this node.
                stack.pop()

                p = parent[node]

                if p is None:
                    # DFS root: at least two DFS children.
                    if child_count[node] > 1:
                        articulation_points.add(node)

                else:
                    # Propagate low-link value to parent.
                    low[p] = min(low[p], low[node])

                    # Non-root articulation point.
                    if parent[p] is not None:
                        if low[node] >= discovery[p]:
                            articulation_points.add(p)

                    # Bridge.
                    if low[node] > discovery[p]:
                        bridges.append((p, node))

    return articulation_points, bridges
