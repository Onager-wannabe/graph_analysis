
def articulation_points_and_bridges(graph):
    """
    Find articulation points and bridges in an undirected graph.

    Returns:
        tuple[set, list]:
            - Set of articulation points.
            - List of bridges as (parent, child) tuples.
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
