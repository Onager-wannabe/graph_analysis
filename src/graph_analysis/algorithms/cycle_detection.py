

def _find_cycle(graph):
    """
    Internal iterative DFS cycle detection.

    Returns a cycle as a list of nodes, or None.

    Time complexity: O(V + E)
    """
    WHITE = 0
    GRAY = 1
    BLACK = 2

    nodes = graph.nodes()
    colour = {node: WHITE for node in nodes}
    parent = {}

    directed = graph.is_directed()

    for start in nodes:
        if colour[start] != WHITE:
            continue

        colour[start] = GRAY
        stack = [(start, iter(graph.neighbors(start)))]

        while stack:
            node, neighbours = stack[-1]

            try:
                neighbour = next(neighbours)
            except StopIteration:
                colour[node] = BLACK
                stack.pop()
                continue

            if not directed and node in parent and parent[node] == neighbour:
                continue

            if colour[neighbour] == WHITE:
                parent[neighbour] = node
                colour[neighbour] = GRAY
                stack.append(
                    (neighbour, iter(graph.neighbors(neighbour)))
                )

            elif colour[neighbour] == GRAY:
                path = [node]

                while path[-1] != neighbour:
                    path.append(parent[path[-1]])

                path.reverse()
                path.append(neighbour)

                return path

    return None


def has_cycle(graph):
    """
    Return True if the graph contains at least one cycle.

    Supports directed and undirected graphs.
    Uses iterative depth-first search.

    Time complexity: O(V + E).
    """
    return _find_cycle(graph) is not None


def find_cycle(graph):
    """
    Find one cycle in the graph.

    Returns
    -------
    list or None
        A list of nodes where the first and last nodes are equal,
        or None if no cycle exists.

    Supports directed and undirected graphs.
    """
    return _find_cycle(graph)
