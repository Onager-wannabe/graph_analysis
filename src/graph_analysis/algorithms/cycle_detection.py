

def _find_cycle(graph):
    """
    Find one cycle using iterative depth-first search.

    This is the internal implementation shared by has_cycle()
    and find_cycle().

    Parameters
    ----------
    graph : GraphToolkit
        Directed or undirected graph to analyse.

    Returns
    -------
    list or None
        A cycle represented as a list of nodes, where the first
        and last nodes are equal, or None if no cycle exists.

    Notes
    -----
    Uses WHITE, GRAY and BLACK states to track DFS progress.

    For undirected graphs, edges leading back to the parent
    vertex are ignored.

    The implementation uses an explicit stack instead of
    recursion, avoiding Python's recursion-depth limit.

    Time complexity: O(V + E).
    Space complexity: O(V).

    Here, V is the number of vertices and E is the number of edges.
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
    Check whether a graph contains at least one cycle.

    Supports both directed and undirected graphs.

    Parameters
    ----------
    graph : GraphToolkit
        Graph to analyse.

    Returns
    -------
    bool
        True if the graph contains a cycle, otherwise False.

    Notes
    -----
    Uses iterative depth-first search.

    Time complexity: O(V + E).
    Space complexity: O(V).
    """
    return _find_cycle(graph) is not None


def find_cycle(graph):
    """
    Find one cycle in a directed or undirected graph.

    Parameters
    ----------
    graph : GraphToolkit
        Graph to analyse.

    Returns
    -------
    list or None
        A list of nodes representing one cycle, where the first
        and last nodes are equal, or None if no cycle exists.

    Notes
    -----
    The function returns at most one cycle. It does not enumerate
    all cycles in the graph.

    The returned cycle depends on the DFS traversal order.

    Uses iterative depth-first search.

    Time complexity: O(V + E).
    Space complexity: O(V).
    """
    return _find_cycle(graph)
