
from collections import deque


def topological_sort(graph):
    """
    Return a topological ordering of a directed acyclic graph (DAG).

    Uses Kahn's algorithm with an in-degree counter and a queue.

    Parameters
    ----------
    graph : GraphToolkit
        Directed graph to sort.

    Returns
    -------
    list
        Nodes in topological order. For every directed edge u -> v,
        u appears before v.

    Raises
    ------
    ValueError
        If the graph is undirected or contains a directed cycle.

    Notes
    -----
    An empty graph returns an empty list.
    Multiple valid topological orderings may exist.

    Time complexity: O(V + E), where V is the number of nodes
    and E is the number of edges.
    """
    if not graph.is_directed():
        raise ValueError("Topological sort requires a directed graph")

    # Calculate in-degree for every node.
    in_degree = {node: 0 for node in graph.nodes()}

    for source, target, _ in graph.edges():
        in_degree[target] += 1

    # Initialise queue with nodes having no incoming edges.
    queue = deque(
        node for node in graph.nodes()
        if in_degree[node] == 0
    )

    result = []

    while queue:
        node = queue.popleft()
        result.append(node)

        for neighbour in graph.neighbors(node):
            in_degree[neighbour] -= 1

            if in_degree[neighbour] == 0:
                queue.append(neighbour)

    # If not all nodes were processed, the graph contains a cycle.
    if len(result) != graph.number_of_nodes():
        raise ValueError("Graph contains a cycle")

    return result


def topological_sort_dfs(graph):
    """
    Return a topological ordering using iterative depth-first search.

    Uses three states:
        WHITE: not visited
        GREY: currently being processed
        BLACK: completely processed

    A directed edge to a GREY node indicates a cycle.

    Parameters
    ----------
    graph : GraphToolkit
        Directed graph to sort.

    Returns
    -------
    list
        Nodes in topological order. For every directed edge u -> v,
        u appears before v.

    Raises
    ------
    ValueError
        If the graph is undirected or contains a directed cycle.

    Notes
    -----
    The implementation uses an explicit stack instead of recursion,
    avoiding Python's recursion-depth limit.

    An empty graph returns an empty list.
    Multiple valid topological orderings may exist.

    Time complexity: O(V + E), where V is the number of nodes
    and E is the number of edges.
    """
    if not graph.is_directed():
        raise ValueError("Topological sort requires a directed graph")

    WHITE = 0
    GREY = 1
    BLACK = 2

    state = {
        node: WHITE
        for node in graph.nodes()
    }

    result = []

    for start in graph.nodes():

        if state[start] != WHITE:
            continue

        # Mark start node as being processed.
        state[start] = GREY

        # Each stack entry contains a node and its neighbour iterator.
        stack = [
            (start, iter(graph.neighbors(start)))
        ]

        while stack:

            node, neighbours = stack[-1]

            try:
                neighbour = next(neighbours)

                if state[neighbour] == GREY:
                    raise ValueError("Graph contains a cycle")

                if state[neighbour] == WHITE:
                    state[neighbour] = GREY

                    stack.append(
                        (neighbour, iter(graph.neighbors(neighbour)))
                    )

            except StopIteration:
                # All neighbours have been processed.
                state[node] = BLACK
                result.append(node)
                stack.pop()

    # Reverse finishing order to obtain topological ordering.
    result.reverse()

    return result
