
from collections import deque


def bfs(graph, start):
    """
    Traverse a graph using Breadth-First Search.

    Visits nodes level by level, starting from the specified node.
    Only nodes reachable from the starting node are visited.

    Parameters
    ----------
    graph : GraphToolkit
        Graph to traverse.
    start : node
        Starting node. Must exist in the graph.

    Returns
    -------
    list
        Nodes in BFS traversal order.

    Raises
    ------
    ValueError
        If the starting node does not exist in the graph.
    """

    if not graph.has_node(start):
        raise ValueError(f"Unknown start node: {start}")

    visited = set()
    queue = deque([start])

    visited.add(start)

    result = []

    while queue:

        node = queue.popleft()
        result.append(node)

        for neighbour in graph.neighbors(node):

            if neighbour not in visited:

                visited.add(neighbour)
                queue.append(neighbour)

    return result


def dfs(graph, start):
    """
    Traverse a graph using iterative Depth-First Search.

    Uses a stack instead of recursion. Neighbours are pushed in
    reverse order to preserve their original order during traversal.
    Only nodes reachable from the starting node are visited.

    Parameters
    ----------
    graph : GraphToolkit
        Graph to traverse.
    start : node
        Starting node. Must exist in the graph.

    Returns
    -------
    list
        Nodes in DFS traversal order.

    Raises
    ------
    ValueError
        If the starting node does not exist in the graph.
    """

    if not graph.has_node(start):
        raise ValueError(f"Unknown start node: {start}")

    visited = set()
    stack = [start]

    result = []

    while stack:

        node = stack.pop()

        if node in visited:
            continue

        visited.add(node)
        result.append(node)

        # Reverse to preserve neighbour order
        # when using a LIFO stack.
        neighbours = graph.neighbors(node)

        for neighbour in reversed(neighbours):

            if neighbour not in visited:
                stack.append(neighbour)

    return result
