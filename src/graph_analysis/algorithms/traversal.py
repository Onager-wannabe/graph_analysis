
from collections import deque


def bfs(graph, start):
    """
    Breadth First Search.

    Parameters
    ----------
    graph : GraphToolkit
        Graph to traverse.
    start : node
        Starting node.

    Returns
    -------
    list
        Nodes in BFS traversal order.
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
    Depth First Search.

    Iterative implementation using a stack.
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
