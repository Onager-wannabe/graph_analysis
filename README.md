# Graph Analysis

A Python graph-analysis library built on top of NetworkX, with custom implementations of common graph algorithms and performance-oriented alternatives for selected operations.

The project combines graph algorithms, reusable data structures, correctness tests, and systematic benchmarks against NetworkX.

## Features

### Graph traversal
- Breadth-First Search (BFS)
- Depth-First Search (DFS)

### Shortest paths
- Dijkstra
- Bellman-Ford
- Floyd-Warshall
- NumPy-based Floyd-Warshall

### Minimum spanning trees
- Prim
- Kruskal
- Union-Find data structure

### Graph structure

- **Topological sorting**
  - Kahn's algorithm
  - DFS-based topological sorting
- **Cycle detection**
  - `has_cycle(graph)` – checks whether a cycle exists.
  - `find_cycle(graph)` – returns one cycle as a list of nodes, or `None` if no cycle exists.
  - Supports directed and undirected graphs.
  - Handles self-loops.
  - Iterative DFS implementation, avoiding recursion-depth limitations.
  - Time complexity: \(O(V + E)\).
- **Strongly connected components**
  - Kosaraju's algorithm
  - Tarjan's algorithm
- **Connectivity analysis**
  - Articulation points
  - Bridges


### Centrality measures
- Degree centrality
- Closeness centrality
- Betweenness centrality
- Eigenvector centrality (Python and SciPy CSR implementations)

### Visualisation
- Graph drawing through `GraphToolkit.draw()`
- Layout algorithms:
  - Spring
  - Circular
  - Shell
  - Kamada-Kawai
- Weighted edge labels
- Shortest-path highlighting
- Community visualisation with categorical node colours
- Centrality visualisation with numerical node colours and colourbars
- Combined community and centrality visualisation using node colours and sizes
- Three-panel comparison of degree, closeness and betweenness centrality

### PageRank
- Pure Python implementation
- NumPy/SciPy CSR implementation
- Reusable PageRank engine


## Eigenvector Centrality

Eigenvector centrality measures the importance of a node based on the
importance of its neighbours.

A node receives a high score when it is connected to other highly
ranked nodes.

The implementation uses power iteration with an identity shift:

\[
x^{(k+1)} =
\frac{(A+I)x^{(k)}}{\|(A+I)x^{(k)}\|_2}
\]

The identity shift improves convergence while preserving the eigenvectors
of the adjacency matrix.

For directed graphs, centrality is calculated from incoming edges,
following the convention used by NetworkX.

### Implementations

Two implementations are available:

| Implementation | Description |
|---|---|
| `eigenvector_centrality` | Pure Python implementation using incoming adjacency lists |
| `eigenvector_centrality_csr` | SciPy implementation using a Compressed Sparse Row matrix |

The Python implementation is useful as a reference implementation.
The CSR implementation uses sparse matrix multiplication and is generally
faster on the tested graphs.

### Basic usage

```python
from graph_analysis import GraphToolkit
from graph_analysis.algorithms import eigenvector_centrality

graph = GraphToolkit()

graph.add_edge("A", "B")
graph.add_edge("A", "C")
graph.add_edge("B", "C")
graph.add_edge("C", "D")

centrality = eigenvector_centrality(graph)

for node, score in centrality.items():
    print(node, score)
```

### Cycle detection

The library provides two functions for detecting cycles in directed and undirected graphs.

```python
from graph_analysis import GraphToolkit
from graph_analysis.algorithms import has_cycle, find_cycle

graph = GraphToolkit(directed=False)

graph.add_edge("A", "B")
graph.add_edge("B", "C")
graph.add_edge("C", "A")

# Check whether the graph contains a cycle
print(has_cycle(graph))
# True

# Retrieve one cycle
cycle = find_cycle(graph)
print(cycle)
# Example: ['A', 'B', 'C', 'A']
```

For a graph without cycles, `has_cycle()` returns `False` and `find_cycle()` returns `None`.

Both functions use iterative depth-first search (DFS). The implementation has \(O(V + E)\) time complexity and supports disconnected graphs.

### CSR implementation

```python
from graph_analysis.algorithms import eigenvector_centrality_csr

centrality = eigenvector_centrality_csr(graph)
```

Both implementations support:

- Directed and undirected graphs.
- Weighted and unweighted edges.
- Missing weight attributes, which default to 1.0.
- `weight=None` to treat all edges as equally weighted.
- Non-negative finite numerical edge weights.
- Configurable convergence tolerance and maximum iterations.
- Optional iteration information through `return_info=True`.

The `weight` parameter must be a string or `None`.
Invalid edge weights, including negative, non-finite and non-numerical
values, raise `ValueError`.

If the algorithm does not converge within `max_iter` iterations,
a `ValueError` is raised.

When `return_info=True`, the function returns a tuple containing
the centrality dictionary and the number of iterations performed.

Example with custom parameters:

```python
centrality = eigenvector_centrality_csr(
    graph,
    weight="weight",
    max_iter=20000,
    tol=1e-8,
)

centrality, iterations = eigenvector_centrality_csr(
    graph,
    return_info=True,
)

print(f"Converged in {iterations} iterations")
```

### Performance

The implementations were benchmarked against NetworkX using
connected Erdős–Rényi graphs.

Median execution times in milliseconds:

| Nodes | Density | Python | CSR | NetworkX |
|---:|---:|---:|---:|---:|
| 100 | 0.02 | 3.978 | 2.155 | 9.437 |
| 500 | 0.02 | 10.069 | 3.609 | 18.357 |
| 1,000 | 0.02 | 33.389 | 13.178 | 39.937 |
| 2,000 | 0.02 | 139.607 | 50.525 | 100.975 |
| 4,000 | 0.02 | 503.938 | 262.890 | 305.255 |
| 100 | 0.10 | 1.854 | 0.994 | 3.436 |
| 500 | 0.10 | 28.911 | 14.649 | 28.462 |
| 1,000 | 0.10 | 165.728 | 60.737 | 88.950 |
| 2,000 | 0.10 | 580.180 | 316.371 | 297.968 |
| 4,000 | 0.10 | 2784.890 | 1388.864 | 1027.241 |

The CSR implementation was approximately 1.8–2.8 times faster than
the pure Python implementation in these experiments.

NetworkX remained faster for the largest and densest graphs.

Maximum absolute numerical difference between the Python and CSR
implementations was approximately \(10^{-16}\).

These results are specific to the tested hardware, software versions,
graph structures and benchmark configuration. They should not be
interpreted as universal performance guarantees.

### Complexity

For a graph with \(n\) nodes and \(m\) edges:

- Adjacency construction: \(O(n+m)\).
- Each power iteration: \(O(n+m)\).
- Total computation: \(O(k(n+m))\), where \(k\) is the number of iterations.
- CSR storage: \(O(n+m)\).

The CSR implementation has an additional matrix construction cost,
which can matter for small graphs.

### Examples and benchmarks

```bash
python examples/example_eigenvector_centrality.py
python examples/benchmark_eigenvector_centrality.py
python examples/benchmark_eigenvector_csr.py
python examples/benchmark_eigenvector_iterations.py
```
### Community detection
- Louvain method
- Asynchronous Label Propagation
- Experimental synchronous Label Propagation variant
- Experimental Louvain order-sensitivity and consensus-clustering studies

### Network flow
- Edmonds–Karp maximum flow
- Dinic maximum flow with iterative DFS
- Residual graphs with support for antiparallel edges
- Optional flow values for individual edges
---

## Installation

Clone the repository:

```bash
git clone <repository-url>
cd graph_analysis
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Installation:

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

The project requires Python 3.10 or later.

---

## Usage

### GraphToolkit

`GraphToolkit` provides a common interface for creating and manipulating directed and undirected graphs.

```python
from graph_analysis.graph_toolkit import GraphToolkit

graph = GraphToolkit(directed=False)

graph.add_edge("A", "B", weight=2.0)
graph.add_edge("A", "C", weight=1.0)
graph.add_edge("B", "C", weight=3.0)
graph.add_edge("C", "D", weight=2.0)

print("Nodes:", graph.nodes())
print("Edges:", graph.edges())
print("Number of nodes:", graph.number_of_nodes())
print("Number of edges:", graph.number_of_edges())
```

Directed graphs can be created with:

```python
graph = GraphToolkit(directed=True)
```

The underlying NetworkX graph is accessible through `graph.graph`.

### Algorithms

Algorithms are organised into modules under `graph_analysis.algorithms`.

For example, a shortest-path calculation:

```python
from graph_analysis.algorithms.shortest_path import dijkstra

distances = dijkstra(graph, "A")

for node, distance in distances.items():
    print(node, distance)
```

The individual algorithm modules contain the corresponding implementations and interfaces.

---

## Degree Centrality

The library provides degree centrality for directed and undirected graphs through the `degree_centrality()` function.

For directed graphs, three modes are supported:

- `total` — total degree (in-degree + out-degree).
- `in` — in-degree.
- `out` — out-degree.

For undirected graphs, only `total` is supported.

### Usage

```python
from graph_analysis import GraphToolkit
from graph_analysis.algorithms import degree_centrality

graph = GraphToolkit(directed=True)

graph.add_edge("A", "B")
graph.add_edge("A", "C")
graph.add_edge("B", "A")
graph.add_edge("C", "A")

total = degree_centrality(graph)
in_degree = degree_centrality(graph, mode="in")
out_degree = degree_centrality(graph, mode="out")

print("Total:", total)
print("In-degree:", in_degree)
print("Out-degree:", out_degree)
```

Possible output:

```text
Total: {'A': 2.0, 'B': 1.0, 'C': 1.0}
In-degree: {'A': 1.0, 'B': 0.5, 'C': 0.5}
Out-degree: {'A': 1.0, 'B': 0.5, 'C': 0.5}
```

### Normalisation

Degree centrality is normalised by the maximum possible degree, \(n - 1\), where \(n\) is the number of nodes.

For undirected graphs:

\[
C_D(v) = \frac{\deg(v)}{n-1}
\]

For directed graphs, total degree centrality is:

\[
C_D(v) = \frac{\deg_{in}(v)+\deg_{out}(v)}{n-1}
\]

Consequently, total degree centrality in directed graphs can exceed 1.0.

### Behaviour and validation

- Edge weights are ignored.
- Self-loops contribute two to the degree of a node.
- Isolated nodes have centrality 0.0.
- Empty graphs return an empty dictionary.
- Single-node graphs return centrality 1.0.
- In-degree and out-degree modes require directed graphs.
- Invalid mode types raise `TypeError`.
- Invalid mode values raise `ValueError`.

### Complexity

The algorithm runs in \(O(V + E)\) time and requires \(O(V)\) auxiliary space, where \(V\) is the number of nodes and \(E\) is the number of edges.

## Closeness Centrality

Closeness centrality measures how close a node is to all other reachable
nodes in a graph. A node with a high score has relatively short shortest
paths to the other nodes.

The implementation uses breadth-first search (BFS) to calculate shortest
path distances. Edge weights are ignored.

### Basic usage

```python
from graph_analysis import GraphToolkit
from graph_analysis.algorithms import closeness_centrality

graph = GraphToolkit()

graph.add_edge("A", "B")
graph.add_edge("B", "C")
graph.add_edge("C", "D")

centrality = closeness_centrality(graph)

for node, score in centrality.items():
    print(node, score)
```

### Parameters

The function supports two optional parameters:

| Parameter | Default | Description |
|---|---|---|
| `wf_improved` | `True` | Apply the Wasserman–Faust correction for disconnected graphs. |
| `direction` | `"in"` | Direction used when calculating distances in directed graphs. |

For directed graphs:

- `direction="in"` calculates distances towards each node, following incoming edges. This is the default and matches NetworkX's convention.
- `direction="out"` calculates distances from each node, following outgoing edges.

For undirected graphs, `direction` has no effect.

### Mathematical definition

For a node \(u\), classical closeness centrality is defined as

\[
C(u) = \frac{r(u)}{\sum_{v \in R(u)} d(u,v)}
\]

where:

- \(R(u)\) is the set of nodes reachable from \(u\), excluding \(u\).
- \(r(u)\) is the number of reachable nodes.
- \(d(u,v)\) is the shortest-path distance from \(u\) to \(v\).

When `wf_improved=True`, the Wasserman–Faust correction is applied:

\[
C_{WF}(u) = C(u)\frac{r(u)}{n-1}
\]

where \(n\) is the total number of nodes in the graph.

The correction reduces centrality scores for nodes that can reach only a small fraction of the graph.

### Behaviour and limitations

- Supports directed and undirected graphs.
- Handles disconnected graphs and isolated nodes.
- Returns an empty dictionary for an empty graph.
- Single-node graphs have centrality zero.
- Isolated nodes have centrality zero.
- Edge weights are ignored; all edges are treated as having unit length.
- Invalid parameter types raise `TypeError`.
- Invalid direction values raise `ValueError`.

### Complexity

For a graph with \(V\) nodes and \(E\) edges:

- Adjacency-list construction: \(O(V+E)\).
- Each BFS traversal: \(O(V+E)\).
- Total time complexity: \(O(V(V+E))\).
- Space complexity: \(O(V+E)\).

### Tests

The implementation is tested against NetworkX for connected and disconnected graphs, directed graphs in both directions, and different parameter settings.

## Betweenness Centrality

Betweenness centrality measures how often a node lies on shortest paths between other pairs of nodes.

A node with high betweenness centrality acts as an important intermediary in the network, connecting different parts of the graph.

The implementation uses **Brandes' algorithm**, with breadth-first search (BFS) for unweighted graphs. Both directed and undirected graphs are supported.

### Basic usage

```python
from graph_analysis import GraphToolkit
from graph_analysis.algorithms import betweenness_centrality

graph = GraphToolkit()

graph.add_edge("A", "B")
graph.add_edge("B", "C")
graph.add_edge("C", "D")

centrality = betweenness_centrality(graph)

for node, score in centrality.items():
    print(node, score)
```

### Parameters

The function supports one optional parameter:

| Parameter | Default | Description |
|---|---|---|
| `normalized` | `True` | Whether to normalise centrality values. |

When `normalized=True`, values are normalised according to the standard NetworkX convention:

- Undirected graphs: divide by \((n-1)(n-2)/2\).
- Directed graphs: divide by \((n-1)(n-2)\).

When `normalized=False`, raw betweenness centrality values are returned.

### Mathematical definition

Betweenness centrality of a node \(v\) is defined as

\[
C_B(v) =
\sum_{s \ne v \ne t}
\frac{\sigma_{st}(v)}{\sigma_{st}}
\]

where:

- \(\sigma_{st}\) is the total number of shortest paths from node \(s\) to node \(t\).
- \(\sigma_{st}(v)\) is the number of those shortest paths that pass through node \(v\).

The normalised values are obtained by dividing the raw scores by the maximum possible number of node pairs, excluding the node itself.

### Algorithm

The implementation uses Brandes' algorithm:

1. Perform BFS from each source node.
2. Calculate shortest-path distances.
3. Count the number of shortest paths to each node.
4. Record predecessor relationships.
5. Accumulate dependencies in reverse BFS order.
6. Apply the appropriate normalisation.

For undirected graphs, each pair of nodes is encountered in both directions. The accumulated values are therefore divided by two before normalisation.

### Behaviour and limitations

- Supports directed and undirected graphs.
- Handles disconnected graphs and isolated nodes.
- Returns an empty dictionary for an empty graph.
- Graphs with at most two nodes have zero betweenness centrality.
- Edge weights are ignored; all edges are treated as having unit length.
- Invalid `normalized` parameter types raise `TypeError`.
- Results are compatible with NetworkX's standard betweenness centrality convention.

### Complexity

For a graph with \(V\) nodes and \(E\) edges:

- Adjacency-list construction: \(O(V+E)\).
- BFS and dependency accumulation per source: \(O(V+E)\).
- Total time complexity: \(O(V(V+E))\).
- Auxiliary space complexity: \(O(V+E)\).

### Tests

The implementation is tested against NetworkX for directed and undirected graphs, disconnected graphs, multiple shortest paths, normalised and unnormalised values, and invalid parameter types.

## Minimum Spanning Trees

The library provides two minimum spanning tree algorithms:

- `kruskal()` — uses Kruskal's algorithm with a Union-Find data structure.
- `prim()` — uses Prim's algorithm with a binary heap.

Both algorithms operate on undirected graphs.
For disconnected graphs, they return a minimum spanning forest.

### Usage

```python
from graph_analysis.graph_toolkit import GraphToolkit
from graph_analysis.algorithms.spanning_tree import kruskal, prim

graph = GraphToolkit(directed=False)

graph.add_edge("A", "B", weight=2.0)
graph.add_edge("A", "C", weight=1.0)
graph.add_edge("B", "C", weight=3.0)
graph.add_edge("C", "D", weight=2.0)

kruskal_edges, kruskal_weight = kruskal(graph)
prim_edges, prim_weight = prim(graph)

print("Kruskal:", kruskal_edges, kruskal_weight)
print("Prim:", prim_edges, prim_weight)
```

Both functions return a tuple containing:

- `selected_edges`: A list of `(source, target, weight)` tuples.
- `total_weight`: The sum of the selected edge weights.

### Behaviour and validation

- Missing edge weight attributes default to `1.0`.
- Negative edge weights are supported.
- Disconnected graphs produce a minimum spanning forest.
- Isolated nodes are included implicitly as separate components.
- Empty graphs and single-node graphs return an empty edge list and a total weight of `0`.
- Directed graphs raise `ValueError`.
- Invalid edge weights raise `TypeError` or `ValueError`, depending on the validation failure.
- When multiple minimum spanning trees have the same total weight, either algorithm may return one of several valid solutions.

### Time complexity

| Algorithm | Time complexity | Main data structure |
|---|---|---|
| Kruskal | \(O(E \log E)\) | Union-Find |
| Prim | \(O((V + E) \log V)\) | Binary heap |

Here, \(V\) is the number of vertices and \(E\) is the number of edges.

## Topological Sorting

The library provides two algorithms for computing a topological ordering of a directed acyclic graph (DAG):

- `topological_sort()` — uses Kahn's algorithm with an in-degree counter and a queue.
- `topological_sort_dfs()` — uses iterative depth-first search with three-state cycle detection.

Both algorithms return a list of nodes in topological order. For every directed edge `u -> v`, node `u` appears before node `v`.

### Usage

```python
from graph_analysis.graph_toolkit import GraphToolkit
from graph_analysis.algorithms import (
    topological_sort,
    topological_sort_dfs,
)

graph = GraphToolkit(directed=True)

graph.add_edge("A", "C")
graph.add_edge("B", "C")
graph.add_edge("B", "D")
graph.add_edge("C", "E")
graph.add_edge("D", "F")
graph.add_edge("E", "F")

kahn_order = topological_sort(graph)
dfs_order = topological_sort_dfs(graph)

print("Kahn:", kahn_order)
print("DFS:", dfs_order)
```

### Behaviour and validation

- Both algorithms require a directed graph.
- Directed cycles, including self-loops, raise `ValueError`.
- Empty graphs return an empty list.
- Isolated nodes are included in the resulting ordering.
- Disconnected directed acyclic graphs are supported.
- Multiple valid topological orderings may exist, so the two algorithms are not guaranteed to return identical results.
- The DFS implementation uses an explicit stack instead of recursion, avoiding Python's recursion-depth limit.

### Time complexity

| Algorithm | Time complexity | Main data structure |
|---|---|---|
| Kahn's algorithm | \(O(V + E)\) | Queue and in-degree counter |
| Iterative DFS | \(O(V + E)\) | Explicit stack and state dictionary |

Here, \(V\) is the number of vertices and \(E\) is the number of edges.

## Strongly Connected Components

The library provides two algorithms for finding strongly connected components (SCCs) in directed graphs:

- `strongly_connected_components()` — implements Kosaraju's algorithm using two iterative depth-first searches.
- `tarjan()` — implements Tarjan's algorithm using discovery indices, low-link values and an iterative depth-first search.

A strongly connected component is a maximal set of vertices in which every vertex is reachable from every other vertex.

### Usage

```python
from graph_analysis.graph_toolkit import GraphToolkit
from graph_analysis.algorithms import (
    strongly_connected_components,
    tarjan,
)

graph = GraphToolkit(directed=True)

graph.add_edge("A", "B")
graph.add_edge("B", "A")
graph.add_edge("B", "C")
graph.add_edge("C", "D")
graph.add_edge("D", "C")
graph.add_edge("D", "E")

kosaraju_components = strongly_connected_components(graph)
tarjan_components = tarjan(graph)

print("Kosaraju:", kosaraju_components)
print("Tarjan:", tarjan_components)
```

Both algorithms return a list of sets, where each set represents one strongly connected component.

The order of components is not guaranteed, and the two algorithms may return components in different orders.

### Algorithm comparison

| Property | Kosaraju | Tarjan |
|---|---|---|
| DFS passes | Two | One |
| Transposed graph | Required | Not required |
| Discovery indices | No | Yes |
| Low-link values | No | Yes |
| Iterative implementation | Yes | Yes |
| Time complexity | \(O(V + E)\) | \(O(V + E)\) |
| Auxiliary space | \(O(V + E)\) | \(O(V)\) |

Both implementations use explicit stacks instead of recursion, avoiding Python's recursion-depth limit.

Kosaraju constructs a reverse adjacency representation of the graph. Tarjan operates directly on the original graph and uses low-link values to identify component roots.

### Behaviour and validation

- Both algorithms require a directed graph.
- Undirected graphs raise `ValueError`.
- Empty graphs return an empty list.
- Isolated vertices are returned as individual components.
- Self-loops are supported.
- Disconnected directed graphs are supported.

### Complexity

Both algorithms run in \(O(V + E)\) time, where \(V\) is the number of vertices and \(E\) is the number of edges.

Kosaraju requires \(O(V + E)\) auxiliary space because it stores the transposed adjacency representation.

Tarjan requires \(O(V)\) auxiliary space for its indices, low-link values and stacks, in addition to the graph's existing storage.

## Articulation Points and Bridges

The library provides an algorithm for finding articulation points and bridges in undirected graphs:

- `articulation_points_and_bridges()` — uses an iterative depth-first search with discovery times and low-link values to identify both articulation points and bridges in a single traversal.

An **articulation point** is a vertex whose removal increases the number of connected components.

A **bridge** is an edge whose removal increases the number of connected components.

### Usage

```python
from graph_analysis.graph_toolkit import GraphToolkit
from graph_analysis.algorithms import articulation_points_and_bridges

graph = GraphToolkit(directed=False)

graph.add_edge("A", "B")
graph.add_edge("B", "C")
graph.add_edge("C", "A")
graph.add_edge("C", "D")
graph.add_edge("D", "E")

points, bridges = articulation_points_and_bridges(graph)

print("Articulation points:", points)
print("Bridges:", bridges)
```

The function returns a tuple containing:

- A set of articulation points.
- A list of bridges represented as `(parent, child)` tuples.

The orientation of a bridge tuple follows the DFS traversal and does not imply a directed edge.

### Algorithm

The implementation uses an iterative depth-first search (DFS) with:

- Discovery times to record when vertices are first visited.
- Low-link values to track the earliest reachable discovery time.
- Parent relationships to distinguish tree edges from back edges.
- Child counts to handle DFS root vertices correctly.

For a non-root vertex, its parent is an articulation point if a child has a low-link value greater than or equal to the parent's discovery time.

An edge from a parent to a DFS child is a bridge if the child's low-link value is strictly greater than the parent's discovery time.

A DFS root is an articulation point if it has more than one DFS child.

The algorithm identifies articulation points and bridges in the same traversal.

### Behaviour and validation

- The algorithm requires an undirected graph.
- Directed graphs raise `ValueError`.
- Empty graphs return `(set(), [])`.
- Isolated vertices are supported.
- Disconnected graphs are supported.
- The graph may contain vertices of different hashable types.
- The implementation uses an explicit stack instead of recursion, avoiding Python's recursion-depth limit.

### Complexity

The algorithm runs in \(O(V + E)\) time and requires \(O(V)\) auxiliary space, where \(V\) is the number of vertices and \(E\) is the number of edges.

## Cycle Detection

The library provides two functions for detecting cycles in directed and undirected graphs:

- `has_cycle()` — returns whether the graph contains at least one cycle.
- `find_cycle()` — returns one cycle as a list of nodes, or `None` if no cycle exists.

Both functions use an iterative depth-first search (DFS).

### Usage

```python
from graph_analysis.graph_toolkit import GraphToolkit
from graph_analysis.algorithms.cycle_detection import (
    has_cycle,
    find_cycle,
)

graph = GraphToolkit(directed=True)

graph.add_edge("A", "B")
graph.add_edge("B", "C")
graph.add_edge("C", "A")

print("Contains cycle:", has_cycle(graph))
print("Cycle:", find_cycle(graph))
```

A possible result is:

```text
Contains cycle: True
Cycle: ['A', 'B', 'C', 'A']
```

The exact cycle and traversal order are not guaranteed.

### Algorithm

The implementation uses iterative DFS with three vertex states:

| State | Meaning |
|---|---|
| WHITE | Not visited |
| GRAY | Currently being explored |
| BLACK | Fully processed |

For directed graphs, an edge to a GRAY vertex indicates a cycle.

For undirected graphs, the edge leading back to the parent vertex is ignored to avoid reporting ordinary DFS tree edges as cycles.

When a cycle is found, the implementation reconstructs the corresponding vertex sequence using parent relationships.

The implementation uses an explicit stack instead of recursion, avoiding Python's recursion-depth limit.

### Behaviour and validation

- Both directed and undirected graphs are supported.
- Self-loops are considered cycles.
- Disconnected graphs are supported.
- Empty graphs return `False` from `has_cycle()` and `None` from `find_cycle()`.
- A graph without cycles returns `False` or `None`, respectively.
- `find_cycle()` returns at most one cycle; it does not enumerate all cycles.
- The returned cycle is represented as a list whose first and last nodes are equal.

### Complexity

Both functions run in \(O(V + E)\) time and require \(O(V)\) auxiliary space, where \(V\) is the number of vertices and \(E\) is the number of edges.

## PageRank

The library provides three PageRank implementations with different performance characteristics and use cases.

### Implementations

| Implementation | Description | Recommended use |
|---|---|---|
| `pagerank()` | Pure Python power iteration | Reference implementation and single calculations |
| `pagerank_csr()` | NumPy/SciPy implementation using a CSC transition matrix | Sparse matrix calculations |
| `PageRankEngine` | Reusable CSR transition matrix | Repeated calculations on an unchanged graph |

### Basic usage

```python
from graph_analysis.algorithms.pagerank import pagerank

scores = pagerank(graph, alpha=0.85)

for node, score in sorted(
    scores.items(),
    key=lambda item: item[1],
    reverse=True,
):
    print(node, score)
```

### CSR implementation

```python
from graph_analysis.algorithms.pagerank_csr import pagerank_csr

scores = pagerank_csr(graph, alpha=0.85)
```

The CSR implementation uses a sparse transition matrix and vectorised matrix multiplication.

### Reusable PageRankEngine

When calculating PageRank repeatedly on the same graph, the transition matrix can be constructed once and reused.

```python
from graph_analysis.algorithms.pagerank_engine import PageRankEngine

engine = PageRankEngine(graph)

for alpha in (0.70, 0.80, 0.85, 0.90, 0.95):
    scores = engine.calculate(alpha=alpha)
```

**Important:** `PageRankEngine` represents a snapshot of the graph at construction time.
Changes to the original graph are not reflected in an existing engine. Create a new engine after modifying the graph.

### Features

- Directed and undirected graphs
- Unweighted connectivity; edge weights are ignored
- Uniform initial rank and teleportation
- Uniform redistribution of dangling-node rank
- Configurable damping factor (`alpha`)
- Configurable convergence tolerance (`tol`)
- Convergence based on the L1 norm
- Optional convergence information using `return_info=True`

All implementations return a dictionary mapping nodes to PageRank scores.
With `return_info=True`, they return a tuple containing the scores and
convergence information (`iterations`, `error` and `converged`).

For non-empty graphs, the PageRank scores sum to 1.

### Performance

Benchmarks were performed using randomly generated directed and undirected graphs, with different node counts and edge densities.

For repeated calculations on a graph with 1,000 nodes and approximately 200,000 directed edges:

| Method | Five calculations |
|---|---:|
| Normal PageRank | 216.008 ms |
| Reusable PageRankEngine | 3.399 ms |

This corresponds to a **63.56× speedup** for the five calculations,
excluding the one-time engine construction cost.

Including engine construction:

| Method | Total time |
|---|---:|
| Normal PageRank, five calculations | 216.008 ms |
| Engine construction and five calculations | 39.167 ms |

This corresponds to an overall speedup of approximately **5.52×**.

The results illustrate the benefit of separating sparse matrix construction from repeated numerical calculations.

Benchmark results are specific to the tested hardware, graph structure and software versions.

---

## Community Detection

The library currently provides two principal community-detection algorithms:

- Louvain
- Label Propagation

Both operate on undirected graphs and return communities as a list of sets containing the original graph nodes.

### Louvain

The Louvain method detects communities by optimising modularity through local node movements followed by graph aggregation.

```python
from graph_analysis.algorithms.community import louvain_communities

communities = louvain_communities(
    graph,
    resolution=1.0,
    seed=42,
)

for index, community in enumerate(communities):
    print(f"Community {index}: {community}")
```

The implementation supports:

| Parameter | Description |
|---|---|
| `weight` | Edge attribute used as the edge weight |
| `resolution` | Resolution parameter controlling community granularity |
| `threshold` | Minimum modularity improvement between levels |
| `max_iter` | Maximum local-movement iterations |
| `max_levels` | Maximum number of aggregation levels |
| `order_strategy` | Node visitation order |
| `seed` | Random seed for shuffled node order |

The `order_strategy` parameter supports:

- `original`: Preserve the original node insertion order.
- `sorted`: Process nodes in sorted order.
- `shuffled`: Shuffle node visitation order during local optimisation.

The default is `original`.

Example using shuffled node order:

```python
communities = louvain_communities(
    graph,
    resolution=1.0,
    order_strategy="shuffled",
    seed=42,
)
```

The original and sorted strategies are deterministic for an unchanged graph and execution environment. Shuffled order can produce alternative local optima.

### Label Propagation

Label Propagation assigns each node an initial unique label. Nodes then adopt the most strongly represented neighbouring label.

The implementation uses asynchronous updates: nodes updated earlier in an iteration can influence nodes updated later in the same iteration.

```python
from graph_analysis.algorithms.label_propagation import label_propagation

communities = label_propagation(
    graph,
    max_iter=100,
    seed=42,
)

for index, community in enumerate(communities):
    print(f"Community {index}: {community}")
```

Features:

- Weighted label voting
- Random tie-breaking
- Configurable maximum iterations
- Reproducibility through a random seed
- Optional convergence information
- Isolated nodes remain singleton communities
- Zero-weight edges do not contribute to voting

To obtain convergence information:

```python
communities, info = label_propagation(
    graph,
    max_iter=100,
    seed=42,
    return_info=True,
)

print("Iterations:", info["iterations"])
print("Converged:", info["converged"])
```

Label Propagation is computationally inexpensive, but its results can be sensitive to random initial conditions and update order. Different seeds can produce different partitions, including a collapse into a single community.

### Comparing the algorithms

The algorithms have different characteristics:

| Property | Louvain | Label Propagation |
|---|---|---|
| Main objective | Modularity optimisation | Neighbour-label agreement |
| Randomness | Optional through shuffled order | Random tie-breaking and update order |
| Weighted edges | Yes | Yes |
| Hierarchical aggregation | Yes | No |
| Typical performance | Moderate | Fast |
| Main limitation | Local optima and resolution sensitivity | Instability and possible community collapse |

Louvain generally provides more reliable results on the tested synthetic graphs, particularly when community structure is moderately difficult to detect.

Label Propagation can be significantly faster, but its stochastic behaviour needs to be considered when interpreting results.

---

## Community Detection Experiments

Several experiments have been conducted to investigate algorithm quality, stability and performance.

The experiments use synthetic graphs with known planted community structures. This makes it possible to compare detected communities with the original structure using the Adjusted Rand Index (ARI).

### Louvain performance

The implementation has been compared with NetworkX Louvain on graphs of different sizes and densities.

Representative results:

| Graph | Nodes | Our time | NetworkX time | Speedup |
|---|---:|---:|---:|---:|
| Easy | 600 | 32.34 ms | 73.26 ms | 2.26× |
| Medium | 600 | 62.00 ms | 107.53 ms | 1.73× |
| Hard | 600 | 72.09 ms | 87.27 ms | 1.21× |
| Easy | 1,000 | 76.78 ms | 200.00 ms | 2.61× |
| Medium | 1,000 | 140.92 ms | 223.54 ms | 1.59× |
| Hard | 1,000 | 148.10 ms | 211.50 ms | 1.43× |

The implementation was faster in all six reported comparisons.

Modularity values were generally close to those obtained from NetworkX.

However, high modularity does not necessarily mean that the detected communities correspond to the planted communities. This is particularly important for graphs with weak community structure.

### Label Propagation stability

Both asynchronous and synchronous Label Propagation variants have been investigated.

The experiments show that:

- Asynchronous updates are generally faster.
- Synchronous updates can be more stable on some graph structures.
- Both variants can collapse into a single community.
- Multiple restarts can improve results on moderately difficult graphs.
- Multiple restarts do not solve the hardest tested cases.

On easy graphs, a single run often recovers the planted communities. On medium graphs, results are more variable. On hard graphs, both variants frequently fail to recover the planted structure.

The synchronous variant is currently experimental and is not part of the stable public API.

### Louvain order sensitivity

Louvain uses sequential local node movements. Consequently, the order in which nodes are processed can influence the resulting partition.

Three strategies have been investigated:

| Strategy | Behaviour |
|---|---|
| Original | Uses graph insertion order |
| Sorted | Uses sorted node order |
| Shuffled | Randomises node order |

Experiments across easy, medium and hard synthetic graphs produced the following results:

| Graph | Strategy | Mean ARI | Unique partitions | Time |
|---|---|---:|---:|---:|
| Easy | Original | 1.00000 | 1.00 | 64.42 ms |
| Easy | Sorted | 1.00000 | 1.00 | 72.50 ms |
| Easy | Shuffled | 1.00000 | 1.00 | 73.29 ms |
| Medium | Original | 0.97682 | 1.00 | 126.43 ms |
| Medium | Sorted | 0.97682 | 1.00 | 123.59 ms |
| Medium | Shuffled | 0.97848 | 6.40 | 142.40 ms |
| Hard | Original | 0.00807 | 1.00 | 157.86 ms |
| Hard | Sorted | 0.00807 | 1.00 | 160.32 ms |
| Hard | Shuffled | 0.01506 | 30.00 | 196.42 ms |

Each graph was evaluated using 30 runs per strategy across 20 graph instances.

The main observations are:

- Original and sorted order produced deterministic results in these experiments.
- Shuffled order introduced alternative partitions.
- Shuffling slightly improved mean ARI on medium and hard graphs.
- The improvement came at a higher computational cost.
- On hard graphs, ARI remained very low regardless of strategy.

The default strategy remains `original`. Shuffled order is available for exploring alternative local optima.

### Multi-start Louvain

Multiple shuffled runs can generate a collection of candidate partitions.

A multi-start approach can select the candidate with the highest modularity, or use other criteria to compare the resulting partitions.

The experiments indicate:

- Medium graphs generally benefit from a small number of restarts.
- Improvements tend to plateau after several runs.
- Hard graphs produce much more diverse partitions.
- Selecting the highest-modularity partition does not necessarily select the partition that best matches the planted communities.

This last point is important: modularity and recovery of a known ground-truth partition are related, but they are not equivalent objectives.

### Consensus clustering

Consensus clustering was investigated as an experimental way to combine multiple Louvain partitions.

The procedure is:

1. Generate multiple candidate partitions using shuffled Louvain runs.
2. Construct a co-association matrix.
3. For each node pair, calculate how frequently the nodes appear in the same community.
4. Retain relationships whose co-association frequency exceeds a selected threshold.
5. Construct a weighted consensus graph.
6. Run Louvain on the consensus graph.

The threshold controls the density of the consensus graph.

A low threshold retains more relationships and can produce overly dense graphs. A high threshold can fragment the graph into many small communities.

### Consensus validation

The consensus approach was evaluated using 40 candidate partitions per graph and 20 independent graph instances for each of the medium and hard graph configurations.

The comparison used paired differences in ARI between consensus clustering and the best-modularity candidate from the same 40 runs.

Selected results:

| Graph | Threshold | Mean ARI improvement | Median improvement | 95% bootstrap CI |
|---|---:|---:|---:|---:|
| Medium | 0.475 | ≈ 0.00000 | 0.00000 | -0.00099 to 0.00099 |
| Medium | 0.500 | ≈ 0.00000 | 0.00000 | -0.00099 to 0.00099 |
| Medium | 0.525 | ≈ 0.00000 | 0.00000 | -0.00099 to 0.00099 |
| Hard | 0.475 | 0.02614 | 0.00582 | 0.00732 to 0.04778 |
| Hard | 0.500 | 0.02169 | 0.01078 | 0.00449 to 0.04110 |
| Hard | 0.525 | 0.02421 | 0.00984 | 0.00607 to 0.04550 |

The Hard graph results show a positive mean ARI difference across all three thresholds. Improvements were observed in 13–14 of the 20 graph instances.

However, the improvements were unevenly distributed.

Paired Wilcoxon tests were also performed. After Holm correction for the three threshold comparisons, none of the p-values remained below 0.05:

| Threshold | Original p-value | Holm-adjusted p-value |
|---|---:|---:|
| 0.475 | 0.05317 | 0.10634 |
| 0.500 | 0.08969 | 0.10634 |
| 0.525 | 0.02664 | 0.07992 |

The individual bootstrap confidence intervals are not adjusted for multiple comparisons.

The current interpretation is:

- Consensus clustering did not provide a measurable improvement on medium graphs.
- It showed a promising exploratory improvement on hard graphs.
- The statistical evidence is not yet sufficient to claim a robust general improvement.
- Consensus construction introduces additional computational cost.
- Threshold selection strongly affects graph density and the resulting partition.

**Status:** Consensus clustering remains experimental and is currently implemented in benchmark examples rather than the stable public API.


## Network Flow

The library provides two implementations of the maximum-flow problem:

- Edmonds–Karp
- Dinic

Both algorithms operate on directed graphs and support antiparallel edges, self-loops and non-negative edge capacities.

### Usage

Capacities are stored as edge attributes. The default attribute name is `capacity`.

```python
from graph_analysis import GraphToolkit
from graph_analysis.algorithms.flow import edmonds_karp
from graph_analysis.algorithms.dinic import dinic_max_flow

graph = GraphToolkit(directed=True)

graph.add_edge("s", "a", capacity=10)
graph.add_edge("s", "b", capacity=5)
graph.add_edge("a", "b", capacity=15)
graph.add_edge("a", "t", capacity=10)
graph.add_edge("b", "t", capacity=10)

max_flow = edmonds_karp(graph, "s", "t")

print(max_flow)
```

Dinic can be used in the same way:

```python
max_flow = dinic_max_flow(graph, "s", "t")

print(max_flow)
```

### Returning individual edge flows

Both implementations support `return_flows=True`.

```python
max_flow, flows = dinic_max_flow(
    graph,
    "s",
    "t",
    return_flows=True,
)

print("Maximum flow:", max_flow)

for edge, flow in flows.items():
    print(f"{edge}: {flow}")
```

The returned dictionary maps each original edge `(u, v)` to its calculated flow.

### Implementation details

Both algorithms use an adjacency-list residual graph. Every original edge has its own forward and reverse residual edge.

This representation is important when the original graph contains edges in both directions. Each original edge must retain an independent residual pair.

**Edmonds–Karp**

- Uses breadth-first search to find augmenting paths.
- Selects paths with the fewest edges in the residual graph.
- Updates residual capacities after each augmentation.

**Dinic**

- Builds a level graph using breadth-first search.
- Uses depth-first search to find blocking flows.
- Maintains current-edge pointers to avoid repeatedly examining exhausted edges.
- Uses an iterative DFS implementation to avoid Python recursion-depth limitations.

### Constraints and validation

The implementations require:

- A directed graph.
- Existing, distinct source and sink nodes.
- A capacity attribute on every edge.
- Numeric, finite and non-negative capacities.

The `capacity` parameter must be a string, and `return_flows` must be a boolean.

Invalid parameter types raise `TypeError`. Invalid graph configurations or capacity values raise `ValueError`.

Boolean values are not accepted as capacities.

Capacities are converted to floating-point values internally. Consequently, very large integers may lose precision.

The underlying `GraphToolkit` directed graph uses NetworkX `DiGraph`, which does not support parallel edges. Antiparallel edges are supported.

### Time complexity

| Algorithm | General worst-case time complexity |
|---|---|
| Edmonds–Karp | O(VE²) |
| Dinic | O(V²E) |

Here, V is the number of vertices and E is the number of edges.

The practical performance depends strongly on graph structure. Dinic is particularly effective on several layered and bipartite networks, while Edmonds–Karp can remain competitive on simple sparse structures.

### Benchmark results

The implementations were compared using synthetic graph topologies. The table shows representative median execution times from five runs.

| Topology | Nodes | Edges | Edmonds–Karp | Dinic | Speedup |
|---|---:|---:|---:|---:|---:|
| Chain | 1501 | 1500 | 2.141 ms | 2.747 ms | 0.78x |
| Layered 20×8 | 162 | 2840 | 74.407 ms | 3.775 ms | 19.71x |
| Layered 40×8 | 322 | 11280 | 663.585 ms | 15.465 ms | 42.91x |
| Bipartite 30 | 62 | 960 | 19.271 ms | 1.553 ms | 12.41x |
| Bipartite 60 | 122 | 3720 | 141.451 ms | 5.325 ms | 26.56x |
| Grid 20×20 | 400 | 760 | 0.907 ms | 0.745 ms | 1.22x |
| Grid 40×40 | 1600 | 3120 | 5.483 ms | 3.949 ms | 1.39x |

The results demonstrate that neither implementation is universally faster.

- Edmonds–Karp was faster on the tested chain.
- Dinic performed substantially better on the layered and bipartite graphs.
- Dinic showed a more modest advantage on grid graphs.

Additional scaling experiments investigated the effect of increasing graph depth and width. On the tested layered networks, Dinic's relative advantage increased as the network became wider and more complex.

These results are specific to the tested graph generators, hardware and software environment.

### Correctness validation

Both implementations have been tested against NetworkX maximum-flow results.

Additional tests cover:

- Flow conservation.
- Capacity constraints.
- Maximum-flow/minimum-cut equality.
- Antiparallel edges.
- Self-loops.
- Zero and fractional capacities.
- Very small capacities.
- Mixed capacity scales.
- Disconnected sinks.
- Long paths exceeding the normal Python recursion limit.


## Visualisation

The visualisation module provides reusable graph drawing functions
built on Matplotlib and NetworkX.

### Layouts

`compute_layout()` supports four layouts:

- `spring` – force-directed layout.
- `circular` – nodes arranged in a circle.
- `shell` – nodes arranged in concentric shells.
- `kamada_kawai` – energy-based layout.

A predefined position dictionary can also be supplied to reuse
node positions across multiple visualisations.

### Basic graph drawing

`GraphToolkit.draw()` provides a convenient interface for basic
graph visualisation.

```python
from graph_analysis import GraphToolkit

graph = GraphToolkit(directed=False)

graph.add_edge("A", "B", weight=2)
graph.add_edge("B", "C", weight=3)
graph.add_edge("C", "A", weight=1)

fig, ax, positions = graph.draw(
    weighted_labels=True,
    show=False,
)
```

The lower-level `draw_graph()` function provides additional options,
including custom node colours, colour maps and shortest-path
highlighting.

### Shortest-path highlighting

A path can be highlighted by passing its node sequence to
`draw_graph()`.

```python
from graph_analysis.algorithms import (
    dijkstra,
    reconstruct_path,
)
from graph_analysis.visualization import draw_graph

distances, predecessors = dijkstra(graph, "A")

path = reconstruct_path(predecessors, "A", "C")

fig, ax, positions = draw_graph(
    graph,
    highlight_path=path,
    show=False,
)
```

The shortest-path algorithm and path reconstruction are separate
from visualisation.

### Community visualisation

`community_node_colors()` converts community assignments into
node colours in graph node order.

`draw_community_centrality()` combines community membership and
centrality in one visualisation:

- Node colours represent community membership.
- Node sizes represent centrality values.

```python
from graph_analysis.algorithms import (
    louvain_communities,
    betweenness_centrality,
)
from graph_analysis.visualization import (
    draw_community_centrality,
)

communities = louvain_communities(
    graph,
    weight="weight",
    seed=42,
)

centrality = betweenness_centrality(graph)

fig, ax, positions = draw_community_centrality(
    graph,
    communities,
    centrality,
    show=False,
)
```

### Centrality visualisation

`node_metric_values()` aligns metric dictionaries with graph node
order and validates their values.

`node_metric_sizes()` scales metric values into visual node sizes.

`draw_centrality_comparison()` creates three side-by-side
visualisations of:

- Degree centrality
- Closeness centrality
- Betweenness centrality

All three plots use the same node positions, making structural
differences easier to compare.

### Visualisation examples

The `examples/` directory contains standalone examples:

| Example | Purpose |
|---|---|
| `shortest_path_visualization.py` | Highlight a shortest path |
| `community_visualization.py` | Visualise detected communities |
| `centrality_visualization.py` | Visualise centrality values |
| `centrality_comparison.py` | Compare centrality measures |
| `community_centrality_visualization.py` | Combine community colours and centrality-based node sizes |

Visualisation functions return Matplotlib figures, axes and node
positions, allowing further customisation before displaying or
saving the result.

---

## Examples

The `examples/` directory contains standalone programs demonstrating algorithm usage and experiments.

Examples include:

| Example | Purpose |
|---|---|
| PageRank benchmarks | Compare Python, CSR and reusable engine implementations |
| Louvain benchmarks | Compare performance and modularity against NetworkX |
| Louvain resolution study | Investigate the effect of the resolution parameter |
| Louvain order sensitivity | Compare original, sorted and shuffled node orders |
| Louvain multi-start | Investigate candidate diversity across restarts |
| Louvain consensus | Evaluate consensus clustering |
| Consensus validation | Perform paired statistical comparisons |
| Label Propagation benchmarks | Compare asynchronous and synchronous variants |
| Maximum flow example | Demonstrate maximum flow and individual edge flows |
| Maximum flow benchmarks | Benchmark Edmonds–Karp |
| Maximum flow comparison | Compare Edmonds–Karp and Dinic |
| Flow topology benchmarks | Compare algorithms on different graph structures |
| Flow scaling benchmarks | Investigate scaling with graph size and topology |

Run an example from the project root:

```bash
python examples/benchmark_louvain_order_sensitivity.py
```

Some examples are computationally intensive because they use multiple graph instances, random seeds and repeated algorithm runs.

---

## Benchmarks

The benchmark programs are designed to compare both execution time and algorithmic quality.

Depending on the algorithm, measurements include:

- Execution time
- Modularity
- Number of detected communities
- Adjusted Rand Index (ARI)
- Stability across random seeds
- Number of unique partitions
- Convergence and iteration counts

NetworkX is used as a reference implementation where appropriate.

For community-detection experiments, synthetic graphs with planted community labels are used to evaluate recovery quality.

### Interpreting benchmark results

Benchmark results depend on:

- Hardware and processor
- Python and library versions
- Graph size and density
- Graph generation method
- Random seeds
- Algorithm parameters

Execution time alone is not sufficient to evaluate community-detection algorithms. Quality, stability and agreement with known structure must also be considered.

---

## Tests

The project uses `pytest`.

Run the complete test suite:

```bash
pytest -q
```

Run tests for a specific algorithm:

```bash
pytest -q tests/test_community.py
pytest -q tests/test_label_propagation.py
pytest -q tests/test_pagerank.py
pytest -q tests/test_flow.py
pytest -q tests/test_flow_networkx.py
pytest -q tests/test_flow_properties.py
pytest -q tests/test_dinic.py
pytest -q tests/test_flow_fractional.py
```

Tests cover, where applicable:

- Correctness against reference implementations
- Empty graphs
- Directed and undirected graphs
- Isolated nodes
- Invalid inputs and edge weights
- Boundary conditions
- Convergence behaviour
- Reproducibility
- Graph mutation and data integrity
- Maximum-flow correctness against NetworkX
- Flow conservation and capacity constraints
- Maximum-flow/minimum-cut equality
- Floating-point capacity handling
---

## Project Structure

```text
graph_analysis/
├── src/
│   └── graph_analysis/
│       ├── __init__.py
│       ├── graph_toolkit.py
│       ├── algorithms/
│       │   ├── traversal.py
│       │   ├── shortest_path.py
│       │   ├── bellman_ford.py
│       │   ├── floyd_warshall.py
│       │   ├── floyd_warshall_numpy.py
│       │   ├── spanning_tree.py
│       │   ├── topological_sort.py
│       │   ├── strongly_connected.py
│       │   ├── connectivity.py
│       │   ├── tarjan.py
│       │   ├── centrality.py
│       │   ├── closeness_centrality.py
│       │   ├── betweenness_centrality.py
│       │   ├── pagerank.py
│       │   ├── pagerank_csr.py
│       │   ├── pagerank_engine.py
│       │   ├── community.py
│       │   ├── label_propagation.py
│       │   ├── label_propagation_variants.py
│       │   ├── flow.py
│       │   └── dinic.py
│       └── data_structures/
│           └── union_find.py
├── examples/
│   ├── example_max_flow.py
│   ├── benchmark_max_flow.py
│   ├── benchmark_max_flow_comparison.py
│   ├── benchmark_flow_topologies.py
│   └── benchmark_flow_scaling.py
├── tests/
│   ├── test_flow.py
│   ├── test_flow_networkx.py
│   ├── test_flow_properties.py
│   ├── test_dinic.py
│   └── test_flow_fractional.py
├── results/
├── pyproject.toml
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Development Status

The project is under active development.

The main focus is to:

- Implement and validate fundamental graph algorithms.
- Compare custom implementations with established libraries.
- Investigate algorithmic performance and scalability.
- Evaluate algorithm quality using reproducible experiments.
- Document limitations and experimental findings.

Experimental implementations are kept separate from stable functionality until their correctness, behaviour and practical
 value have been sufficiently evaluated.
