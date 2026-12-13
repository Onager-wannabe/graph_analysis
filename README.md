# Graph Analysis

## Features

### Graph traversal
BFS, DFS

### Shortest paths
Dijkstra, Bellman-Ford, Floyd-Warshall

### Minimum spanning trees
Prim, Kruskal

### Topological sorting

### Strongly connected components

### Connectivity analysis

### Centrality measures
Degree, Closeness, Betweenness

## PageRank

The library provides three PageRank implementations with different performance characteristics and use cases.

### Implementations

| Implementation | Description | Recommended use |
|---|---|---|
| `pagerank()` | Pure Python power iteration | Reference implementation and single calculations |
| `pagerank_csr()` | NumPy/SciPy sparse matrix implementation | Efficient calculations on larger graphs |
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

**Important:** `PageRankEngine` represents a snapshot of the graph at construction time. Changes to the original graph are not reflected in an existing engine. Create a new engine after modifying the graph.

### Features

- Directed and undirected graphs
- Dangling-node handling
- Uniform teleportation
- Configurable damping factor (`alpha`)
- Configurable convergence tolerance
- Optional convergence information
- Negative edge weights are not used; PageRank operates on unweighted connectivity in these implementations.

### Performance

Benchmarks were performed using randomly generated directed and undirected graphs, with different node counts and edge densities.

For repeated calculations on a graph with 1,000 nodes and approximately 200,000 directed edges:

| Method | Five calculations |
|---|---:|
| Normal PageRank | 216.008 ms |
| Reusable PageRankEngine | 3.399 ms |

This corresponds to a **63.56× speedup** when the engine has already been constructed.

Including engine construction:

| Method | Total time |
|---|---:|
| Normal PageRank, five calculations | 216.008 ms |
| Engine construction and five calculations | 39.167 ms |

This corresponds to an overall speedup of approximately **5.52×**.

The results illustrate the benefit of separating sparse matrix construction from repeated numerical calculations.

Benchmark results are specific to the tested hardware, graph structure and software versions.

## Installation

## Usage

## Examples

## Benchmarks

## Tests

