
from collections import Counter

import networkx as nx
import matplotlib.pyplot as plt


class GraphToolkit:
    """
    General-purpose graph implementation.

    Supports:
        - Directed and undirected graphs
        - Weighted edges
        - Graph traversal (BFS / DFS)
        - Shortest paths
        - Connected components
        - Centrality analysis
        - Cycle detection
        - Visualisation
    """

    def __init__(self, directed=False):
        self.directed = directed

        self.graph = (
            nx.DiGraph() if directed else nx.Graph()
        )

    # --------------------------------------------------
    # Graph construction
    # --------------------------------------------------

    def add_node(self, node, **attributes):
        self.graph.add_node(node, **attributes)

    def add_edge(self, source, target, weight=1.0, **attributes):
        self.graph.add_edge(
            source,
            target,
            weight=weight,
            **attributes
        )

    def remove_node(self, node):
        self.graph.remove_node(node)

    def remove_edge(self, source, target):
        self.graph.remove_edge(source, target)

    def nodes(self):
        return list(self.graph.nodes)

    def edges(self):
        return list(self.graph.edges(data=True))

    def number_of_nodes(self):
        return self.graph.number_of_nodes()

    def number_of_edges(self):
        return self.graph.number_of_edges()

    def neighbors(self, node):
        """Return neighbouring nodes."""
        return list(self.graph.neighbors(node))

    def has_node(self, node):
        """Check whether a node exists."""
        return self.graph.has_node(node)

    def is_directed(self):
        """Return whether the graph is directed."""
        return self.directed

    def edge_weight(self, source, target):
        return self.graph[source][target].get("weight", 1.0)
            
    # --------------------------------------------------
    # Graph traversal
    # --------------------------------------------------

    def bfs(self, start):
        return list(nx.bfs_tree(self.graph, start).nodes)

    def dfs(self, start):
        return list(nx.dfs_preorder_nodes(self.graph, start))

    # --------------------------------------------------
    # Shortest paths
    # --------------------------------------------------

    def shortest_path(self, source, target, weighted=False):
        if weighted:
            return nx.shortest_path(
                self.graph,
                source,
                target,
                weight="weight"
            )

        return nx.shortest_path(
            self.graph,
            source,
            target
        )

    def shortest_path_length(self, source, target, weighted=False):
        return nx.shortest_path_length(
            self.graph,
            source,
            target,
            weight="weight" if weighted else None
        )

    # --------------------------------------------------
    # Connectivity
    # --------------------------------------------------

    def connected_components(self):
        if self.directed:
            return list(nx.weakly_connected_components(self.graph))

        return list(nx.connected_components(self.graph))

    def is_connected(self):
        if self.directed:
            return nx.is_weakly_connected(self.graph)

        return nx.is_connected(self.graph)

    # --------------------------------------------------
    # Degree analysis
    # --------------------------------------------------

    def degree_analysis(self):
        if self.directed:
            return {
                "in_degree": dict(self.graph.in_degree()),
                "out_degree": dict(self.graph.out_degree()),
                "degree": dict(self.graph.degree())
            }

        return dict(self.graph.degree())

    # --------------------------------------------------
    # Centrality
    # --------------------------------------------------

    def centrality(self):
        return {
            "degree": nx.degree_centrality(self.graph),
            "betweenness": nx.betweenness_centrality(
                self.graph,
                weight="weight"
            ),
            "closeness": nx.closeness_centrality(self.graph),
        }

    # --------------------------------------------------
    # Cycle analysis
    # --------------------------------------------------

    def find_cycles(self):
        if self.directed:
            return list(nx.simple_cycles(self.graph))

        return nx.cycle_basis(self.graph)

    # --------------------------------------------------
    # Graph statistics
    # --------------------------------------------------

    def statistics(self):
        result = {
            "nodes": self.number_of_nodes(),
            "edges": self.number_of_edges(),
            "directed": self.directed,
            "density": nx.density(self.graph),
        }

        if self.graph.number_of_nodes() > 0:
            result["average_degree"] = (
                sum(dict(self.graph.degree()).values())
                / self.number_of_nodes()
            )

        if self.number_of_nodes() > 0:
            result["components"] = len(
                self.connected_components()
            )

        return result

    # --------------------------------------------------
    # Visualisation
    # --------------------------------------------------

    def draw(self, weighted_labels=False, seed=42):
        plt.figure(figsize=(10, 7))

        pos = nx.spring_layout(
            self.graph,
            seed=seed,
            weight="weight"
        )

        nx.draw_networkx(
            self.graph,
            pos,
            with_labels=True,
            node_color="lightblue",
            node_size=900,
            font_size=10,
            arrows=self.directed
        )

        if weighted_labels:
            labels = nx.get_edge_attributes(
                self.graph, "weight"
            )
            nx.draw_networkx_edge_labels(
                self.graph,
                pos,
                edge_labels=labels
            )

        plt.title("Graph")
        plt.axis("off")
        plt.tight_layout()
        plt.show()

    # --------------------------------------------------
    # Export
    # --------------------------------------------------

    def export_graph(self, filename):
        nx.write_graphml(self.graph, filename)

    def import_graph(self, filename):
        self.graph = nx.read_graphml(filename)
        self.directed = self.graph.is_directed()
