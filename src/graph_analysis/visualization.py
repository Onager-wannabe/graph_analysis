from matplotlib.patches import Patch

import math
from numbers import Real

import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

def compute_layout(
    graph,
    layout="spring",
    pos=None,
    seed=42,
):
    """
    Calculate node positions for graph visualisation.

    Parameters
    ----------
    graph : GraphToolkit
        Graph to visualise.
    layout : str
        spring, circular, shell or kamada_kawai.
    pos : dict or None
        Optional precomputed node positions.
    seed : int
        Random seed for layouts that use randomness.

    Returns
    -------
    dict
        Mapping from nodes to positions.
    """
    nx_graph = graph.graph

    layouts = {
        "spring": lambda: nx.spring_layout(
            nx_graph,
            seed=seed,
            weight="weight",
        ),
        "circular": lambda: nx.circular_layout(nx_graph),
        "shell": lambda: nx.shell_layout(nx_graph),
        "kamada_kawai": lambda: nx.kamada_kawai_layout(
            nx_graph,
            weight="weight",
        ),
    }

    if layout not in layouts:
        raise ValueError(
            f"Unknown layout: {layout}. "
            f"Available layouts: {', '.join(layouts)}"
        )

    if pos is not None:
        if not hasattr(pos, "keys"):
            raise TypeError("pos must be a mapping")

        graph_nodes = set(nx_graph.nodes())
        position_nodes = set(pos.keys())

        missing = graph_nodes - position_nodes
        extra = position_nodes - graph_nodes

        if missing:
            raise ValueError(
                f"Positions missing for nodes: {missing}"
            )

        if extra:
            raise ValueError(
                f"Positions contain unknown nodes: {extra}"
            )

        for node, coordinates in pos.items():
            try:
                coordinates = tuple(coordinates)
            except TypeError:
                raise ValueError(
                    f"Position for node {node!r} must contain "
                    "exactly two coordinates"
                ) from None

            if len(coordinates) != 2:
                raise ValueError(
                    f"Position for node {node!r} must contain "
                    "exactly two coordinates"
                )

            for coordinate in coordinates:
                if (
                    isinstance(coordinate, bool)
                    or not isinstance(coordinate, Real)
                ):
                    raise TypeError(
                        f"Coordinates for node {node!r} "
                        "must be numeric"
                    )

                if not math.isfinite(coordinate):
                    raise ValueError(
                        f"Coordinates for node {node!r} "
                        "must be finite"
                    )

        return pos

    return layouts[layout]()


def community_node_colors(graph, communities):
    """
    Convert a community partition into node colour indices.

    Parameters
    ----------
    graph : GraphToolkit
        Graph whose nodes are being coloured.
    communities : iterable of iterables
        Communities represented as collections of nodes.

    Returns
    -------
    list[int]
        Colour index for each node, in graph.nodes() order.

    Raises
    ------
    ValueError
        If communities do not form a complete, non-overlapping
        partition of the graph nodes.
    """
    graph_nodes = set(graph.nodes())
    node_to_community = {}

    for community_index, community in enumerate(communities):
        community = set(community)

        if not community:
            raise ValueError("Communities must not be empty")

        for node in community:
            if node not in graph_nodes:
                raise ValueError(
                    f"Unknown node in communities: {node!r}"
                )

            if node in node_to_community:
                raise ValueError(
                    f"Node belongs to multiple communities: {node!r}"
                )

            node_to_community[node] = community_index

    missing_nodes = graph_nodes - set(node_to_community)

    if missing_nodes:
        raise ValueError(
            f"Nodes missing from communities: {missing_nodes}"
        )

    return [
        node_to_community[node]
        for node in graph.nodes()
    ]

def node_metric_values(graph, values):
    """
    Return metric values in the same order as graph.nodes().

    Parameters
    ----------
    graph : GraphToolkit
        Graph containing the nodes.
    values : dict
        Mapping from node to a numeric metric value.

    Returns
    -------
    list
        Metric values in graph node order.
    """
    if not hasattr(values, "keys"):
        raise TypeError("values must be a mapping")

    graph_nodes = set(graph.nodes())
    value_nodes = set(values.keys())

    missing = graph_nodes - value_nodes
    extra = value_nodes - graph_nodes

    if missing:
        raise ValueError(f"Missing metric values for nodes: {missing}")

    if extra:
        raise ValueError(f"Unknown nodes in metric values: {extra}")

    result = [values[node] for node in graph.nodes()]

    for value in result:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError("Metric values must be numeric")

        if not math.isfinite(value):
            raise ValueError("Metric values must be finite")

    return result


def node_metric_sizes(
    graph,
    values,
    min_size=300,
    max_size=1800,
):
    """
    Convert node metric values into visual node sizes.

    The returned sizes follow graph.nodes() order.
    """
    for name, value in (
        ("min_size", min_size),
        ("max_size", max_size),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(value)
        ):
            raise ValueError(f"{name} must be a finite number")

    if min_size <= 0:
        raise ValueError("min_size must be positive")

    if max_size < min_size:
        raise ValueError("max_size must be >= min_size")

    metric_values = node_metric_values(graph, values)

    if not metric_values:
        return []

    minimum = min(metric_values)
    maximum = max(metric_values)

    if minimum == maximum:
        midpoint = (min_size + max_size) / 2
        return [midpoint] * len(metric_values)

    return [
        min_size
        + (value - minimum)
        / (maximum - minimum)
        * (max_size - min_size)
        for value in metric_values
    ]

def draw_graph(
    graph,
    layout="spring",
    pos=None,
    node_color="lightblue",
    node_size=900,
    edge_color="grey",
    edge_width=1.0,
    with_labels=True,
    labels=None,
    weighted_labels=False,
    highlight_path=None,
    path_node_color="orange",
    path_edge_color="red",
    path_edge_width=3.0,
    cmap=None,
    font_size=10,
    title="Graph",
    figsize=(10, 7),
    seed=42,
    ax=None,
    node_colorbar=False,
    colorbar_label="Node value",
    show=True,
):
    """
    Draw a GraphToolkit graph using Matplotlib and NetworkX.

    Returns
    -------
    tuple
        (fig, ax, pos)
    """

    nx_graph = graph.graph

    if highlight_path is not None:
        highlight_path = list(highlight_path)

    positions = compute_layout(
        graph,
        layout=layout,
        pos=pos,
        seed=seed,
    )

    if highlight_path is not None:
        if len(highlight_path) < 2:
            raise ValueError(
                "highlight_path must contain at least two nodes"
            )

        for node in highlight_path:
            if node not in nx_graph:
                raise ValueError(
                    f"Node {node!r} is not in the graph"
                )

        path_edges = list(
            zip(highlight_path[:-1], highlight_path[1:])
        )

        for u, v in path_edges:
            if not nx_graph.has_edge(u, v):
                raise ValueError(
                    f"Path contains non-existent edge: {u!r} -> {v!r}"
                )

        path_nodes = set(highlight_path)

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    colorbar_values = None

    if node_colorbar:
        if isinstance(node_color, str):
            raise ValueError(
                "node_colorbar requires numeric node colors"
            )

        try:
            colorbar_values = list(node_color)
        except TypeError:
            raise ValueError(
                "node_colorbar requires numeric node colors"
            )

        if len(colorbar_values) != len(nx_graph):
            raise ValueError(
                "Number of node colors must match number of nodes"
            )

        for value in colorbar_values:
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError(
                    "node_colorbar requires numeric node colors"
                )

            if not math.isfinite(value):
                raise ValueError(
                    "Node color values must be finite"
                )

    nx.draw_networkx(
        nx_graph,
        pos=positions,
        ax=ax,
        with_labels=with_labels,
        labels=labels,
        node_color=node_color,
        node_size=node_size,
        edge_color=edge_color,
        width=edge_width,
        font_size=font_size,
        cmap=cmap,
        arrows=graph.is_directed(),
    )

    if highlight_path is not None:
        nx.draw_networkx_nodes(
            nx_graph,
            positions,
            nodelist=list(path_nodes),
            node_color=path_node_color,
            node_size=node_size,
            ax=ax,
        )

        nx.draw_networkx_edges(
            nx_graph,
            positions,
            edgelist=path_edges,
            edge_color=path_edge_color,
            width=path_edge_width,
            arrows=graph.is_directed(),
            ax=ax,
        )

    if weighted_labels:
        edge_labels = nx.get_edge_attributes(
            nx_graph,
            "weight",
        )

        nx.draw_networkx_edge_labels(
            nx_graph,
            positions,
            edge_labels=edge_labels,
            ax=ax,
        )

    if node_colorbar:
        if colorbar_values:
            vmin = min(colorbar_values)
            vmax = max(colorbar_values)

            if vmin == vmax:
                vmax = vmin + 1.0

            norm = Normalize(
                vmin=vmin,
                vmax=vmax,
            )

            mappable = ScalarMappable(
                norm=norm,
                cmap=cmap or "viridis",
            )
            mappable.set_array(colorbar_values)

            fig.colorbar(
                mappable,
                ax=ax,
                label=colorbar_label,
            )

    ax.set_title(title)
    ax.axis("off")
    fig.tight_layout()

    if show:
        plt.show()

    return fig, ax, positions

def draw_centrality_comparison(
    graph,
    layout="spring",
    seed=42,
    figsize=(18, 6),
    show=True,
):
    """
    Compare degree, closeness and betweenness centrality.

    All three plots use the same node positions.
    """
    from graph_analysis.algorithms import (
        degree_centrality,
        closeness_centrality,
        betweenness_centrality,
    )

    metrics = {
        "Degree centrality": degree_centrality(
            graph,
            mode="total",
        ),
        "Closeness centrality": closeness_centrality(
            graph,
            wf_improved=True,
        ),
        "Betweenness centrality": betweenness_centrality(
            graph,
            normalized=True,
        ),
    }

    positions = compute_layout(
        graph,
        layout=layout,
        seed=seed,
    )

    fig, axes = plt.subplots(
        1,
        3,
        figsize=figsize,
    )

    for ax, (name, values) in zip(axes, metrics.items()):
        node_values = node_metric_values(graph, values)

        nx.draw_networkx(
            graph.graph,
            pos=positions,
            ax=ax,
            node_color=node_values,
            cmap="viridis",
            node_size=800,
            edge_color="grey",
            with_labels=True,
            arrows=graph.is_directed(),
        )

        if node_values:
            vmin = min(node_values)
            vmax = max(node_values)

            if vmin == vmax:
                vmax = vmin + 1.0

            norm = Normalize(
                vmin=vmin,
                vmax=vmax,
            )

            mappable = ScalarMappable(
                norm=norm,
                cmap="viridis",
            )
            mappable.set_array(node_values)

            fig.colorbar(
                mappable,
                ax=ax,
                label=name,
            )

        ax.set_title(name)
        ax.axis("off")

    fig.tight_layout()

    if show:
        plt.show()

    return fig, axes, positions


def draw_community_centrality(
    graph,
    communities,
    centrality_values,
    layout="spring",
    seed=42,
    min_node_size=300,
    max_node_size=1800,
    figsize=(10, 8),
    show=True,
):
    """
    Visualise community membership and node centrality.

    Node colours represent communities.
    Node sizes represent centrality values.

    Returns:
        fig, ax, positions
    """
    communities = list(communities)

    community_ids = community_node_colors(
        graph,
        communities,
    )

    node_sizes = node_metric_sizes(
        graph,
        centrality_values,
        min_size=min_node_size,
        max_size=max_node_size,
    )

    positions = compute_layout(
        graph,
        layout=layout,
        seed=seed,
    )

    fig, ax = plt.subplots(figsize=figsize)

    nx.draw_networkx(
        graph.graph,
        pos=positions,
        ax=ax,
        node_color=community_ids,
        node_size=node_sizes,
        cmap="tab20",
        vmin=0,
        vmax=max(len(communities) - 1, 1),
        edge_color="grey",
        with_labels=True,
        arrows=graph.is_directed(),
    )

    legend_handles = [
        Patch(
            facecolor=plt.get_cmap("tab20")(
                index / max(len(communities) - 1, 1)
            ),
            label=f"Community {index}",
        )
        for index in range(len(communities))
    ]

    if legend_handles:
        ax.legend(handles=legend_handles)

    ax.set_title("Community structure and centrality")
    ax.axis("off")

    fig.tight_layout()

    if show:
        plt.show()

    return fig, ax, positions
