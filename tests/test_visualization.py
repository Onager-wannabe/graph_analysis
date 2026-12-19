
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest

from graph_analysis import GraphToolkit
from graph_analysis.visualization import (
    compute_layout,
    draw_graph,
    community_node_colors,
    node_metric_values,
)

import pytest

@pytest.fixture
def graph():
    g = GraphToolkit()

    g.add_edge("A", "B", weight=2)
    g.add_edge("B", "C", weight=3)
    g.add_edge("C", "A", weight=4)

    return g


def test_spring_layout(graph):
    pos = compute_layout(graph, seed=42)

    assert set(pos) == {"A", "B", "C"}


def test_circular_layout(graph):
    pos = compute_layout(graph, layout="circular")

    assert set(pos) == {"A", "B", "C"}


def test_shell_layout(graph):
    pos = compute_layout(graph, layout="shell")

    assert set(pos) == {"A", "B", "C"}


def test_kamada_kawai_layout(graph):
    pos = compute_layout(graph, layout="kamada_kawai")

    assert set(pos) == {"A", "B", "C"}


def test_unknown_layout(graph):
    with pytest.raises(ValueError):
        compute_layout(graph, layout="unknown")


def test_reuse_positions(graph):
    original = compute_layout(graph, seed=42)

    result = compute_layout(
        graph,
        layout="circular",
        pos=original,
    )

    assert result is original


def test_draw_graph(graph):
    fig, ax, pos = draw_graph(
        graph,
        show=False,
    )

    assert fig is not None
    assert ax is not None
    assert set(pos) == {"A", "B", "C"}

    plt.close(fig)


def test_weighted_labels(graph):
    fig, ax, pos = draw_graph(
        graph,
        weighted_labels=True,
        show=False,
    )

    assert fig is not None

    plt.close(fig)


def test_custom_node_colours(graph):
    fig, ax, pos = draw_graph(
        graph,
        node_color=["red", "green", "blue"],
        show=False,
    )

    assert fig is not None

    plt.close(fig)


def test_custom_edge_colours_and_widths(graph):
    fig, ax, pos = draw_graph(
        graph,
        edge_color=["red", "grey", "blue"],
        edge_width=[3.0, 1.0, 2.0],
        show=False,
    )

    assert fig is not None

    plt.close(fig)


def test_empty_graph():
    graph = GraphToolkit()

    fig, ax, pos = draw_graph(
        graph,
        show=False,
    )

    assert fig is not None
    assert ax is not None
    assert pos == {}

    plt.close(fig)


def test_graph_with_isolated_nodes():
    graph = GraphToolkit()
    graph.add_node("A")
    graph.add_node("B")
    graph.add_node("C")

    fig, ax, pos = draw_graph(
        graph,
        show=False,
    )

    assert set(pos) == {"A", "B", "C"}

    plt.close(fig)


def test_directed_graph():
    graph = GraphToolkit(directed=True)

    graph.add_edge("A", "B")
    graph.add_edge("B", "C")

    fig, ax, pos = draw_graph(
        graph,
        show=False,
    )

    assert set(pos) == {"A", "B", "C"}

    plt.close(fig)


def test_existing_matplotlib_axes(graph):
    fig, ax = plt.subplots(figsize=(8, 6))

    returned_fig, returned_ax, pos = draw_graph(
        graph,
        ax=ax,
        show=False,
    )

    assert returned_fig is fig
    assert returned_ax is ax
    assert set(pos) == {"A", "B", "C"}

    plt.close(fig)


def test_graph_toolkit_draw_method(graph):
    fig, ax, pos = graph.draw(
        weighted_labels=True,
        show=False,
    )

    assert fig is not None
    assert ax is not None
    assert set(pos) == {"A", "B", "C"}

    plt.close(fig)

def test_highlight_path(graph):
    fig, ax, pos = draw_graph(
        graph,
        highlight_path=["A", "B", "C"],
        show=False,
    )

    assert fig is not None
    assert set(pos) == {"A", "B", "C"}

    plt.close(fig)


def test_highlight_path_invalid_node(graph):
    with pytest.raises(ValueError):
        draw_graph(
            graph,
            highlight_path=["A", "B", "X"],
            show=False,
        )


def test_highlight_path_missing_edge(graph):
    with pytest.raises(ValueError):
        draw_graph(
            graph,
            highlight_path=["A", "B", "X", "C"],
            show=False,
        )

def test_highlight_path_too_short(graph):
    with pytest.raises(ValueError):
        draw_graph(
            graph,
            highlight_path=["A"],
            show=False,
        )


def test_highlight_path_directed_graph():
    graph = GraphToolkit(directed=True)

    graph.add_edge("A", "B")
    graph.add_edge("B", "C")

    fig, ax, pos = draw_graph(
        graph,
        highlight_path=["A", "B", "C"],
        show=False,
    )

    assert fig is not None

    plt.close(fig)


def test_community_node_colors(graph):
    communities = [
        {"A", "B"},
        {"C"},
    ]

    colors = community_node_colors(graph, communities)

    assert colors == [0, 0, 1]


def test_community_node_colors_preserves_graph_order():
    graph = GraphToolkit()

    graph.add_node("C")
    graph.add_node("A")
    graph.add_node("B")

    communities = [
        {"A", "B"},
        {"C"},
    ]

    colors = community_node_colors(graph, communities)

    assert colors == [1, 0, 0]


def test_community_node_colors_with_isolated_nodes():
    graph = GraphToolkit()
    graph.add_edge("A", "B")
    graph.add_node("C")

    communities = [
        {"A", "B"},
        {"C"},
    ]

    assert community_node_colors(graph, communities) == [0, 0, 1]


def test_community_node_colors_empty_graph():
    graph = GraphToolkit()

    assert community_node_colors(graph, []) == []


def test_community_node_colors_rejects_unknown_nodes(graph):
    with pytest.raises(ValueError, match="Unknown node"):
        community_node_colors(
            graph,
            [{"A", "B"}, {"C", "X"}],
        )


def test_community_node_colors_rejects_duplicate_nodes(graph):
    with pytest.raises(ValueError, match="multiple communities"):
        community_node_colors(
            graph,
            [{"A", "B"}, {"B", "C"}],
        )


def test_community_node_colors_rejects_missing_nodes(graph):
    with pytest.raises(ValueError, match="missing"):
        community_node_colors(
            graph,
            [{"A", "B"}],
        )


def test_community_node_colors_rejects_empty_community(graph):
    with pytest.raises(ValueError, match="must not be empty"):
        community_node_colors(
            graph,
            [{"A", "B"}, set(), {"C"}],
        )

def test_node_metric_values_preserves_graph_order():
    graph = GraphToolkit()
    graph.add_edge("A", "B")
    graph.add_edge("B", "C")

    values = {
        "C": 0.9,
        "A": 0.1,
        "B": 0.5,
    }

    result = node_metric_values(graph, values)

    assert result == [0.1, 0.5, 0.9]


def test_node_metric_values_missing_node():
    graph = GraphToolkit()
    graph.add_edge("A", "B")

    with pytest.raises(ValueError, match="Missing"):
        node_metric_values(graph, {"A": 0.5})


def test_node_metric_values_unknown_node():
    graph = GraphToolkit()
    graph.add_edge("A", "B")

    with pytest.raises(ValueError, match="Unknown"):
        node_metric_values(
            graph,
            {"A": 0.5, "B": 0.5, "C": 0.2},
        )


def test_node_metric_values_non_numeric():
    graph = GraphToolkit()
    graph.add_edge("A", "B")

    with pytest.raises(TypeError, match="numeric"):
        node_metric_values(graph, {"A": 0.5, "B": "high"})


def test_node_metric_values_non_finite():
    graph = GraphToolkit()
    graph.add_edge("A", "B")

    with pytest.raises(ValueError, match="finite"):
        node_metric_values(graph, {"A": 0.5, "B": float("nan")})

def test_draw_graph_with_node_colorbar():
    graph = GraphToolkit()
    graph.add_edge("A", "B")
    graph.add_edge("B", "C")

    fig, ax, positions = draw_graph(
        graph,
        node_color=[0.1, 0.5, 0.9],
        node_colorbar=True,
        colorbar_label="Centrality",
        show=False,
    )

    assert len(fig.axes) == 2
    assert ax.get_title() == "Graph"

    import matplotlib.pyplot as plt
    plt.close(fig)

def test_draw_centrality_comparison():
    from graph_analysis.visualization import (
        draw_centrality_comparison,
    )
    import matplotlib.pyplot as plt

    graph = GraphToolkit()
    graph.add_edge("A", "B")
    graph.add_edge("B", "C")
    graph.add_edge("C", "D")

    fig, axes, positions = draw_centrality_comparison(
        graph,
        show=False,
    )

    assert len(axes) == 3
    assert len(fig.axes) == 6
    assert set(positions) == set(graph.nodes())

    assert axes[0].get_title() == "Degree centrality"
    assert axes[1].get_title() == "Closeness centrality"
    assert axes[2].get_title() == "Betweenness centrality"

    plt.close(fig)


def test_draw_centrality_comparison_with_isolated_node():
    from graph_analysis.visualization import (
        draw_centrality_comparison,
    )
    import matplotlib.pyplot as plt

    graph = GraphToolkit()
    graph.add_edge("A", "B")
    graph.add_node("C")

    fig, axes, positions = draw_centrality_comparison(
        graph,
        show=False,
    )

    assert len(axes) == 3
    assert "C" in positions

    plt.close(fig)


def test_draw_centrality_comparison_empty_graph():
    from graph_analysis.visualization import (
        draw_centrality_comparison,
    )
    import matplotlib.pyplot as plt

    graph = GraphToolkit()

    fig, axes, positions = draw_centrality_comparison(
        graph,
        show=False,
    )

    assert len(axes) == 3
    assert positions == {}

    plt.close(fig)


def test_node_metric_sizes():
    from graph_analysis.visualization import node_metric_sizes

    graph = GraphToolkit()
    graph.add_node("A")
    graph.add_node("B")
    graph.add_node("C")

    values = {
        "A": 0.0,
        "B": 0.5,
        "C": 1.0,
    }

    sizes = node_metric_sizes(graph, values)

    assert sizes == [300, 1050, 1800]


def test_node_metric_sizes_preserves_graph_order():
    from graph_analysis.visualization import node_metric_sizes

    graph = GraphToolkit()
    graph.add_node("C")
    graph.add_node("A")
    graph.add_node("B")

    values = {
        "A": 0.0,
        "B": 1.0,
        "C": 0.5,
    }

    sizes = node_metric_sizes(graph, values)

    assert sizes == [1050, 300, 1800]


def test_node_metric_sizes_equal_values():
    from graph_analysis.visualization import node_metric_sizes

    graph = GraphToolkit()
    graph.add_node("A")
    graph.add_node("B")

    values = {"A": 0.5, "B": 0.5}

    sizes = node_metric_sizes(graph, values)

    assert sizes == [1050, 1050]


def test_node_metric_sizes_empty_graph():
    from graph_analysis.visualization import node_metric_sizes

    graph = GraphToolkit()

    assert node_metric_sizes(graph, {}) == []


def test_node_metric_sizes_invalid_range():
    from graph_analysis.visualization import node_metric_sizes

    graph = GraphToolkit()
    graph.add_node("A")

    values = {"A": 0.5}

    with pytest.raises(ValueError):
        node_metric_sizes(graph, values, min_size=0)

    with pytest.raises(ValueError):
        node_metric_sizes(graph, values, min_size=1000, max_size=500)


def test_draw_community_centrality():
    from graph_analysis.visualization import (
        draw_community_centrality,
    )

    graph = GraphToolkit()

    graph.add_edge("A", "B")
    graph.add_edge("B", "C")
    graph.add_edge("D", "E")
    graph.add_edge("E", "F")

    communities = [
        {"A", "B", "C"},
        {"D", "E", "F"},
    ]

    centrality = {
        "A": 0.8,
        "B": 0.6,
        "C": 0.4,
        "D": 0.2,
        "E": 0.6,
        "F": 0.9,
    }

    fig, ax, positions = draw_community_centrality(
        graph,
        communities,
        centrality,
        show=False,
    )

    assert len(positions) == 6
    assert len(ax.collections) >= 2
    assert ax.get_title() == (
        "Community structure and centrality"
    )
    assert len(ax.get_legend().get_texts()) == 2

    plt.close(fig)


def test_draw_community_centrality_empty_graph():
    from graph_analysis.visualization import (
        draw_community_centrality,
    )

    graph = GraphToolkit()

    fig, ax, positions = draw_community_centrality(
        graph,
        [],
        {},
        show=False,
    )

    assert positions == {}
    assert ax.get_title() == (
        "Community structure and centrality"
    )
    assert ax.get_legend() is None

    plt.close(fig)


def test_draw_community_centrality_invalid_partition():
    from graph_analysis.visualization import (
        draw_community_centrality,
    )

    graph = GraphToolkit()
    graph.add_edge("A", "B")

    centrality = {"A": 0.5, "B": 0.5}

    with pytest.raises(ValueError):
        draw_community_centrality(
            graph,
            [{"A"}],
            centrality,
            show=False,
        )


def test_draw_community_centrality_accepts_generator():
    from graph_analysis.visualization import (
        draw_community_centrality,
    )

    graph = GraphToolkit()
    graph.add_edge("A", "B")
    graph.add_edge("C", "D")

    communities = (
        community
        for community in [
            {"A", "B"},
            {"C", "D"},
        ]
    )

    centrality = {
        "A": 0.8,
        "B": 0.6,
        "C": 0.4,
        "D": 0.2,
    }

    fig, ax, positions = draw_community_centrality(
        graph,
        communities,
        centrality,
        show=False,
    )

    assert set(positions) == {"A", "B", "C", "D"}
    assert len(ax.get_legend().get_texts()) == 2

    plt.close(fig)


def test_unknown_layout_rejected_when_positions_are_provided(graph):
    positions = compute_layout(graph)

    with pytest.raises(ValueError, match="Unknown layout"):
        compute_layout(
            graph,
            layout="unknown",
            pos=positions,
        )


def test_compute_layout_rejects_missing_node_position(graph):
    positions = {
        "A": (0.0, 0.0),
        "B": (1.0, 1.0),
    }

    with pytest.raises(ValueError, match="missing"):
        compute_layout(
            graph,
            pos=positions,
        )


def test_compute_layout_rejects_non_finite_coordinates(graph):
    positions = {
        "A": (0.0, 0.0),
        "B": (1.0, float("nan")),
        "C": (2.0, 2.0),
    }

    with pytest.raises(ValueError, match="finite"):
        compute_layout(
            graph,
            pos=positions,
        )


def test_compute_layout_rejects_invalid_coordinate_dimension(graph):
    positions = {
        "A": (0.0, 0.0),
        "B": (1.0,),
        "C": (2.0, 2.0),
    }

    with pytest.raises(ValueError, match="exactly two"):
        compute_layout(graph, pos=positions)


def test_compute_layout_rejects_non_numeric_coordinates(graph):
    positions = {
        "A": (0.0, 0.0),
        "B": (1.0, "invalid"),
        "C": (2.0, 2.0),
    }

    with pytest.raises(TypeError, match="numeric"):
        compute_layout(graph, pos=positions)


def test_compute_layout_rejects_boolean_coordinates(graph):
    positions = {
        "A": (0.0, 0.0),
        "B": (True, 1.0),
        "C": (2.0, 2.0),
    }

    with pytest.raises(TypeError, match="numeric"):
        compute_layout(graph, pos=positions)


def test_highlight_path_with_cycle(graph):
    fig, ax, pos = draw_graph(
        graph,
        highlight_path=["A", "B", "A"],
        show=False,
    )

    assert fig is not None
    assert set(pos) == {"A", "B", "C"}

    plt.close(fig)


def test_highlight_path_accepts_generator(graph):
    path = (node for node in ["A", "B", "C"])

    fig, ax, pos = draw_graph(
        graph,
        highlight_path=path,
        show=False,
    )

    assert fig is not None
    assert set(pos) == {"A", "B", "C"}

    plt.close(fig)


@pytest.mark.parametrize(
    "node_color",
    [
        [0.1, "invalid", 0.9],
        [0.1, True, 0.9],
    ],
)
def test_draw_graph_node_colorbar_rejects_non_numeric_values(
    node_color,
):
    graph = GraphToolkit()
    graph.add_edge("A", "B")
    graph.add_edge("B", "C")

    with pytest.raises(ValueError, match="numeric"):
        draw_graph(
            graph,
            node_color=node_color,
            node_colorbar=True,
            show=False,
        )


def test_draw_graph_node_colorbar_rejects_non_finite_values():
    graph = GraphToolkit()
    graph.add_edge("A", "B")
    graph.add_edge("B", "C")

    with pytest.raises(ValueError, match="finite"):
        draw_graph(
            graph,
            node_color=[0.1, float("nan"), 0.9],
            node_colorbar=True,
            show=False,
        )


def test_draw_graph_node_colorbar_rejects_wrong_number_of_values():
    graph = GraphToolkit()
    graph.add_edge("A", "B")
    graph.add_edge("B", "C")

    with pytest.raises(ValueError, match="match"):
        draw_graph(
            graph,
            node_color=[0.1, 0.5],
            node_colorbar=True,
            show=False,
        )


def test_draw_graph_node_colorbar_with_constant_values():
    graph = GraphToolkit()
    graph.add_edge("A", "B")
    graph.add_edge("B", "C")

    fig, ax, positions = draw_graph(
        graph,
        node_color=[0.5, 0.5, 0.5],
        node_colorbar=True,
        show=False,
    )

    assert len(fig.axes) == 2
    assert set(positions) == {"A", "B", "C"}

    plt.close(fig)


def test_draw_graph_node_colorbar_uses_consistent_normalization():
    graph = GraphToolkit()
    graph.add_edge("A", "B")
    graph.add_edge("B", "C")

    fig, ax, positions = draw_graph(
        graph,
        node_color=[0.0, 0.5, 1.0],
        node_colorbar=True,
        show=False,
    )
    fig.canvas.draw()

    node_collection = ax.collections[0]
    actual_colours = node_collection.get_facecolors()

    expected_cmap = plt.get_cmap("viridis")
    expected_colours = expected_cmap(
        [0.0, 0.5, 1.0],
        bytes=False,
    )

    assert actual_colours.shape == (3, 4)
    assert expected_colours.shape == (3, 4)
    assert actual_colours == pytest.approx(expected_colours)

    plt.close(fig)


def test_draw_graph_empty_graph_with_node_colorbar():
    graph = GraphToolkit()

    fig, ax, positions = draw_graph(
        graph,
        node_color=[],
        node_colorbar=True,
        show=False,
    )

    assert positions == {}
    assert len(fig.axes) == 1
    assert ax.get_title() == "Graph"

    plt.close(fig)


def test_draw_centrality_comparison_with_constant_values():
    from graph_analysis.visualization import (
        draw_centrality_comparison,
    )

    graph = GraphToolkit()
    graph.add_node("A")
    graph.add_node("B")

    fig, axes, positions = draw_centrality_comparison(
        graph,
        show=False,
    )

    assert len(axes) == 3
    assert len(fig.axes) == 6
    assert set(positions) == {"A", "B"}

    for ax in axes:
        ax.figure.canvas.draw()
        node_collection = ax.collections[0]
        colours = node_collection.get_facecolors()

        assert colours.shape == (2, 4)
        assert colours[0] == pytest.approx(colours[1])

    plt.close(fig)


def test_draw_community_centrality_legend_matches_node_colours():
    from graph_analysis.visualization import draw_community_centrality

    graph = GraphToolkit()
    graph.add_edge("A", "B")
    graph.add_edge("C", "D")

    communities = [
        {"A", "B"},
        {"C", "D"},
    ]

    centrality_values = {
        "A": 0.1,
        "B": 0.2,
        "C": 0.8,
        "D": 1.0,
    }

    fig, ax, positions = draw_community_centrality(
        graph,
        communities,
        centrality_values,
        show=False,
    )

    fig.canvas.draw()

    node_colours = ax.collections[0].get_facecolors()
    legend_colours = [
        handle.get_facecolor()
        for handle in ax.get_legend().legend_handles
    ]

    assert len(legend_colours) == 2
    assert node_colours.shape == (4, 4)

    assert node_colours[0] == pytest.approx(legend_colours[0])
    assert node_colours[2] == pytest.approx(legend_colours[1])

    assert set(positions) == {"A", "B", "C", "D"}

    plt.close(fig)
