import math
from numbers import Rational, Real


def _validate_edge_weights(graph, allow_negative=True):
    """
    Validate all edge weights in a GraphToolkit graph.

    Missing weight attributes use the default weight 1.0.

    Parameters
    ----------
    graph : GraphToolkit
        Graph whose edge weights should be validated.
    allow_negative : bool
        Whether negative edge weights are permitted.

    Raises
    ------
    TypeError
        If allow_negative is not a bool, or an edge weight is
        boolean or not a real number.
    ValueError
        If an edge weight is non-finite, or negative when
        negative weights are not permitted.
    """

    if not isinstance(allow_negative, bool):
        raise TypeError("allow_negative must be a bool")

    for source, target, attributes in graph.edges():
        weight = attributes.get("weight", 1.0)

        if isinstance(weight, bool) or not isinstance(weight, Real):
            raise TypeError(
                f"Invalid edge weight on edge ({source!r}, {target!r}): "
                "weight must be a real number"
            )

        # Rational numbers, including arbitrarily large integers,
        # are always finite. Avoid converting them to float.
        if not isinstance(weight, Rational) and not math.isfinite(weight):
            raise ValueError(
                f"Invalid edge weight on edge ({source!r}, {target!r}): "
                "weight must be finite"
            )

        if not allow_negative and weight < 0:
            raise ValueError(
                "Negative edge weights are not allowed"
            )


def _validate_pagerank_parameters(
    alpha,
    max_iter,
    tol,
    return_info,
):
    """Validate parameters shared by PageRank implementations."""

    if isinstance(alpha, bool) or not isinstance(alpha, Real):
        raise TypeError("alpha must be a real number")

    if not math.isfinite(alpha):
        raise ValueError("alpha must be finite")

    if not 0.0 <= alpha < 1.0:
        raise ValueError("alpha must be in [0, 1)")

    if isinstance(max_iter, bool) or not isinstance(max_iter, int):
        raise TypeError("max_iter must be an integer")

    if max_iter <= 0:
        raise ValueError("max_iter must be positive")

    if isinstance(tol, bool) or not isinstance(tol, Real):
        raise TypeError("tol must be a real number")

    if not math.isfinite(tol):
        raise ValueError("tol must be finite")

    if tol <= 0:
        raise ValueError("tol must be positive")

    if not isinstance(return_info, bool):
        raise TypeError("return_info must be a bool")


def _validate_eigenvector_parameters(
    max_iter,
    tol,
    return_info,
):
    """Validate parameters shared by eigenvector centrality implementations."""

    if (
        isinstance(max_iter, bool)
        or not isinstance(max_iter, int)
        or max_iter <= 0
    ):
        raise ValueError("max_iter must be a positive integer")

    if isinstance(tol, bool) or not isinstance(tol, Real):
        raise ValueError("tol must be a positive finite number")

    try:
        tol = float(tol)
    except (OverflowError, TypeError, ValueError):
        raise ValueError(
            "tol must be a positive finite number"
        ) from None

    if not math.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be a positive finite number")

    if not isinstance(return_info, bool):
        raise ValueError("return_info must be a bool")

    return tol


def _validate_eigenvector_weights(graph, weight="weight"):
    """
    Validate and convert edge weights for eigenvector centrality.

    Missing weight attributes default to 1.0.
    If weight is None, all edges receive weight 1.0.

    Returns
    -------
    list
        Tuples of (source, target, weight), with weights as floats.
    """

    if weight is not None and not isinstance(weight, str):
        raise ValueError("weight must be a string or None")

    validated = []

    for source, target, attributes in graph.edges():
        edge_weight = (
            1.0
            if weight is None
            else attributes.get(weight, 1.0)
        )

        if isinstance(edge_weight, bool) or not isinstance(
            edge_weight, Real
        ):
            raise ValueError(
                f"Invalid edge weight on ({source!r}, {target!r}): "
                f"{edge_weight!r}"
            )

        try:
            edge_weight = float(edge_weight)
        except (OverflowError, TypeError, ValueError):
            raise ValueError(
                f"Invalid edge weight on ({source!r}, {target!r}): "
                f"{edge_weight!r}"
            ) from None

        if not math.isfinite(edge_weight) or edge_weight < 0:
            raise ValueError(
                f"Invalid edge weight on ({source!r}, {target!r}): "
                f"{edge_weight!r}"
            )

        validated.append((source, target, edge_weight))

    return validated


def _validate_louvain_parameters(
    resolution,
    threshold,
    max_iter,
    max_levels,
):
    """Validate parameters shared by Louvain operations."""

    for name, value in (
        ("resolution", resolution),
        ("threshold", threshold),
    ):
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a real number")

    try:
        resolution = float(resolution)
        threshold = float(threshold)
    except (OverflowError, TypeError, ValueError):
        raise ValueError(
            "resolution and threshold must be finite"
        ) from None

    if not math.isfinite(resolution) or resolution <= 0:
        raise ValueError("resolution must be positive and finite")

    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("threshold must be non-negative and finite")

    for name, value in (
        ("max_iter", max_iter),
        ("max_levels", max_levels),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer")

        if value <= 0:
            raise ValueError(f"{name} must be positive")

    return resolution, threshold


def _validate_nonnegative_edge_weights(edges, weight="weight"):
    """
    Validate and convert non-negative edge weights.

    Missing weight attributes default to 1.0.
    If weight is None, all edges receive weight 1.0.

    Returns
    -------
    list
        Tuples of (source, target, weight), with weights as floats.
    """

    if weight is not None and not isinstance(weight, str):
        raise TypeError("weight must be a string or None")

    validated = []

    for source, target, attributes in edges:
        edge_weight = (
            1.0
            if weight is None
            else attributes.get(weight, 1.0)
        )

        if isinstance(edge_weight, bool) or not isinstance(
            edge_weight, Real
        ):
            raise TypeError(
                f"Invalid edge weight on ({source!r}, {target!r}): "
                "weight must be a real number"
            )

        try:
            edge_weight = float(edge_weight)
        except (OverflowError, TypeError, ValueError):
            raise ValueError(
                f"Invalid edge weight on ({source!r}, {target!r})"
            ) from None

        if not math.isfinite(edge_weight) or edge_weight < 0:
            raise ValueError(
                f"Invalid edge weight on ({source!r}, {target!r}): "
                "weight must be non-negative and finite"
            )

        validated.append((source, target, edge_weight))

    return validated


def _validate_louvain_weights(edges, weight="weight"):
    """Validate edge weights used by Louvain."""

    return _validate_nonnegative_edge_weights(edges, weight)


def _validate_label_propagation_weights(edges, weight="weight"):
    """Validate edge weights used by Label Propagation."""

    return _validate_nonnegative_edge_weights(edges, weight)


def _validate_label_propagation_parameters(
    max_iter,
    seed,
    return_info,
):
    """Validate parameters shared by Label Propagation implementations."""

    if isinstance(max_iter, bool) or not isinstance(max_iter, int):
        raise TypeError("max_iter must be an integer")

    if max_iter <= 0:
        raise ValueError("max_iter must be positive")

    if isinstance(seed, bool) or not isinstance(
        seed,
        (type(None), int, float, str, bytes, bytearray),
    ):
        raise TypeError(
            "seed must be None, int, float, str, bytes or bytearray"
        )

    if not isinstance(return_info, bool):
        raise TypeError("return_info must be a bool")


def _validate_flow_parameters(capacity, return_flows):
    """Validate parameters shared by maximum-flow algorithms."""

    if not isinstance(capacity, str):
        raise TypeError("capacity must be a string")

    if not isinstance(return_flows, bool):
        raise TypeError("return_flows must be a bool")


def _build_residual_network(graph, source, sink, capacity):
    """Validate a maximum-flow problem and build its residual network."""

    nx_graph = graph.graph

    if not nx_graph.is_directed():
        raise ValueError("Maximum flow requires a directed graph.")

    if source not in nx_graph:
        raise ValueError("Source node does not exist.")

    if sink not in nx_graph:
        raise ValueError("Sink node does not exist.")

    if source == sink:
        raise ValueError("Source and sink must be different.")

    residual = {node: [] for node in nx_graph.nodes}
    original_edges = []

    for u, v, data in nx_graph.edges(data=True):
        if capacity not in data:
            raise ValueError(
                f"Edge ({u}, {v}) has no '{capacity}' attribute."
            )

        cap = data[capacity]

        if isinstance(cap, bool) or not isinstance(cap, (int, float)):
            raise ValueError(
                f"Invalid capacity on edge ({u}, {v}): {cap}"
            )

        try:
            cap = float(cap)
        except (OverflowError, TypeError, ValueError):
            raise ValueError(
                f"Invalid capacity on edge ({u}, {v}): {cap}"
            ) from None

        if not math.isfinite(cap) or cap < 0:
            raise ValueError(
                f"Invalid capacity on edge ({u}, {v}): {cap}"
            )

        forward_index = len(residual[u])
        reverse_index = len(residual[v])

        if u == v:
            reverse_index += 1

        residual[u].append([v, reverse_index, cap])
        residual[v].append([u, forward_index, 0.0])

        original_edges.append((u, v, forward_index, cap))

    return residual, original_edges
