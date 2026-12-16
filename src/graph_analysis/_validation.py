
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
