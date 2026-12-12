
import pytest

from graph_analysis.data_structures import UnionFind


def test_initial_state():
    uf = UnionFind(["A", "B", "C"])

    assert len(uf) == 3
    assert uf.component_count == 3

    assert not uf.connected("A", "B")


def test_union_two_elements():
    uf = UnionFind(["A", "B", "C"])

    assert uf.union("A", "B") is True

    assert uf.connected("A", "B")
    assert not uf.connected("A", "C")
    assert uf.component_count == 2


def test_union_already_connected():
    uf = UnionFind(["A", "B"])

    assert uf.union("A", "B") is True
    assert uf.union("A", "B") is False

    assert uf.component_count == 1


def test_transitive_connectivity():
    uf = UnionFind(["A", "B", "C", "D"])

    uf.union("A", "B")
    uf.union("B", "C")

    assert uf.connected("A", "C")
    assert not uf.connected("A", "D")


def test_add_element():
    uf = UnionFind(["A", "B"])

    uf.add("C")

    assert len(uf) == 3
    assert uf.component_count == 3

    uf.add("C")

    assert len(uf) == 3
    assert uf.component_count == 3


def test_unknown_element():
    uf = UnionFind(["A", "B"])

    with pytest.raises(KeyError):
        uf.find("C")


def test_mixed_element_types():
    uf = UnionFind(["A", 42, ("node", 1)])

    uf.union("A", 42)

    assert uf.connected("A", 42)
    assert not uf.connected("A", ("node", 1))


def test_component_count():
    uf = UnionFind(range(6))

    uf.union(0, 1)
    uf.union(2, 3)
    uf.union(4, 5)

    assert uf.component_count == 3

    uf.union(0, 2)

    assert uf.component_count == 2

    uf.union(1, 3)

    assert uf.component_count == 2
