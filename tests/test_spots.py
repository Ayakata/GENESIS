import numpy as np

from experiments.m05_replication.spots import Lineage, Split, Spot, components, shape_similarity


def spot(*cells):
    return Spot(frozenset(cells), 0.5, 0.25)


def test_shape_comparison_is_orientation_and_translation_invariant():
    a = spot((0, 0), (1, 0), (1, 1))
    b = spot((2, 1), (2, 2), (3, 1))
    c = spot((0, 0), (0, 1), (0, 2))
    assert shape_similarity(a.cells, b.cells) == 1
    assert shape_similarity(a.cells, c.cells) == 0.5


def test_split_requires_two_separate_components_with_overlap():
    parent = np.array([[True, True, True, True, True]])
    children = np.array([[True, True, False, True, True]])
    lineage = Lineage()
    for tick, mask in enumerate((parent, children, parent)):
        lineage.add(tick, [Spot(cells, 0.5, 0.25) for cells in components(mask, 2)])
    assert lineage.splits == [Split(1, 0, (1, 2))]
    assert tuple(lineage.previous) == (3,)
