import numpy as np
import pytest

from src.research.dtrm_tree import BooleanCART, UnexpressibleLabels


@pytest.mark.parametrize('criterion', ['gini', 'entropy'])
def test_impurity_precedes_cost_and_duplicate_split_prefers_low_wsc(criterion):
    x = [[0, 0, 0], [0, 0, 1], [1, 1, 0], [1, 1, 1]]
    tree = BooleanCART(criterion=criterion).fit(x, [0, 0, 1, 1],
        feature_names=['expensive', 'relational', 'cheap_noise'], feature_wsc=[9, 2, 1])
    assert tree.nodes[0].feature == 1
    assert tree.predict(x).tolist() == [0, 0, 1, 1]


def test_equal_score_and_wsc_use_canonical_key_independent_of_column_order():
    x = np.array([[0, 1], [0, 1], [1, 0], [1, 0]])
    for order in [[0, 1], [1, 0]]:
        names = np.array(['z', 'a'])[order]
        tree = BooleanCART().fit(x[:, order], [0, 0, 1, 1], feature_names=names, feature_wsc=[2, 2])
        assert tree.feature_names[tree.nodes[0].feature] == 'a'
        assert tree.predict(x[:, order]).tolist() == [0, 0, 1, 1]


def test_xor_zero_gain_split_can_still_recover_full_acl():
    x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = [0, 1, 1, 0]
    tree = BooleanCART().fit(x, y, feature_names=['a', 'b'], feature_wsc=[1, 1])
    assert tree.predict(x).tolist() == y
    reconstructed = [int(any(all(bool(row[f]) == v for f, v in path)
                            for path in tree.permit_paths())) for row in x]
    assert reconstructed == y
    assert '<= 0.50' in tree.export_text() and '>  0.50' in tree.export_text()


def test_conflicting_feature_vectors_are_reported_instead_of_approximate_leaves():
    with pytest.raises(UnexpressibleLabels):
        BooleanCART().fit([[0], [0]], [0, 1], feature_names=['same'], feature_wsc=[1])


def test_constant_class_zero_features_and_explicit_budget():
    tree = BooleanCART().fit(np.zeros((3, 0)), [1, 1, 1], feature_names=[], feature_wsc=[])
    assert tree.permit_paths() == [()]
    assert tree.predict(np.zeros((2, 0))).tolist() == [1, 1]
    with pytest.raises(RuntimeError, match='budget'):
        BooleanCART(max_nodes=1).fit([[0], [1]], [0, 1], feature_names=['f'], feature_wsc=[1])


@pytest.mark.parametrize('features,labels', [([[2], [0]], [1, 0]), ([[0], [1]], [1, -1])])
def test_unknown_or_non_boolean_inputs_are_rejected(features, labels):
    with pytest.raises(ValueError, match='binary'):
        BooleanCART().fit(features, labels, feature_names=['f'], feature_wsc=[1])
