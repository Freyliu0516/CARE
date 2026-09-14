import numpy as np
import pytest
import torch
from cross import expmap_origin, hyperbolic_topk, volume_select, relevance_kernel


def test_volume_selection_matches_direct_greedy_determinants():
    rng = np.random.default_rng(7)
    pool, query = rng.normal(size=(12, 7)), rng.normal(size=7)
    pool /= np.linalg.norm(pool, axis=1, keepdims=True)
    query /= np.linalg.norm(query)
    relevance = pool @ query
    near = np.argsort(-relevance)[:10]
    quality = np.exp((relevance[near] - relevance[near].max()) / 0.2)
    kernel = quality[:, None] * ((pool[near] @ pool[near].T + 1) / 2) * quality[None, :]
    chosen = []
    for _ in range(4):
        def determinant(index):
            subset = chosen + [index]
            return np.linalg.det(kernel[np.ix_(subset, subset)])
        chosen.append(max((i for i in range(10) if i not in chosen), key=determinant))
    expected = near[chosen]
    expected = expected[np.argsort(-relevance[expected])]
    np.testing.assert_array_equal(volume_select(query, pool, 4, 10), expected)


def test_rank_deficient_candidates_remain_unique():
    ids = volume_select(np.ones(3), np.ones((8, 3)), 5, 8)
    assert len(ids) == len(set(ids)) == 5


def test_equation_13_and_archived_temperature_conversion():
    pool = np.array([[1., 0.], [0., 1.], [-1., 0.]])
    kernel = relevance_kernel([1., 0.], pool, scale=0.1)
    np.testing.assert_allclose(np.diag(kernel), np.exp(np.array([0., -1., -2.]) / 0.1))
    np.testing.assert_allclose(
        relevance_kernel([1., 0.], pool, scale=0.2),
        relevance_kernel([1., 0.], pool, scale=0.1, quality_transform="shifted_cosine"),
    )


def test_inner_product_shortlisting_preserves_raw_norms():
    pool = np.array([[1., 0.], [2., 10.]])
    assert volume_select([1., 0.], pool, 1, 1).tolist() == [0]
    assert volume_select([1., 0.], pool, 1, 1, shortlist_metric="inner_product").tolist() == [1]


def test_hyperbolic_candidate_restriction():
    pool = expmap_origin(torch.tensor([[0., 0.], [0.1, 0.], [0.2, 0.]]))
    assert hyperbolic_topk(pool[0], pool, 2, candidate_indices=[2, 1]).tolist() == [1, 2]
    assert hyperbolic_topk(pool[0], pool, 0).numel() == 0
    with pytest.raises(ValueError):
        hyperbolic_topk(pool[0], pool, 2, candidate_indices=[1, 1])
