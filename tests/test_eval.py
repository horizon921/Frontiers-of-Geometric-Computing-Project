"""Sanity checks for the metrics: identical sets, same-distribution sets."""
import numpy as np

from foar import eval_metrics as em


def _sphere(K, N, seed):
    rng = np.random.default_rng(seed)
    p = rng.normal(size=(K, N, 3)).astype(np.float32)
    p /= np.linalg.norm(p, axis=2, keepdims=True)  # unit sphere shells
    return p * 0.8


def test_identical_sets():
    R = _sphere(20, 256, 0)
    m = em.compute_all_metrics(R.copy(), R.copy(), device="cpu")
    assert m["MMD-CD"] < 1e-5         # identical -> zero matching distance
    assert m["COV-CD"] > 0.99          # every ref covered
    assert m["JSD"] < 1e-6
    assert m["1-NNA-CD"] < 0.05        # identical sets -> NN is the twin -> ~0


def test_same_distribution_near_half():
    # two independent samples from the same distribution -> 1-NNA near 0.5
    A = _sphere(60, 256, 1)
    B = _sphere(60, 256, 2)
    m = em.compute_all_metrics(A, B, device="cpu")
    assert 0.30 <= m["1-NNA-CD"] <= 0.70
    assert m["COV-CD"] > 0.4
