"""Regression tests for input validation before bounds-checked-off Cython kernels."""

from __future__ import annotations

import numpy as np
import pytest

from bmel import Tree, bme, nni, spr
from bmel._bme_bnni import _bnni_dfree
from bmel._bme_bspr import _bspr_dfree


def _random_dm(m: int, seed: int) -> tuple[np.ndarray, tuple[str, ...]]:
    rng = np.random.default_rng(seed)
    a = rng.uniform(0.05, 1.5, size=(m, m))
    dm = 0.5 * (a + a.T)
    np.fill_diagonal(dm, 0.0)
    return np.ascontiguousarray(dm), tuple(f"t{i}" for i in range(m))


def test_tree_topology_validation_rejects_malformed_arrays():
    dm, ids = _random_dm(6, 7)
    tr = bme((dm, ids))
    topo = tr.topology
    leaf_rows = [u for u in range(1, len(topo)) if topo[u, 0] == 0]

    bad = topo.copy()
    bad[leaf_rows[0], 1] = 10**6
    with pytest.raises(ValueError, match="outside"):
        Tree(bad, ids)

    bad = topo.copy()
    bad[leaf_rows[0], 1] = bad[leaf_rows[1], 1]
    with pytest.raises(ValueError, match="each taxon"):
        Tree(bad, ids)

    bad = topo.copy()
    bad[leaf_rows[0], 2] = 0 if topo[leaf_rows[0], 2] != 0 else 1
    with pytest.raises(ValueError, match="parent/sibling"):
        Tree(bad, ids)

    bad = topo.copy()
    bad[0, 0] = 0
    with pytest.raises(ValueError, match="row 0"):
        Tree(bad, ids)

    # A valid tree built through the public API passes validation.
    assert Tree(topo, ids).n_taxa == 6


def test_low_level_kernel_buffer_and_argument_guards():
    dm, ids = _random_dm(6, 11)
    tr = bme((dm, ids))
    n = tr.topology.shape[0]

    for fn in (_bnni_dfree, _bspr_dfree):
        # Too-short `lens` output buffer must raise instead of writing past its end
        backing = np.full(n + 8, -7.0)
        lens = backing[:2]
        with pytest.raises(ValueError, match="lens"):
            fn(dm, tr.topology.copy(), lens=lens)
        assert np.all(backing[2:] == -7.0)

        # Non-preorder `order` must be rejected
        with pytest.raises(ValueError, match="preorder"):
            fn(dm, tr.topology.copy(), order=np.arange(n)[::-1].copy())

        # Malformed topology passed directly to the low-level kernel is rejected
        bad = tr.topology.copy()
        bad[1, 1] = 999
        with pytest.raises(ValueError):
            fn(dm, bad)

    with pytest.raises(ValueError, match="finite"):
        nni(tr, (dm, ids), tol=float("inf"))
    with pytest.raises(ValueError, match="finite"):
        spr(tr, (dm, ids), tol=float("inf"))

    # Complex distance matrices are rejected instead of silently dropping imaginary parts
    dm_c = dm.astype(np.complex128)
    with pytest.raises(TypeError, match="Complex"):
        bme((dm_c, ids))

    # Duplicate taxon IDs are rejected
    with pytest.raises(ValueError, match="duplicate"):
        bme((dm, ("a", "a", *ids[2:])))
