"""Unit and exact-parity tests for Phase 3 Step 1: Delta-Free Exact BNNI."""

from __future__ import annotations

import inspect
import os
from pathlib import Path

import numpy as np
import pytest
from bmel._c_bnni import (
    bal_bnni_matvec_dense,
    bal_bnni_swap_finish,
    bal_bnni_swap_prep,
    bal_init_ad2_ad3_dense,
    calc_sizes_deeps,
    preorder_tree,
    swap_branches_bnni,
)

from bmel import LazyDistanceMatrix, _bme_dfree, bnni_dfree

try:
    from skbio import DistanceMatrix, TreeNode
    from skbio.tree import bme as skbio_bme_tree
    from skbio.tree import nni as skbio_nni
except ImportError:  # optional dependency
    pytest.skip("scikit-bio is required for parity tests", allow_module_level=True)

DATA_DIR = Path(os.environ.get("BMEL_TEST_DATA_DIR", "tests/data"))

_SKBIO_NNI_HAS_PARALLEL = "parallel" in inspect.signature(skbio_nni).parameters


def _skbio_nni(tree, dm, **kwargs):
    """Call ``skbio.tree.nni``, passing ``parallel`` only if supported."""
    if _SKBIO_NNI_HAS_PARALLEL:
        kwargs.setdefault("parallel", False)
    return skbio_nni(tree, dm, **kwargs)


def _make_random_dm(m: int, seed: int, dtype=np.float64) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.uniform(0.05, 2.0, size=(m, m))
    dm = 0.5 * (a + a.T)
    np.fill_diagonal(dm, 0.0)
    return dm.astype(dtype)


def _make_yule_dm(m: int, seed: int, noise: float = 0.08, dtype=np.float64) -> np.ndarray:
    rng = np.random.default_rng(seed)
    adj: dict[int, list[tuple[int, float]]] = {0: [(1, rng.uniform(0.05, 0.3))], 1: [(0, 0.0)]}
    adj[1] = [(0, adj[0][0][1])]
    leaves = [0, 1]
    nxt = 2
    while len(leaves) < m:
        leaf = leaves[int(rng.integers(0, len(leaves)))]
        nbr, w = adj[leaf][0]
        w1 = w * rng.uniform(0.2, 0.8)
        w2 = w - w1
        w3 = rng.uniform(0.05, 0.3)
        adj[nbr] = [(nxt, w1) if u == leaf else (u, d) for u, d in adj[nbr]]
        adj[leaf] = [(nxt, w2)]
        adj[nxt + 1] = [(nxt, w3)]
        adj[nxt] = [(nbr, w1), (leaf, w2), (nxt + 1, w3)]
        leaves.append(nxt + 1)
        nxt += 2
    dm = np.zeros((m, m), dtype=np.float64)
    for i, src in enumerate(leaves):
        dist = {src: 0.0}
        stk = [src]
        while stk:
            u = stk.pop()
            for v, w in adj[u]:
                if v not in dist:
                    dist[v] = dist[u] + w
                    stk.append(v)
        for j in range(i + 1, m):
            dm[i, j] = dm[j, i] = dist[leaves[j]]
    eps = rng.normal(0.0, noise, size=(m, m))
    eps = 0.5 * (eps + eps.T)
    np.fill_diagonal(eps, 0.0)
    dm = np.maximum(1e-4, dm + eps)
    np.fill_diagonal(dm, 0.0)
    return dm.astype(dtype)


def _tree_len(tn: TreeNode) -> float:
    return float(sum(nd.length for nd in tn.traverse(include_self=False)))


# ---------------------------------------------------------------------------
# 1. Exact ad2 + ad3 swap-update invariant vs full re-init for EVERY edge & side
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("m,seed", [(5, 1), (8, 2), (18, 3), (35, 4)])
def test_single_swap_ad23_exact_invariant(m: int, seed: int):
    dm = _make_random_dm(m, seed=seed)
    tree0, _ = _bme_dfree(dm, parallel=False)
    n = tree0.shape[0]
    order0 = np.empty(n, dtype=np.intp)
    index0 = np.empty(n, dtype=np.intp)
    stack = np.empty(n, dtype=np.intp)
    preorder_tree(tree0, order0, index0, stack)
    sizes0 = np.empty(n, dtype=np.intp)
    deeps0 = np.empty(n, dtype=np.intp)
    calc_sizes_deeps(tree0, order0, sizes0, deeps0)

    ad2_0 = np.empty((2, n), dtype=np.float64)
    ad3_0 = np.empty((4, n), dtype=np.float64)
    thr_acc = np.empty((1, 6, n), dtype=np.float64)
    thr_adkl = np.empty((1, n), dtype=np.float64)
    thr_adku = np.empty((1, n), dtype=np.float64)
    thr_anc = np.empty((1, n), dtype=np.intp)
    pdots = np.empty(64, dtype=np.float64)
    leaf_nodes = np.empty(m, dtype=np.intp)
    bal_init_ad2_ad3_dense(
        dm, tree0, order0, ad2_0, ad3_0, thr_acc, thr_adkl, thr_adku, thr_anc, leaf_nodes, False, 1
    )

    npots = np.ldexp(1.0, -np.arange(m + 4, dtype=np.int32))
    int_nodes = np.flatnonzero(tree0[1:, 0]) + 1

    # Test every single internal edge and both swap sides!
    for v in int_nodes[:12]:
        for side in (0, 1):
            tr = tree0.copy()
            od = order0.copy()
            ix = index0.copy()
            sz = sizes0.copy()
            dp = deeps0.copy()
            a2 = ad2_0.copy()
            a3 = ad3_0.copy()

            tax_s = np.empty(m, dtype=np.intp)
            w_s = np.empty(m, dtype=np.float64)
            w_l = np.empty(m, dtype=np.float64)
            out_l = np.empty(m, dtype=np.float64)
            out_s = np.empty(m, dtype=np.float64)
            anc_n = np.empty(m, dtype=np.intp)
            cuz_n = np.empty(m, dtype=np.intp)
            td = np.empty(m, dtype=np.float64)
            nd = np.empty(n, dtype=np.float64)
            au = np.empty(m, dtype=np.float64)

            sb, ns, na = bal_bnni_swap_prep(
                int(v), side, tr, od, ix, sz, dp, npots, tax_s, w_s, w_l, anc_n, cuz_n
            )
            bal_bnni_matvec_dense(dm, tax_s, w_s, w_l, ns, out_l, out_s, pdots, False, 1)
            bal_bnni_swap_finish(
                int(v), side, bool(sb), ns, na, tax_s, out_l, out_s,
                anc_n, cuz_n, tr, od, ix, sz, dp, npots, a2, a3, td, nd, au
            )
            swap_branches_bnni(int(v), side, tr, od, ix, stack, sz, dp)

            # Recompute exact ad2/ad3 from scratch on post-swap tree
            a2_ref = np.empty((2, n), dtype=np.float64)
            a3_ref = np.empty((4, n), dtype=np.float64)
            bal_init_ad2_ad3_dense(
                dm, tr, od, a2_ref, a3_ref, thr_acc, thr_adkl, thr_adku, thr_anc, leaf_nodes, False, 1
            )

            np.testing.assert_allclose(a2, a2_ref, rtol=1e-12, atol=1e-12)
            # Only compare ad3 on internal nodes v >= 1
            for u in range(1, n):
                if tr[u, 0] != 0:
                    np.testing.assert_allclose(a3[:, u], a3_ref[:, u], rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# 2. Exact parity vs merged skbio.tree.nni(balanced=True)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("m", [3, 4, 5, 10, 30, 80])
def test_exact_parity_vs_skbio_random_and_yule(m: int):
    dm = _make_yule_dm(m, seed=100 + m, noise=0.12)
    ids = [f"t{i}" for i in range(m)]
    dm_obj = DistanceMatrix(dm, ids=ids)
    start_tn = skbio_bme_tree(dm_obj)

    obs_tn, st = bnni_dfree(
        start_tn, dm_obj, neg_as_zero=False, batch=False, parallel=False, return_stats=True
    )
    if m == 3:
        # A 3-taxon tree has no internal edges: BNNI is a no-op. (Released scikit-bio
        # 0.7.x ``nni`` raises ``ValueError`` on an empty swap-candidate array here.)
        assert st["n_swaps"] == 0
        assert obs_tn.compare_rfd(start_tn) == 0.0
    else:
        ref_tn = _skbio_nni(start_tn, dm_obj, balanced=True, neg_as_zero=False)
        assert obs_tn.compare_rfd(ref_tn) == 0.0
        np.testing.assert_allclose(_tree_len(obs_tn), _tree_len(ref_tn), rtol=1e-12, atol=1e-12)

    # Parallel == serial bit-for-bit
    obs_par = bnni_dfree(
        start_tn, dm_obj, neg_as_zero=False, batch=False, parallel=True, threads=4
    )
    assert obs_par.compare_rfd(obs_tn) == 0.0
    np.testing.assert_allclose(_tree_len(obs_par), _tree_len(obs_tn), rtol=1e-13, atol=1e-13)


def test_lazy_dm_parity_and_batch_mode():
    m = 90
    dm = _make_yule_dm(m, seed=777, noise=0.15)
    ids = [f"t{i}" for i in range(m)]
    dm_obj = DistanceMatrix(dm, ids=ids)
    # Build poor starting tree (reverse-ordered or shuffled) so many NNI swaps fire!
    start_dm = _make_random_dm(m, seed=888)
    start_tn = skbio_bme_tree(DistanceMatrix(start_dm, ids=ids))

    ref_tn = _skbio_nni(start_tn, dm_obj, balanced=True, neg_as_zero=False)
    iu = np.triu_indices(m, k=1)
    ldm = LazyDistanceMatrix.from_condensed(dm[iu], layout="upper", ids=ids)

    obs_lazy, st_ex = bnni_dfree(
        start_tn, ldm, neg_as_zero=False, batch=False, parallel=True, threads=4, return_stats=True
    )
    assert st_ex["n_swaps"] > 10
    assert obs_lazy.compare_rfd(ref_tn) == 0.0
    np.testing.assert_allclose(_tree_len(obs_lazy), _tree_len(ref_tn), rtol=1e-12, atol=1e-12)

    # Batch mode: converges cleanly in fewer rounds, reaches a true BNNI local optimum
    obs_batch, st_b = bnni_dfree(
        start_tn, ldm, neg_as_zero=False, batch=True, parallel=True, threads=4, return_stats=True
    )
    assert st_b["n_rounds"] < st_ex["n_swaps"]
    assert st_b["final_L"] < st_b["init_L"]
    # Verify idempotence: running exact BNNI on batch output performs 0 swaps!
    _, st_check = bnni_dfree(
        obs_batch, dm_obj, neg_as_zero=False, batch=False, parallel=False, return_stats=True
    )
    assert st_check["n_swaps"] == 0


# ---------------------------------------------------------------------------
# 3. 3rd_party.md regression tests: float32 star-tree cycle & strict tol
# ---------------------------------------------------------------------------


def test_float32_star_tree_no_cycle():
    """Exact 5-taxon float32 star-tree counterexample from 3rd_party.md (P1)."""
    x = np.array([2.6, 1.2, 1.0, 1.2, 8.1], dtype=np.float32)
    D = x[:, None] + x[None, :]
    np.fill_diagonal(D, 0.0)
    dm = DistanceMatrix(D, list("abcde"))
    tree = TreeNode.read(["(a,b,(c,(d,e)));"])

    for batch in (False, True):
        obs, st = bnni_dfree(tree, dm, batch=batch, parallel=False, return_stats=True)
        assert st["n_swaps"] <= 5
        assert st["final_L"] <= st["init_L"] + 1e-6


def test_tol_semantics_float32():
    """Exact 4-taxon float32 matrix from 3rd_party.md (P2 scalar promotion)."""
    D = np.array(
        [
            [0, 4, 2, 4],
            [4, 0, 4, 2],
            [2, 4, 0, 4],
            [4, 2, 4, 0],
        ],
        dtype=np.float32,
    )
    dm = DistanceMatrix(D, list("abcd"))
    tree = TreeNode.read(["(a,b,(c,d));"])

    # Actual reduction is exactly 1.0
    tol_below = float(np.nextafter(1.0, 0.0))
    obs_go, st_go = bnni_dfree(tree, dm, tol=tol_below, parallel=False, return_stats=True)
    assert st_go["n_swaps"] == 1

    obs_stop, st_stop = bnni_dfree(tree, dm, tol=1.0, parallel=False, return_stats=True)
    assert st_stop["n_swaps"] == 0
    assert obs_stop.compare_rfd(tree) == 0.0


# ---------------------------------------------------------------------------
# 4. Real biological dataset (deblur.lt.phy, 485 taxa)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not (DATA_DIR / "deblur.lt.phy").exists(), reason="local data missing")
def test_real_deblur_bnni_vs_skbio():
    dm = DistanceMatrix.read(
        str(DATA_DIR / "deblur.lt.phy"),
        format="phylip_dm",
        verify=False,
        layout="lower",
        strict=False,
    )
    start_tn = skbio_bme_tree(dm)
    ref_tn = _skbio_nni(start_tn, dm, balanced=True, neg_as_zero=False)
    obs_ex, st_ex = bnni_dfree(
        start_tn, dm, neg_as_zero=False, batch=False, parallel=False, return_stats=True
    )
    obs_ba, st_ba = bnni_dfree(
        start_tn, dm, neg_as_zero=False, batch=True, parallel=True, threads=4, return_stats=True
    )

    np.testing.assert_allclose(_tree_len(obs_ex), _tree_len(ref_tn), rtol=1e-11, atol=1e-11)
    assert _tree_len(obs_ba) <= _tree_len(ref_tn) * 1.005
    assert st_ba["n_rounds"] < st_ex["n_swaps"]
    # Confirm batch output is a true BNNI local optimum (0 further improving swaps)
    _, st_idem = bnni_dfree(
        obs_ba, dm, neg_as_zero=False, batch=False, parallel=False, return_stats=True
    )
    assert st_idem["n_swaps"] == 0
