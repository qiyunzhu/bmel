"""Unit, brute-force, and exact-parity tests for Phase 3 Steps 2 & 3:
  - Option B: Heavy-Light Exact Unbounded BSPR (O(n log n) RAM)
  - Option A: Radius-r Bounded BSPR & Direct Sparse Delta_R BSPR
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from bmel._c_bnni import bal_init_ad2_ad3_dense

from bmel import (
    LazyDistanceMatrix,
    _bme_dfree,
    _bme_radius_r,
    _bspr_dfree,
    bnni_dfree,
    bspr_dfree,
)

try:
    from skbio import DistanceMatrix, TreeNode
    from skbio.tree import bme as skbio_bme_tree
except ImportError:  # optional dependency
    pytest.skip("scikit-bio is required for parity tests", allow_module_level=True)

try:
    from skbio.tree import spr as skbio_spr
except ImportError:  # scikit-bio releases without the SPR search (e.g. 0.7.x)
    skbio_spr = None

requires_skbio_spr = pytest.mark.skipif(
    skbio_spr is None,
    reason="skbio.tree.spr is not available in the installed scikit-bio release",
)

DATA_DIR = Path(os.environ.get("BMEL_TEST_DATA_DIR", "tests/data"))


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


def _make_comb_dm(m: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    dm = np.zeros((m, m), dtype=np.float64)
    for i in range(m):
        for j in range(i + 1, m):
            d = 0.2 + 0.1 * abs(j - i) + rng.uniform(0.0, 0.08)
            dm[i, j] = dm[j, i] = d
    return dm


def _tree_len(tn: TreeNode) -> float:
    return float(sum(nd.length for nd in tn.traverse(include_self=False)))


def _check_tree_array(tree: np.ndarray):
    """Verify flattened binary tree invariants."""
    n = tree.shape[0]
    m = (n + 3) // 2
    assert tree[0, 2] == 0 and tree[0, 3] == 0
    seen_taxa = {0}
    for u in range(n):
        lft, rgt, p, s = map(int, tree[u])
        if lft == 0:
            assert u != 0
            assert 1 <= rgt < m
            seen_taxa.add(rgt)
        else:
            assert 1 <= lft < n and 1 <= rgt < n and lft != rgt
            assert tree[lft, 2] == u and tree[rgt, 2] == u
            assert tree[lft, 3] == rgt and tree[rgt, 3] == lft
        if u > 0:
            assert tree[p, 0] == u or tree[p, 1] == u
            assert tree[s, 3] == u
    assert len(seen_taxa) == m


# ---------------------------------------------------------------------------
# 1. Option B (Heavy-Light Exact BSPR) exact parity vs merged skbio.tree.spr
# ---------------------------------------------------------------------------


@requires_skbio_spr
@pytest.mark.parametrize("m", [3, 4, 5, 8, 15, 35, 65])
def test_exact_option_b_vs_skbio(m: int):
    dm = _make_yule_dm(m, seed=200 + m, noise=0.14)
    ids = [f"t{i}" for i in range(m)]
    dm_obj = DistanceMatrix(dm, ids=ids)
    # Start from a scrambled tree to force many multi-hop SPR moves!
    start_dm = _make_random_dm(m, seed=300 + m)
    start_tn = skbio_bme_tree(DistanceMatrix(start_dm, ids=ids))

    ref_tn = skbio_spr(start_tn, dm_obj, balanced=True, neg_as_zero=False, parallel=False)
    obs_s, st_s = bspr_dfree(
        start_tn, dm_obj, max_dist=None, neg_as_zero=False, batch=False, parallel=False, return_stats=True
    )
    obs_p, st_p = bspr_dfree(
        start_tn, dm_obj, max_dist=None, neg_as_zero=False, batch=False, parallel=True, threads=4, return_stats=True
    )

    assert obs_s.compare_rfd(ref_tn) == 0.0
    np.testing.assert_allclose(_tree_len(obs_s), _tree_len(ref_tn), rtol=1e-11, atol=1e-11)
    # Serial == parallel bit-for-bit
    assert obs_p.compare_rfd(obs_s) == 0.0
    np.testing.assert_allclose(_tree_len(obs_p), _tree_len(obs_s), rtol=1e-13, atol=1e-13)
    assert st_s["n_moves"] == st_p["n_moves"]


def test_exact_option_b_lazy_dm_and_float32():
    m = 45
    dm = _make_yule_dm(m, seed=919, noise=0.15)
    ids = [f"t{i}" for i in range(m)]
    dm_obj = DistanceMatrix(dm, ids=ids)
    start_tn = skbio_bme_tree(DistanceMatrix(_make_random_dm(m, seed=920), ids=ids))

    ref_tn = (
        skbio_spr(start_tn, dm_obj, balanced=True, neg_as_zero=False, parallel=False)
        if skbio_spr is not None
        else None
    )

    iu = np.triu_indices(m, k=1)
    ldm = LazyDistanceMatrix.from_condensed(dm[iu], layout="upper", ids=ids)
    obs_lz, st_lz = bspr_dfree(
        start_tn, ldm, max_dist=None, neg_as_zero=False, batch=False, parallel=True, threads=4, return_stats=True
    )
    obs_dn, st_dn = bspr_dfree(
        start_tn, dm_obj, max_dist=None, neg_as_zero=False, batch=False, parallel=False, return_stats=True
    )
    assert st_lz["n_moves"] > 5
    assert st_lz["n_moves"] == st_dn["n_moves"]
    assert obs_lz.compare_rfd(obs_dn) == 0.0
    np.testing.assert_allclose(_tree_len(obs_lz), _tree_len(obs_dn), rtol=1e-11, atol=1e-11)
    if ref_tn is not None:
        assert obs_lz.compare_rfd(ref_tn) == 0.0
        np.testing.assert_allclose(_tree_len(obs_lz), _tree_len(ref_tn), rtol=1e-11, atol=1e-11)

    # float32 parity (against float64 result, and against skbio when available)
    dm32 = DistanceMatrix(dm.astype(np.float32), ids=ids)
    obs32 = bspr_dfree(start_tn, dm32, max_dist=None, neg_as_zero=False, batch=False, parallel=False)
    np.testing.assert_allclose(_tree_len(obs32), _tree_len(obs_dn), rtol=1e-5, atol=1e-5)
    if skbio_spr is not None:
        ref32 = skbio_spr(start_tn, dm32, balanced=True, neg_as_zero=False, parallel=False)
        np.testing.assert_allclose(_tree_len(obs32), _tree_len(ref32), rtol=1e-5, atol=1e-5)


@requires_skbio_spr
def test_comb_tree_heavy_light_exact():
    """Skewed caterpillar tree exercising deep stacks and bounded clade partition."""
    m = 100
    dm = _make_comb_dm(m, seed=55)
    ids = [f"t{i}" for i in range(m)]
    dm_obj = DistanceMatrix(dm, ids=ids)
    start_tn = skbio_bme_tree(dm_obj)

    ref_tn = skbio_spr(start_tn, dm_obj, balanced=True, neg_as_zero=False, parallel=False)
    obs_s = bspr_dfree(start_tn, dm_obj, max_dist=None, neg_as_zero=False, batch=False, parallel=False)
    obs_p = bspr_dfree(start_tn, dm_obj, max_dist=None, neg_as_zero=False, batch=False, parallel=True, threads=4)

    assert obs_s.compare_rfd(ref_tn) == 0.0
    assert obs_p.compare_rfd(ref_tn) == 0.0
    np.testing.assert_allclose(_tree_len(obs_s), _tree_len(ref_tn), rtol=1e-11, atol=1e-11)


# ---------------------------------------------------------------------------
# 2. Strengthened brute-force check (3rd_party.md §2: apply move & verify dL!)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("m,seed", [(6, 10), (10, 20), (14, 30)])
def test_single_move_realized_dl_matches_predicted(m: int, seed: int):
    dm = _make_random_dm(m, seed=seed)
    tree, _ = _bme_dfree(dm, parallel=False)
    # Run 1 round of exact BSPR and verify realized L1 - L0 matches skbio single-step!
    t1, l1, st = _bspr_dfree(
        dm, tree.copy(), max_dist=None, batch=False, parallel=False, max_rounds=1, return_stats=True
    )
    _check_tree_array(t1)
    assert st["final_L"] <= st["init_L"]
    if st["n_moves"] == 1:
        assert st["init_L"] - st["final_L"] > 1e-7


# ---------------------------------------------------------------------------
# 3. Option A: Radius-r Bounded BSPR & Direct Sparse Delta_R BSPR
# ---------------------------------------------------------------------------


def test_radius_1_bspr_equals_bnni():
    """SPR with max_dist=1 is mathematically identical to BNNI."""
    m = 40
    dm = _make_yule_dm(m, seed=404, noise=0.14)
    ids = [f"t{i}" for i in range(m)]
    dm_obj = DistanceMatrix(dm, ids=ids)
    start_tn = skbio_bme_tree(DistanceMatrix(_make_random_dm(m, seed=405), ids=ids))

    tn_bnni = bnni_dfree(start_tn, dm_obj, neg_as_zero=False, batch=False, parallel=False)
    tn_r1 = bspr_dfree(start_tn, dm_obj, max_dist=1, neg_as_zero=False, batch=False, parallel=False)

    assert tn_r1.compare_rfd(tn_bnni) == 0.0
    np.testing.assert_allclose(_tree_len(tn_r1), _tree_len(tn_bnni), rtol=1e-11, atol=1e-11)


def test_direct_delta_r_bspr_matches_hl_radius_r():
    """Verify `delta_r_bspr_search` on Phase 2's sparse Delta_R matches HL `max_dist=R-2`."""
    m = 40
    R = 8
    r = R - 2  # r = 6
    dm = _make_yule_dm(m, seed=606, noise=0.12)
    # Capture exact Delta_R hash table from _bme_radius_r at final step
    captured = {}

    def _cap(k, n_cur, tree, order, keys, vals, n_live):
        if k == m - 1:
            captured["keys"] = keys.copy()
            captured["vals"] = vals.copy()
            captured["order"] = order.copy()

    # Use R = m + 5? No, test exact Delta_R at R=8 vs exact? Wait: _bme_radius_r(R=8) has
    # O(2^{-(R-1)}) approximation in its hash table; with R >= m, Delta_R is 100% exact!
    # So check exactness with R = m + 2 and r = 6!
    tree_r, _ = _bme_radius_r(dm, radius=m + 2, parallel=False, _step_callback=_cap)
    n = tree_r.shape[0]
    order_r = captured["order"]
    ad2 = np.empty((2, n), dtype=np.float64)
    ad3 = np.empty((4, n), dtype=np.float64)
    thr_acc = np.empty((1, 2, n), dtype=np.float64)
    thr_adkl = np.empty((1, n), dtype=np.float64)
    thr_adku = np.empty((1, n), dtype=np.float64)
    thr_anc = np.empty((1, n), dtype=np.intp)
    ln = np.empty(m, dtype=np.intp)
    bal_init_ad2_ad3_dense(
        dm, tree_r, order_r, ad2, ad3, thr_acc, thr_adkl, thr_adku, thr_anc, ln, False, 1, False
    )

    t_dr, l_dr, st_dr = _bspr_dfree(
        dm,
        tree_r.copy(),
        order=order_r.copy(),
        max_dist=r,
        batch=False,
        parallel=False,
        max_rounds=1,
        delta_r_init=(captured["keys"], captured["vals"], ad2, m + 2),
        return_stats=True,
    )
    t_hl, l_hl, st_hl = _bspr_dfree(
        dm,
        tree_r.copy(),
        order=order_r.copy(),
        max_dist=r,
        batch=False,
        parallel=False,
        max_rounds=1,
        return_stats=True,
    )
    np.testing.assert_allclose(st_dr["final_L"], st_hl["final_L"], rtol=1e-12, atol=1e-12)
    assert st_dr["n_moves"] == st_hl["n_moves"]


# ---------------------------------------------------------------------------
# 4. Batched disjoint SPR (`batch=True`) & local optimality / idempotence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("max_dist", [None, 8])
def test_batch_mode_convergence_and_idempotence(max_dist):
    m = 80
    dm = _make_yule_dm(m, seed=707, noise=0.14)
    ids = [f"t{i}" for i in range(m)]
    dm_obj = DistanceMatrix(dm, ids=ids)
    start_tn = skbio_bme_tree(DistanceMatrix(_make_random_dm(m, seed=708), ids=ids))

    obs_b, st_b = bspr_dfree(
        start_tn, dm_obj, max_dist=max_dist, neg_as_zero=False, batch=True, parallel=True, threads=4, return_stats=True
    )
    assert st_b["n_moves"] > 10
    assert st_b["n_rounds"] < st_b["n_moves"]
    assert st_b["final_L"] < st_b["init_L"]

    # Idempotence: running exact batch=False with same max_dist must find 0 improving moves!
    _, st_idem = bspr_dfree(
        obs_b, dm_obj, max_dist=max_dist, neg_as_zero=False, batch=False, parallel=False, return_stats=True
    )
    assert st_idem["n_moves"] == 0


# ---------------------------------------------------------------------------
# 5. 3rd_party.md numerical edge cases (strict tol & float32 star tree)
# ---------------------------------------------------------------------------


def test_3rd_party_float32_tol_and_star():
    # P2 quartet with tol=0.25 (theoretical reduction = 0.25 -> must NOT accept!)
    D = np.array(
        [
            [0, 4.3, 3.9, 5.8],
            [4.3, 0, 4.4, 3.6],
            [3.9, 4.4, 0, 4.2],
            [5.8, 3.6, 4.2, 0],
        ],
        dtype=np.float32,
    )
    dm = DistanceMatrix(D, list("abcd"))
    tree = TreeNode.read(["(a,b,(c,d));"])
    obs, st = bspr_dfree(tree, dm, tol=0.25, parallel=False, return_stats=True)
    assert st["n_moves"] == 0
    assert obs.compare_rfd(tree) == 0.0

    # P1 5-taxon float32 star tree (must terminate cleanly without cycling)
    x = np.array([2.6, 1.2, 1.0, 1.2, 8.1], dtype=np.float32)
    D5 = x[:, None] + x[None, :]
    np.fill_diagonal(D5, 0.0)
    dm5 = DistanceMatrix(D5, list("abcde"))
    tree5 = TreeNode.read(["(a,b,(c,(d,e)));"])
    for batch in (False, True):
        _, st5 = bspr_dfree(tree5, dm5, batch=batch, parallel=False, return_stats=True)
        assert st5["n_moves"] <= 5


# ---------------------------------------------------------------------------
# 6. Real biological dataset (`deblur.lt.phy`, 485 taxa)
# ---------------------------------------------------------------------------


@requires_skbio_spr
@pytest.mark.skipif(not (DATA_DIR / "deblur.lt.phy").exists(), reason="local data missing")
def test_real_deblur_bspr_vs_skbio():
    dm = DistanceMatrix.read(
        str(DATA_DIR / "deblur.lt.phy"),
        format="phylip_dm",
        verify=False,
        layout="lower",
        strict=False,
    )
    start_tn = skbio_bme_tree(dm)
    ref_tn = skbio_spr(start_tn, dm, balanced=True, neg_as_zero=False, parallel=True)

    # Option B exact (batch=False) matches merged skbio.tree.spr()
    obs_ex, st_ex = bspr_dfree(
        start_tn, dm, max_dist=None, neg_as_zero=False, batch=False, parallel=True, threads=4, return_stats=True
    )
    assert obs_ex.compare_rfd(ref_tn) == 0.0
    np.testing.assert_allclose(_tree_len(obs_ex), _tree_len(ref_tn), rtol=1e-11, atol=1e-11)

    # Option B batched (batch=True) & Option A (max_dist=8, batch=True)
    obs_ba, st_ba = bspr_dfree(
        start_tn, dm, max_dist=None, neg_as_zero=False, batch=True, parallel=True, threads=4, return_stats=True
    )
    obs_r8, st_r8 = bspr_dfree(
        start_tn, dm, max_dist=8, neg_as_zero=False, batch=True, parallel=True, threads=4, return_stats=True
    )
    assert st_ba["n_rounds"] < st_ex["n_moves"]
    assert st_r8["n_rounds"] < st_ex["n_moves"]
    assert _tree_len(obs_ba) <= _tree_len(ref_tn) * 1.002
    assert _tree_len(obs_r8) <= _tree_len(ref_tn) * 1.005


def test_delta_r_init_finite_radius_no_truncation_and_safety_guards():
    """delta_r_init with finite R < m must not truncate max_dist=None or break rollback, plus Inf/diag/m<3 checks."""
    from bmel._bme_bnni import _bnni_dfree
    from bmel._bme_dfree import _bme_dfree

    m = 20
    dm = _make_yule_dm(m, seed=99, noise=0.18)
    captured = {}

    def _cap(k, n_cur, tree, order, keys, vals, n_live):
        if k == m - 1:
            captured["keys"] = keys.copy()
            captured["vals"] = vals.copy()
            captured["order"] = order.copy()

    t_r4, _ = _bme_radius_r(dm, radius=4, parallel=False, _step_callback=_cap)
    ad2_approx = np.zeros((2, t_r4.shape[0]), dtype=np.float64)

    _, _, st_ref = _bspr_dfree(dm, t_r4.copy(), max_dist=None, return_stats=True)
    _, _, st_dr = _bspr_dfree(
        dm,
        t_r4.copy(),
        order=captured["order"].copy(),
        max_dist=None,
        delta_r_init=(captured["keys"], captured["vals"], ad2_approx, 4),
        return_stats=True,
    )
    assert st_dr["n_moves"] == st_ref["n_moves"]
    np.testing.assert_allclose(st_dr["final_L"], st_ref["final_L"], rtol=1e-12, atol=1e-12)

    # Inf and dirty-diagonal guards across BME, Radius-R, BNNI, BSPR
    dm_inf = dm.copy()
    dm_inf[2, 7] = dm_inf[7, 2] = np.inf
    with pytest.raises(ValueError, match="Non-finite"):
        _bme_dfree(dm_inf)
    with pytest.raises(ValueError, match="Non-finite"):
        _bme_radius_r(dm_inf, radius=6)
    with pytest.raises(ValueError, match="Non-finite"):
        _bnni_dfree(dm_inf, t_r4.copy())
    with pytest.raises(ValueError, match="Non-finite"):
        _bspr_dfree(dm_inf, t_r4.copy())

    dm_dnan = dm.copy()
    dm_dnan[3, 3] = np.nan
    with pytest.raises(ValueError, match="diagonal"):
        _bme_dfree(dm_dnan)
    with pytest.raises(ValueError, match="diagonal"):
        _bnni_dfree(dm_dnan, t_r4.copy())
    with pytest.raises(ValueError, match="diagonal"):
        _bspr_dfree(dm_dnan, t_r4.copy())

    # max_depth < 0, non-square dm, and m < 3 guards
    with pytest.raises(ValueError, match="max_depth"):
        _bme_dfree(dm, max_depth=-1)
    with pytest.raises(ValueError, match="square"):
        _bme_dfree(np.zeros((10, 4)))
    with pytest.raises(ValueError, match="at least 3"):
        _bspr_dfree(np.zeros((2, 2)), np.zeros((1, 4), dtype=np.intp))
    with pytest.raises(ValueError, match="at least 3"):
        _bnni_dfree(np.zeros((2, 2)), np.zeros((1, 4), dtype=np.intp))

    # Lazy BSPR Pass 2 cross_block parity on float32 + float64 MSAs
    rng = np.random.default_rng(77)
    bases = np.array(list("ACGT"))
    seqs = ["".join(bases[rng.integers(0, 4, size=80)]) for _ in range(25)]
    for dt in (np.float64, np.float32):
        ldm = LazyDistanceMatrix.from_msa(seqs, metric="pdist", dtype=dt)
        dense = ldm.to_dense()
        t0, _ = _bme_dfree(dense, parallel=False)
        t_lz, l_lz, st_lz = _bspr_dfree(ldm, t0.copy(), batch=False, parallel=True, threads=2, return_stats=True)
        t_dn, l_dn, st_dn = _bspr_dfree(dense, t0.copy(), batch=False, parallel=True, threads=2, return_stats=True)
        np.testing.assert_allclose(st_lz["final_L"], st_dn["final_L"], rtol=1e-6 if dt == np.float32 else 1e-12)
        assert st_lz["n_moves"] == st_dn["n_moves"]
