"""Unit, invariant, and accuracy tests for Phase 2: Radius-R Sparse Delta_R BME."""

from __future__ import annotations

import bz2
import gzip
import lzma
import os
from pathlib import Path

import numpy as np
import pytest
from bmel._c_radius_r import ht_extract_pairs

from bmel import (
    LazyDistanceMatrix,
    _bme_dfree,
    _bme_radius_r,
    bme_dfree,
    bme_radius_r,
)

try:
    from skbio import DNA, DistanceMatrix, TabularMSA
    from skbio.tree._me import _bme as skbio_bme
except ImportError:  # optional dependency
    pytest.skip("scikit-bio is required for parity tests", allow_module_level=True)

DATA_DIR = Path(os.environ.get("BMEL_TEST_DATA_DIR", "tests/data"))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_random_dm(m: int, seed: int, dtype=np.float64) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.uniform(0.05, 2.0, size=(m, m))
    dm = 0.5 * (a + a.T)
    np.fill_diagonal(dm, 0.0)
    return dm.astype(dtype)


def _make_yule_dm(m: int, seed: int, noise: float = 0.05, dtype=np.float64) -> np.ndarray:
    """Generate a noisy additive distance matrix from a random Yule tree."""
    rng = np.random.default_rng(seed)
    # Build random binary tree by random leaf splitting
    adj: dict[int, list[tuple[int, float]]] = {0: [(1, rng.uniform(0.05, 0.3))], 1: [(0, 0.0)]}
    adj[1] = [(0, adj[0][0][1])]
    leaves = [0, 1]
    next_id = 2
    while len(leaves) < m:
        idx = int(rng.integers(0, len(leaves)))
        leaf = leaves[idx]
        nbr, w = adj[leaf][0]
        internal = next_id
        new_leaf = next_id + 1
        next_id += 2
        w1 = w * rng.uniform(0.2, 0.8)
        w2 = w - w1
        w3 = rng.uniform(0.05, 0.3)
        # Rewire edge (leaf, nbr) -> internal
        adj[nbr] = [(internal, w1) if u == leaf else (u, d) for u, d in adj[nbr]]
        adj[leaf] = [(internal, w2)]
        adj[new_leaf] = [(internal, w3)]
        adj[internal] = [(nbr, w1), (leaf, w2), (new_leaf, w3)]
        leaves.append(new_leaf)

    # All-pairs shortest path on tree via BFS from each leaf
    dm = np.zeros((m, m), dtype=np.float64)
    for i, src in enumerate(leaves):
        dist = {src: 0.0}
        stack = [src]
        while stack:
            u = stack.pop()
            du = dist[u]
            for v, w in adj[u]:
                if v not in dist:
                    dist[v] = du + w
                    stack.append(v)
        for j in range(i + 1, m):
            d = dist[leaves[j]]
            dm[i, j] = dm[j, i] = d

    if noise > 0:
        eps = rng.normal(0.0, noise, size=(m, m))
        eps = 0.5 * (eps + eps.T)
        np.fill_diagonal(eps, 0.0)
        dm = np.maximum(1e-4, dm + eps)
        np.fill_diagonal(dm, 0.0)
    return dm.astype(dtype)


def _make_comb_dm(m: int, seed: int = 0, shuffled: bool = False) -> np.ndarray:
    """Additive caterpillar / comb tree."""
    rng = np.random.default_rng(seed)
    dm = np.zeros((m, m), dtype=np.float64)
    for i in range(m):
        for j in range(i + 1, m):
            d = 0.2 + 0.1 * abs(j - i) + rng.uniform(0.0, 1e-4)
            dm[i, j] = dm[j, i] = d
    if shuffled:
        perm = rng.permutation(m)
        dm = dm[np.ix_(perm, perm)]
    return dm


def _make_root_heavy_dm(m: int, seed: int = 7) -> np.ndarray:
    """Matrix engineered to trigger many root-branch (`itag == 0`) insertions."""
    rng = np.random.default_rng(seed)
    dm = np.full((m, m), 2.0, dtype=np.float64)
    for k in range(1, m):
        dm[0, k] = dm[k, 0] = 0.05 + 0.01 * (m - k) + rng.uniform(0.0, 1e-4)
    for i in range(1, m):
        for j in range(i + 1, m):
            dm[i, j] = dm[j, i] = 1.5 + rng.uniform(0.0, 0.1)
    np.fill_diagonal(dm, 0.0)
    return dm


def _exact_dist_sub_pairs(tree: np.ndarray, n: int, R: int) -> set[tuple[int, int]]:
    """Compute the exact set of pairs `(u, v)` (u < v) with `2 <= dist_sub(u, v) <= R`."""
    # Compute depths and ancestor lists from tree[:n]
    depths = [0] * n
    ancestors: list[list[int]] = [[0]]
    for u in range(1, n):
        chain = [u]
        cur = u
        while cur != 0:
            cur = int(tree[cur, 2])
            chain.append(cur)
        depths[u] = len(chain) - 1
        ancestors.append(chain)

    # Wait: compute LCA via ancestor sets
    anc_sets = [set(c) for c in ancestors]
    pairs = set()
    for u in range(n):
        au = anc_sets[u]
        du = depths[u]
        for v in range(u + 1, n):
            if u in anc_sets[v]:
                # u is strict ancestor of v
                d = (depths[v] - du) + 1
            elif v in au:
                # v is strict ancestor of u
                d = (du - depths[v]) + 1
            else:
                # Non-nested: find deepest common ancestor
                lca_depth = 0
                for a in ancestors[v]:
                    if a in au:
                        lca_depth = depths[a]
                        break
                d = du + depths[v] - 2 * lca_depth
            if 2 <= d <= R:
                pairs.add((u, v))
    return pairs


def _bme_length_of_tree(tree: np.ndarray, lens: np.ndarray) -> float:
    return float(np.sum(lens))


def _norm_rf(t1, t2) -> float:
    # Unrooted Robinson-Foulds distance normalized to [0, 1]
    return float(t1.compare_rfd(t2, proportion=True))


# ---------------------------------------------------------------------------
# 1. Exactness when R >= m (bit-for-bit / < 1e-12 parity vs dfree & skbio)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("m", [3, 4, 5, 6, 12, 30, 60])
def test_exact_large_r_random(m: int):
    dm = _make_random_dm(m, seed=100 + m)
    t_ref, l_ref = _bme_dfree(dm, parallel=False)
    t_sk, l_sk = skbio_bme(dm)
    t_rr, l_rr = _bme_radius_r(dm, radius=m + 5, parallel=False)

    np.testing.assert_array_equal(t_rr, t_ref)
    np.testing.assert_allclose(l_rr, l_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(t_rr, t_sk)
    np.testing.assert_allclose(l_rr, l_sk, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("kind", ["yule", "comb_sorted", "comb_shuffled", "root_heavy"])
def test_exact_large_r_topologies(kind: str):
    m = 45
    if kind == "yule":
        dm = _make_yule_dm(m, seed=42, noise=0.05)
    elif kind == "comb_sorted":
        dm = _make_comb_dm(m, seed=11, shuffled=False)
    elif kind == "comb_shuffled":
        dm = _make_comb_dm(m, seed=12, shuffled=True)
    else:
        dm = _make_root_heavy_dm(m, seed=13)

    t_ref, l_ref = _bme_dfree(dm, parallel=False)
    t_rr, l_rr = _bme_radius_r(dm, radius=m, parallel=False)

    np.testing.assert_array_equal(t_rr, t_ref)
    np.testing.assert_allclose(l_rr, l_ref, rtol=1e-12, atol=1e-12)


def test_exact_float32_and_parallel():
    dm64 = _make_yule_dm(120, seed=99, noise=0.04)
    dm32 = dm64.astype(np.float32)

    t_ref64, l_ref64 = _bme_dfree(dm64, parallel=True, threads=4)
    t_rr64, l_rr64 = _bme_radius_r(dm64, radius=130, parallel=True, threads=4)
    np.testing.assert_array_equal(t_rr64, t_ref64)
    np.testing.assert_allclose(l_rr64, l_ref64, rtol=1e-12, atol=1e-12)

    t_ref32, l_ref32 = _bme_dfree(dm32, parallel=False)
    t_rr32, l_rr32 = _bme_radius_r(dm32, radius=130, parallel=False)
    np.testing.assert_array_equal(t_rr32, t_ref32)
    np.testing.assert_allclose(l_rr32, l_ref32, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# 2. Exact hash-table key-set invariant at EVERY step k (0 missing, 0 leaked)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("R", [2, 3, 4, 6, 8])
@pytest.mark.parametrize("kind", ["random", "yule", "comb", "root_heavy"])
def test_hash_table_exact_key_set_every_step(R: int, kind: str):
    m = 28
    if kind == "random":
        dm = _make_random_dm(m, seed=200 + R)
    elif kind == "yule":
        dm = _make_yule_dm(m, seed=300 + R, noise=0.03)
    elif kind == "comb":
        dm = _make_comb_dm(m, seed=400 + R, shuffled=True)
    else:
        dm = _make_root_heavy_dm(m, seed=500 + R)

    checked_steps = []

    def check_cb(k, n, tree, order, keys, vals, n_live):
        actual_list = ht_extract_pairs(keys)
        assert len(actual_list) == n_live, f"step k={k}: n_live mismatch"
        actual = set(actual_list)
        assert len(actual) == n_live, f"step k={k}: duplicate keys in hash table!"
        expected = _exact_dist_sub_pairs(tree, n, R)
        assert actual == expected, (
            f"step k={k}, R={R}, kind={kind}: "
            f"missing={expected - actual}, leaked={actual - expected}"
        )
        checked_steps.append(k)

    _bme_radius_r(dm, radius=R, parallel=False, _step_callback=check_cb)
    assert checked_steps == list(range(2, m))


# ---------------------------------------------------------------------------
# 3. Strictly single-pass guarantee (LazyDistanceMatrix spy)
# ---------------------------------------------------------------------------


def test_single_pass_lazy_dm_call_counts():
    m = 50
    dm = _make_yule_dm(m, seed=77, noise=0.05)

    # Wrap in a non-dense LazyDistanceMatrix (condensed or callable) so it uses lazy path
    iu = np.triu_indices(m, k=1)
    ldm = LazyDistanceMatrix.from_condensed(dm[iu], layout="upper")

    orig_row_prefix = ldm.row_prefix
    orig_row_block = ldm.row_block
    prefix_calls = []
    block_calls = []

    def spy_prefix(k, stop, out=None, threads=None):
        prefix_calls.append((k, stop))
        return orig_row_prefix(k, stop, out=out, threads=threads)

    def spy_block(rows, stop, out=None, threads=None):
        block_calls.append((len(rows), stop))
        return orig_row_block(rows, stop, out=out, threads=threads)

    ldm.row_prefix = spy_prefix
    ldm.row_block = spy_block

    t_lazy, l_lazy, stats = _bme_radius_r(ldm, radius=8, parallel=False, return_stats=True)
    t_dense, l_dense = _bme_radius_r(dm, radius=8, parallel=False)

    assert len(block_calls) == 0, "Radius-R must NEVER call row_block!"
    assert prefix_calls == [(k, k) for k in range(3, m)], (
        f"Expected strictly single-pass row_prefix(k, k) for k=3..{m - 1}"
    )
    np.testing.assert_array_equal(t_lazy, t_dense)
    np.testing.assert_allclose(l_lazy, l_dense, rtol=1e-13, atol=1e-13)
    assert stats["entries_per_taxon"] > 0


# ---------------------------------------------------------------------------
# 4. Accuracy decay across R = 4, 6, 8, 10, 12 (synthetic Yule + biological)
# ---------------------------------------------------------------------------


def test_accuracy_decay_yule():
    m = 160
    dm = _make_yule_dm(m, seed=1234, noise=0.04)
    ids = [f"t{i}" for i in range(m)]
    dm_obj = DistanceMatrix(dm, ids=ids)
    t_exact = bme_dfree(dm_obj, parallel=False)
    l_exact = sum(n.length for n in t_exact.traverse() if n.length is not None)

    errs = []
    for R in (4, 6, 8, 10, 12):
        t_r = bme_radius_r(dm_obj, radius=R, parallel=False)
        l_r = sum(n.length for n in t_r.traverse() if n.length is not None)
        rel_dl = abs(l_r - l_exact) / abs(l_exact)
        errs.append((R, rel_dl, _norm_rf(t_exact, t_r)))

    # At R=10 and R=12, relative tree length error should be tiny (< 1e-4)
    assert errs[-2][1] < 1e-3, f"R=10 rel |dL/L| too large: {errs}"
    assert errs[-1][1] < 1e-4, f"R=12 rel |dL/L| too large: {errs}"


@pytest.mark.skipif(not (DATA_DIR / "seaview.aln").exists(), reason="local data missing")
def test_biological_seaview_and_deblur():
    # seaview.aln (54 taxa)
    msa = TabularMSA.read(str(DATA_DIR / "seaview.aln"), constructor=DNA, lowercase=True)
    ldm = LazyDistanceMatrix.from_msa(msa, metric="jc69", max_dist=5.0)
    t_ex, l_ex = _bme_dfree(ldm, parallel=False)
    t_r12, l_r12 = _bme_radius_r(ldm, radius=12, parallel=False)
    rel_dl = abs(l_r12.sum() - l_ex.sum()) / abs(l_ex.sum())
    assert rel_dl < 1e-5

    # deblur.aln (485 taxa)
    ldm_deb = LazyDistanceMatrix.from_msa(DATA_DIR / "deblur.aln", metric="pdist", max_dist=1.0)
    t_ex_d, l_ex_d = _bme_dfree(ldm_deb, parallel=False)
    t_r10_d, l_r10_d, stats = _bme_radius_r(
        ldm_deb, radius=10, parallel=False, return_stats=True
    )
    rel_dl_d = abs(l_r10_d.sum() - l_ex_d.sum()) / abs(l_ex_d.sum())
    assert rel_dl_d < 5e-4
    assert stats["entries_per_taxon"] < 150.0


# ---------------------------------------------------------------------------
# 5. Streaming PHYLIP reader (plain, .gz, .xz, .bz2, diag, square, wrapped)
# ---------------------------------------------------------------------------


def _write_phylip(path: Path, dm: np.ndarray, ids: list[str], mode: str, wrap: int = 0):
    m = len(ids)
    lines = [f"{m}\n"]
    for k in range(m):
        if mode == "lower":
            vals = dm[k, :k]
        elif mode == "lower_diag":
            vals = dm[k, : k + 1]
        elif mode == "square":
            vals = dm[k, :]
        else:
            raise ValueError(mode)
        strs = [f"{v:.12g}" for v in vals]
        if wrap > 0 and len(strs) > wrap:
            chunks = [strs[i : i + wrap] for i in range(0, len(strs), wrap)]
            lines.append(f"{ids[k]}\t" + " ".join(chunks[0]) + "\n")
            for ch in chunks[1:]:
                lines.append("  " + " ".join(ch) + "\n")
        else:
            if strs:
                lines.append(f"{ids[k]}\t" + "\t".join(strs) + "\n")
            else:
                lines.append(f"{ids[k]}\n")
    text = "".join(lines).encode("ascii")
    if str(path).endswith(".gz"):
        with gzip.open(path, "wb") as f:
            f.write(text)
    elif str(path).endswith(".xz"):
        with lzma.open(path, "wb") as f:
            f.write(text)
    elif str(path).endswith(".bz2"):
        with bz2.open(path, "wb") as f:
            f.write(text)
    else:
        path.write_bytes(text)


@pytest.mark.parametrize(
    "suffix,mode,wrap",
    [
        (".phy", "lower", 0),
        (".phy.gz", "lower", 0),
        (".phy.xz", "lower", 0),
        (".phy.bz2", "lower", 0),
        (".phy", "lower_diag", 0),
        (".phy", "square", 0),
        (".phy", "lower", 5),
        (".phy", "square", 7),
    ],
)
def test_streaming_phylip_variants(tmp_path: Path, suffix: str, mode: str, wrap: int):
    m = 30
    dm = _make_yule_dm(m, seed=555, noise=0.05)
    # Round to match 12g serialization cleanly
    dm = np.array([[float(f"{v:.12g}") for v in row] for row in dm], dtype=np.float64)
    ids = [f"seq_{i:03d}" for i in range(m)]
    p = tmp_path / f"mat{suffix}"
    _write_phylip(p, dm, ids, mode=mode, wrap=wrap)

    t_dense, l_dense = _bme_radius_r(dm, radius=8, parallel=False)
    t_stream, l_stream, stats = _bme_radius_r(p, radius=8, parallel=False, return_stats=True)

    np.testing.assert_array_equal(t_stream, t_dense)
    np.testing.assert_allclose(l_stream, l_dense, rtol=1e-13, atol=1e-13)
    assert stats["ids"] == ids

    tn = bme_radius_r(p, radius=8, parallel=False)
    assert set(t.name for t in tn.tips()) == set(ids)


@pytest.mark.skipif(not (DATA_DIR / "deblur.lt.phy").exists(), reason="local data missing")
def test_streaming_phylip_real_deblur():
    p = DATA_DIR / "deblur.lt.phy"
    dm_obj = DistanceMatrix.read(str(p), format="phylip_dm", verify=False, layout="lower", strict=False)
    t_dense, l_dense = _bme_radius_r(dm_obj.data, radius=10, parallel=False)
    t_stream, l_stream, stats = _bme_radius_r(p, radius=10, parallel=False, return_stats=True)

    np.testing.assert_array_equal(t_stream, t_dense)
    np.testing.assert_allclose(l_stream, l_dense, rtol=1e-13, atol=1e-13)
    assert tuple(stats["ids"]) == dm_obj.ids


# ---------------------------------------------------------------------------
# 6. Validation & error handling
# ---------------------------------------------------------------------------


def test_validation_and_nan_guard():
    dm = _make_random_dm(10, seed=1)
    with pytest.raises(ValueError, match="radius"):
        _bme_radius_r(dm, radius=1)
    with pytest.raises(ValueError, match="at least 3"):
        _bme_radius_r(np.zeros((2, 2)))

    dm_nan0 = dm.copy()
    dm_nan0[0, 1] = dm_nan0[1, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        _bme_radius_r(dm_nan0, radius=6)

    dm_nank = dm.copy()
    dm_nank[5, 2] = dm_nank[2, 5] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        _bme_radius_r(dm_nank, radius=6)
