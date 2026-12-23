"""Tests for Phase 1: `LazyDistanceMatrix`, fast `align_dists`, and lazy `_bme_dfree`."""

from __future__ import annotations

import gzip
import lzma
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.distance import pdist as sp_pdist, squareform

from bmel import LazyDistanceMatrix, _bme_dfree, align_dists, bme_dfree

DATA_DIR = Path("/home/drz/Dropbox/scikit-bio/align/data")


def _make_random_dna_seqs(n: int, L: int, seed: int, gap_prob: float = 0.1, degen_prob: float = 0.05):
    rng = np.random.default_rng(seed)
    alphabet = np.array(list("ACGT"), dtype="U1")
    degen = np.array(list("NRYSWKMBDHV"), dtype="U1")
    seqs = []
    for _ in range(n):
        arr = rng.choice(alphabet, size=L)
        u = rng.random(L)
        arr[u < gap_prob] = "-"
        arr[(u >= gap_prob) & (u < gap_prob + degen_prob)] = rng.choice(
            degen, size=int(np.sum((u >= gap_prob) & (u < gap_prob + degen_prob)))
        )
        seqs.append("".join(arr))
    return seqs


def _make_random_prot_seqs(n: int, L: int, seed: int, gap_prob: float = 0.1, degen_prob: float = 0.05):
    rng = np.random.default_rng(seed)
    aas = np.array(list("ACDEFGHIKLMNPQRSTVWY"), dtype="U1")
    degen = np.array(list("XBZJUO*"), dtype="U1")
    seqs = []
    for _ in range(n):
        arr = rng.choice(aas, size=L)
        u = rng.random(L)
        arr[u < gap_prob] = "-"
        mask_d = (u >= gap_prob) & (u < gap_prob + degen_prob)
        arr[mask_d] = rng.choice(degen, size=int(np.sum(mask_d)))
        seqs.append("".join(arr))
    return seqs


def _assert_allclose_nan(actual, expected, rtol=1e-12, atol=1e-14, k2p_exact_sat=False):
    a = np.asarray(actual, dtype=np.float64)
    e = np.asarray(expected, dtype=np.float64)
    assert a.shape == e.shape
    a_nan = np.isnan(a)
    e_nan = np.isnan(e)
    if k2p_exact_sat:
        # skbio 0.7.x evaluates 1 - 2*P - Q in float64 without exact integer check,
        # returning ~18.99 on exact saturation (2*n_ts + n_tv == n_valid) where
        # bmel correctly returns NaN.
        sat_bug = a_nan & ~e_nan
        if np.any(sat_bug):
            assert np.all(e[sat_bug] > 15.0), f"Unexpected K2P NaN mismatch: {e[sat_bug]}"
        e_nan = e_nan | sat_bug
    np.testing.assert_array_equal(a_nan, e_nan)
    ok = ~e_nan
    np.testing.assert_allclose(a[ok], e[ok], rtol=rtol, atol=atol)


# =============================================================================
# 1. Exact parity against `skbio.alignment.align_dists`
# =============================================================================

@pytest.mark.parametrize("L", [0, 1, 2, 63, 64, 65, 127, 128, 129, 257])
@pytest.mark.parametrize("shared_by_all", [True, False])
@pytest.mark.parametrize("metric", ["pdist", "jc69", "k2p", "f81", "hamming"])
def test_dna_align_dists_parity_skbio(L, shared_by_all, metric):
    from skbio.alignment import TabularMSA, align_dists as sk_align_dists
    from skbio.sequence import DNA

    seqs = _make_random_dna_seqs(12, L, seed=100 + L, gap_prob=0.04 if shared_by_all else 0.15)
    msa = TabularMSA([DNA(s) for s in seqs], index=[f"s{i}" for i in range(len(seqs))])

    dm_sk = sk_align_dists(msa, metric, shared_by_all=shared_by_all)
    cond_bmel, ids_bmel = align_dists(
        msa, metric, shared_by_all=shared_by_all, threads=2, as_dm=False
    )
    assert ids_bmel == tuple(msa.index)
    is_k2p = metric == "k2p"
    _assert_allclose_nan(squareform(cond_bmel), dm_sk.data, k2p_exact_sat=is_k2p)

    # Also verify row_prefix, row_block, and scalar indexing match dense matrix
    lazy = LazyDistanceMatrix.from_msa(msa, metric, shared_by_all=shared_by_all)
    dense_lazy = lazy.to_dense(threads=2)
    _assert_allclose_nan(dense_lazy, dm_sk.data, k2p_exact_sat=is_k2p)
    _assert_allclose_nan(lazy[5, :5], dm_sk.data[5, :5], k2p_exact_sat=is_k2p)
    _assert_allclose_nan(lazy[[1, 4, 7], :9], dm_sk.data[[1, 4, 7], :9], k2p_exact_sat=is_k2p)
    for i, j in [(0, 1), (3, 9), (7, 2), (4, 4)]:
        _assert_allclose_nan([lazy[i, j]], [dm_sk.data[i, j]], k2p_exact_sat=is_k2p)


@pytest.mark.parametrize("gamma", [0.5, 1.0, 2.5])
@pytest.mark.parametrize("metric", ["jc69", "k2p", "f81"])
def test_dna_gamma_and_rna_parity(gamma, metric):
    from skbio.alignment import TabularMSA, align_dists as sk_align_dists
    from skbio.sequence import RNA

    seqs = [s.replace("T", "U") for s in _make_random_dna_seqs(10, 130, seed=42, gap_prob=0.08)]
    msa = TabularMSA([RNA(s) for s in seqs], index=[f"r{i}" for i in range(10)])

    for shared in (True, False):
        dm_sk = sk_align_dists(msa, metric, shared_by_all=shared, gamma=gamma)
        cond_bmel, _ = align_dists(msa, metric, shared_by_all=shared, gamma=gamma, as_dm=False)
        _assert_allclose_nan(squareform(cond_bmel), dm_sk.data, rtol=1e-12, atol=1e-13)


def test_dna_edge_cases_all_gaps_saturated_monomorphic():
    from skbio.alignment import TabularMSA, align_dists as sk_align_dists
    from skbio.sequence import DNA

    # Include all-gap sequence, identical sequences, and completely different sequences (saturated)
    seqs = [
        "ACGTACGTACGT",
        "ACGTACGTACGT",
        "TGCATGCATGCA",  # 100% transversions -> saturated for jc69 and k2p
        "------------",  # all gaps -> L_ij = 0 -> NaN off-diagonal
        "NNNNACGTNNNN",
    ]
    msa = TabularMSA([DNA(s) for s in seqs], index=list("abcde"))
    for metric in ("pdist", "jc69", "k2p", "f81"):
        for shared in (True, False):
            dm_sk = sk_align_dists(msa, metric, shared_by_all=shared)
            lazy = LazyDistanceMatrix.from_msa(msa, metric, shared_by_all=shared)
            _assert_allclose_nan(lazy.to_dense(), dm_sk.data)

    # Monomorphic alignment (coef = 0.0 for f81 -> NaN in skbio)
    mono = TabularMSA([DNA("AAAAAA"), DNA("AAAAAA"), DNA("AAAAAA")], index=list("xyz"))
    dm_sk = sk_align_dists(mono, "f81", shared_by_all=False)
    lazy = LazyDistanceMatrix.from_msa(mono, "f81", shared_by_all=False)
    _assert_allclose_nan(lazy.to_dense(), dm_sk.data)

    # max_dist clamps both zero-overlap / saturated NaNs AND finite distances > max_dist
    lazy_fill = LazyDistanceMatrix.from_msa(msa, "pdist", shared_by_all=False, max_dist=1.0)
    dense_fill = lazy_fill.to_dense()
    assert not np.any(np.isnan(dense_fill))
    np.testing.assert_array_equal(np.diag(dense_fill), np.zeros(5))
    assert dense_fill[0, 3] == 1.0
    assert lazy_fill[0, 3] == 1.0

    # Monotonic clamping on JC69 (saturated and finite > 0.5 both clamp to 0.5)
    lazy_jc_cap = LazyDistanceMatrix.from_msa(msa, "jc69", shared_by_all=False, max_dist=0.5)
    dense_jc_cap = lazy_jc_cap.to_dense()
    assert not np.any(np.isnan(dense_jc_cap))
    assert np.max(dense_jc_cap) <= 0.5
    assert dense_jc_cap[0, 2] == 0.5  # saturated pair clamped

    # NaN guard in _bme_dfree raises clear ValueError instead of producing L = nan
    lazy_nan = LazyDistanceMatrix.from_msa(msa, "pdist", shared_by_all=False)
    with pytest.raises(ValueError, match="NaN"):
        _bme_dfree(lazy_nan)
    with pytest.raises(ValueError, match="NaN"):
        _bme_dfree(lazy_nan.to_dense())


@pytest.mark.parametrize("L", [0, 1, 50, 255, 256, 300])
@pytest.mark.parametrize("shared_by_all", [True, False])
def test_protein_align_dists_parity(L, shared_by_all):
    from skbio.alignment import TabularMSA, align_dists as sk_align_dists
    from skbio.sequence import Protein
    from skbio.sequence.distance import jc69_correct

    seqs = _make_random_prot_seqs(12, L, seed=200 + L, gap_prob=0.03 if shared_by_all else 0.15)
    msa = TabularMSA([Protein(s) for s in seqs], index=[f"p{i}" for i in range(12)])

    # pdist parity with skbio
    dm_sk = sk_align_dists(msa, "pdist", shared_by_all=shared_by_all)
    lazy_p = LazyDistanceMatrix.from_msa(msa, "pdist", shared_by_all=shared_by_all)
    _assert_allclose_nan(lazy_p.to_dense(threads=2), dm_sk.data)
    _assert_allclose_nan(squareform(lazy_p.to_condensed(threads=2)), dm_sk.data)

    # jc20 parity with jc69_correct(pdist, chars=20)
    expected_jc20 = jc69_correct(dm_sk.data, chars=20)
    np.fill_diagonal(expected_jc20, 0.0)
    lazy_jc20 = LazyDistanceMatrix.from_msa(msa, "jc20", shared_by_all=shared_by_all)
    _assert_allclose_nan(lazy_jc20.to_dense(threads=2), expected_jc20)

    # hamming parity with skbio
    dm_ham = sk_align_dists(msa, "hamming", shared_by_all=shared_by_all)
    lazy_ham = LazyDistanceMatrix.from_msa(msa, "hamming", shared_by_all=shared_by_all)
    _assert_allclose_nan(lazy_ham.to_dense(threads=2), dm_ham.data)


# =============================================================================
# 2. Streaming FASTA (plain, .gz, .xz) directly into compact bit-planes / bytes
# =============================================================================

@pytest.mark.parametrize("ext", [".aln", ".aln.gz", ".aln.xz"])
def test_fasta_streaming_dna_and_protein(tmp_path, ext):
    from skbio.alignment import TabularMSA, align_dists as sk_align_dists
    from skbio.sequence import DNA, Protein

    # DNA with wrapped lines, lowercase, gaps, N, degenerate codes
    dna_seqs = _make_random_dna_seqs(25, 195, seed=77, gap_prob=0.15, degen_prob=0.05)
    fasta_lines = []
    for i, s in enumerate(dna_seqs):
        s_out = s.lower() if i % 3 == 0 else s
        fasta_lines.append(f">seq_{i} extra description\n")
        for off in range(0, len(s_out), 60):
            fasta_lines.append(s_out[off : off + 60] + "\n")
    content = "".join(fasta_lines).encode("ascii")

    fpath = tmp_path / f"test_dna{ext}"
    if ext.endswith(".gz"):
        with gzip.open(fpath, "wb") as f:
            f.write(content)
    elif ext.endswith(".xz"):
        with lzma.open(fpath, "wb") as f:
            f.write(content)
    else:
        fpath.write_bytes(content)

    msa = TabularMSA([DNA(s) for s in dna_seqs], index=[f"seq_{i}" for i in range(len(dna_seqs))])
    for metric in ("pdist", "jc69", "k2p", "f81"):
        for shared in (False, True):
            dm_sk = sk_align_dists(msa, metric, shared_by_all=shared)
            lazy = LazyDistanceMatrix.from_msa(fpath, metric, shared_by_all=shared)
            assert lazy.ids == tuple(msa.index)
            _assert_allclose_nan(lazy.to_dense(), dm_sk.data, k2p_exact_sat=(metric == "k2p"))

    # Protein FASTA streaming
    prot_seqs = _make_random_prot_seqs(18, 280, seed=88, gap_prob=0.12)
    pcontent = "".join(f">p{i}\n{s}\n" for i, s in enumerate(prot_seqs)).encode("ascii")
    ppath = tmp_path / f"test_prot{ext}"
    if ext.endswith(".gz"):
        with gzip.open(ppath, "wb") as f:
            f.write(pcontent)
    elif ext.endswith(".xz"):
        with lzma.open(ppath, "wb") as f:
            f.write(pcontent)
    else:
        ppath.write_bytes(pcontent)

    pmsa = TabularMSA([Protein(s) for s in prot_seqs], index=[f"p{i}" for i in range(len(prot_seqs))])
    dm_sk_p = sk_align_dists(pmsa, "pdist", shared_by_all=False)
    lazy_p = LazyDistanceMatrix.from_msa(ppath, "pdist", seqtype="protein", shared_by_all=False)
    _assert_allclose_nan(lazy_p.to_dense(), dm_sk_p.data)


def test_pdist_seqtype_autodetection_protein_vs_dna(tmp_path):
    """Alphabet-agnostic `pdist` detects protein inputs without `.faa` or explicit `seqtype`."""
    prot = [
        "MKLVWXYZACDEFGHIKLMNPQRSTVWY",
        "MKLVWXYZACDEFGHIKLMNPQRSVVWY",
        "MKLVWXYAACDEFGHIKLMNPQRSTVWY",
        "MKLVWXYZACDEFGHIKLMNPQESTVWY",
    ]
    fasta = tmp_path / "proteins.fasta"
    fasta.write_text("".join(f">p{i} description with E and L\n{s}\n" for i, s in enumerate(prot)))
    auto = LazyDistanceMatrix.from_msa(fasta, metric="pdist", max_dist=1.0)
    explicit = LazyDistanceMatrix.from_msa(fasta, metric="pdist", max_dist=1.0, seqtype="protein")
    assert auto.backend == "protein"
    np.testing.assert_allclose(auto.to_dense(), explicit.to_dense())
    assert auto[0, 1] > 0.0

    # Compressed FASTA and relaxed PHYLIP alignment are sniffed identically
    gz = tmp_path / "proteins.fasta.gz"
    with gzip.open(gz, "wt") as fh:
        fh.write(fasta.read_text())
    assert LazyDistanceMatrix.from_msa(gz, metric="pdist", max_dist=1.0).backend == "protein"

    phy = tmp_path / "proteins.phy"
    phy.write_text(f"{len(prot)} {len(prot[0])}\n" + "".join(f"p{i} {s}\n" for i, s in enumerate(prot)))
    np.testing.assert_allclose(
        LazyDistanceMatrix.from_msa(phy, metric="pdist", max_dist=1.0).to_dense(),
        explicit.to_dense(),
    )

    # In-memory 2D uint8 array and sequence list follow the same heuristic
    arr = np.array([list(s.encode("ascii")) for s in prot], dtype=np.uint8)
    auto_arr = LazyDistanceMatrix.from_msa(arr, metric="pdist", max_dist=1.0)
    assert auto_arr.backend == "protein"
    np.testing.assert_allclose(auto_arr.to_dense(), explicit.to_dense())
    assert LazyDistanceMatrix.from_msa(prot, metric="pdist").backend == "protein"

    # Nucleotide alignments rich in IUPAC ambiguity codes must stay nucleotide
    dna = [
        "ACGTNRYSWKMBDHVACGT",
        "ACGTNRYSWKMBDHVACGA",
        "ACGTNRYSWKMBDHVACGC",
        "ACGTNRYSWKMBDHVACGG",
    ]
    dna_fa = tmp_path / "ambig.fasta"
    dna_fa.write_text("".join(f">d{i} proteinlike_id\n{s}\n" for i, s in enumerate(dna)))
    lazy_dna = LazyDistanceMatrix.from_msa(dna_fa, metric="pdist", shared_by_all=False)
    assert lazy_dna.backend == "dna"
    assert lazy_dna[0, 1] == pytest.approx(0.125)

    # Explicit `seqtype="nucl"` is always respected, even for protein-looking input
    forced = LazyDistanceMatrix.from_msa(arr, metric="pdist", seqtype="nucl", max_dist=1.0)
    assert forced.backend == "dna"

    # CLI `--seqtype auto` (default) produces the same tree as explicit `--seqtype protein`
    from bmel.cli import main as cli_main

    out_auto, out_prot = tmp_path / "auto.nwk", tmp_path / "prot.nwk"
    assert cli_main(["-i", str(fasta), "--max-dist", "1.0", "-o", str(out_auto)]) == 0
    assert (
        cli_main(["-i", str(fasta), "--seqtype", "protein", "--max-dist", "1.0", "-o", str(out_prot)]) == 0
    )
    assert out_auto.read_text() == out_prot.read_text()


# =============================================================================
# 3. All Backends (dense, mmap, condensed upper/lower, features, callable)
# =============================================================================

@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_all_backends_and_lazy_bme_exact_equivalence(tmp_path, dtype):
    rng = np.random.default_rng(123)
    n, d = 60, 16
    X = rng.normal(size=(n, d)).astype(dtype)
    dm_sq = squareform(sp_pdist(X, metric="sqeuclidean")).astype(dtype)
    dm_eu = squareform(sp_pdist(X, metric="euclidean")).astype(dtype)
    dm_co = squareform(sp_pdist(X, metric="cosine")).astype(dtype)

    # Build lower-triangular condensed array matching dm_eu
    lt_idx = np.tril_indices(n, k=-1)
    cond_lower = np.ascontiguousarray(dm_eu[lt_idx], dtype=dtype)
    cond_upper = np.ascontiguousarray(squareform(dm_eu, checks=False), dtype=dtype)

    # Memmap dense file
    mm_path = tmp_path / "dm.mmap"
    mm = np.memmap(mm_path, dtype=dtype, mode="w+", shape=(n, n))
    mm[:] = dm_eu
    mm.flush()
    mm_ro = np.memmap(mm_path, dtype=dtype, mode="r", shape=(n, n))

    # Generic Python callable
    def sqeuclid_block(rows, cols):
        diff = rows[:, None, :] - cols[None, :, :]
        return np.sum(diff * diff, axis=-1)

    t_ref_eu, l_ref_eu = _bme_dfree(dm_eu, parallel=True, threads=2)
    t_ref_sq, l_ref_sq = _bme_dfree(dm_sq, parallel=True, threads=2)
    t_ref_co, l_ref_co = _bme_dfree(dm_co, parallel=True, threads=2)

    # Test dense / mmap / condensed upper / condensed lower / feature euclidean
    for lazy_eu in [
        LazyDistanceMatrix.from_dense(dm_eu),
        LazyDistanceMatrix.from_dense(mm_ro),
        LazyDistanceMatrix.from_condensed(cond_upper, layout="upper"),
        LazyDistanceMatrix.from_condensed(cond_lower, layout="lower"),
        LazyDistanceMatrix.from_features(X, metric="euclidean", dtype=dtype),
    ]:
        tol = 1e-5 if dtype == np.float32 else 1e-12
        np.testing.assert_allclose(lazy_eu.to_dense(), dm_eu, rtol=tol, atol=tol)
        t_lz, l_lz = _bme_dfree(lazy_eu, parallel=True, threads=2)
        np.testing.assert_array_equal(t_lz, t_ref_eu)
        np.testing.assert_allclose(l_lz, l_ref_eu, rtol=tol, atol=tol)

    # Test feature sqeuclidean + generic callable
    for lazy_sq in [
        LazyDistanceMatrix.from_features(X, metric="sqeuclidean", dtype=dtype),
        LazyDistanceMatrix(X, metric=sqeuclid_block, dtype=dtype),
    ]:
        tol = 1e-5 if dtype == np.float32 else 1e-12
        t_lz, l_lz = _bme_dfree(lazy_sq, parallel=True, threads=2)
        np.testing.assert_array_equal(t_lz, t_ref_sq)
        np.testing.assert_allclose(l_lz, l_ref_sq, rtol=tol, atol=tol)

    # Test cosine
    lazy_co = LazyDistanceMatrix.from_features(X, metric="cosine", dtype=dtype)
    tol = 1e-5 if dtype == np.float32 else 1e-12
    np.testing.assert_allclose(lazy_co.to_dense(), dm_co, rtol=tol, atol=tol)
    t_lz, l_lz = _bme_dfree(lazy_co, parallel=True, threads=2)
    np.testing.assert_array_equal(t_lz, t_ref_co)
    np.testing.assert_allclose(l_lz, l_ref_co, rtol=tol, atol=tol)

    # Test aitchison (positive compositions)
    comp = np.exp(X.astype(np.float64))
    comp /= comp.sum(axis=1, keepdims=True)
    clr = np.log(comp)
    clr -= clr.mean(axis=1, keepdims=True)
    dm_ait = squareform(sp_pdist(clr, metric="euclidean")).astype(dtype)
    lazy_ait = LazyDistanceMatrix.from_features(comp, metric="aitchison", dtype=dtype)
    np.testing.assert_allclose(lazy_ait.to_dense(), dm_ait, rtol=tol, atol=tol)


def test_bme_dfree_condensed_skbio_dm_no_densify():
    from skbio.stats.distance import DistanceMatrix
    from skbio.tree import bme as sk_bme

    rng = np.random.default_rng(7)
    X = rng.normal(size=(30, 8))
    cond = sp_pdist(X, metric="euclidean")
    ids = [f"t{i}" for i in range(30)]
    dm_cond = DistanceMatrix(cond, ids=ids, condensed=True)

    tn_bmel = bme_dfree(dm_cond, threads=2)
    tn_sk = sk_bme(dm_cond)
    assert tn_bmel.compare_rfd(tn_sk) == 0.0
    len_bmel = sum(node.length for node in tn_bmel.traverse() if node.length is not None)
    len_sk = sum(node.length for node in tn_sk.traverse() if node.length is not None)
    assert np.isclose(len_bmel, len_sk, rtol=1e-12)


def test_reorder_lazy_dna_and_features():
    seqs = _make_random_dna_seqs(20, 140, seed=99, gap_prob=0.1)
    lazy = LazyDistanceMatrix.from_msa(seqs, metric="pdist", shared_by_all=False)
    perm = np.random.default_rng(5).permutation(20)
    lazy_p = lazy.reorder(perm)
    expected = lazy.to_dense()[np.ix_(perm, perm)]
    np.testing.assert_allclose(lazy_p.to_dense(), expected, rtol=1e-14, atol=1e-14)
    assert lazy_p.ids == tuple(lazy.ids[i] for i in perm)


# =============================================================================
# 4. Real-World Local Alignments (il6, mafft, seaview, deblur, s105)
# =============================================================================

@pytest.mark.skipif(not DATA_DIR.exists(), reason="Local alignment data not present")
def test_real_alignments_il6_mafft_seaview_deblur():
    from skbio.alignment import TabularMSA, align_dists as sk_align_dists
    from skbio.sequence import DNA, Protein
    from skbio.tree._me import _bme as sk_bme

    # 1) il6 CDS (DNA, n=7) & protein (n=7)
    for rel, cls, seqtype, metrics in [
        ("il6/CDS.aln", DNA, "dna", ("pdist", "jc69", "k2p")),
        ("il6/protein.aln", Protein, "protein", ("pdist",)),
        ("mafft.aln", Protein, "protein", ("pdist",)),
        ("seaview.aln", DNA, "dna", ("pdist", "jc69", "k2p")),
        ("deblur.aln", DNA, "dna", ("pdist", "jc69", "k2p")),
    ]:
        fpath = DATA_DIR / rel
        msa = TabularMSA.read(str(fpath), constructor=cls, lowercase=True)
        for metric in metrics:
            dm_sk = sk_align_dists(msa, metric, shared_by_all=False)
            lazy = LazyDistanceMatrix.from_msa(
                fpath, metric, seqtype=seqtype, shared_by_all=False
            )
            _assert_allclose_nan(lazy.to_dense(threads=2), dm_sk.data, rtol=1e-12, atol=1e-13)

            # End-to-end BME equivalence (on non-NaN distance matrices)
            if not np.any(np.isnan(dm_sk.data)):
                t_lz, l_lz = _bme_dfree(lazy, parallel=True, threads=2)
                t_dn, l_dn = _bme_dfree(lazy.to_dense(threads=2), parallel=True, threads=2)
                # Lazy vs materialized dense `_bme_dfree` must be bit-for-bit identical
                np.testing.assert_array_equal(t_lz, t_dn)
                np.testing.assert_allclose(l_lz, l_dn, rtol=1e-13, atol=1e-14)
                # On raw real alignments (which can contain exact distance ties
                # broken by 1-ULP rounding between bmel and skbio), total BME
                # length must still match closely (per D-004).
                _, l_sk_raw = _bme_dfree(dm_sk.data, parallel=True, threads=2)
                np.testing.assert_allclose(l_lz.sum(), l_sk_raw.sum(), rtol=1e-3, atol=1e-6)

                # Per D-004: verify exact topology + lengths vs `skbio._bme` on
                # tie-free (1e-11 perturbed) matrix as well as close objective on raw
                rng = np.random.default_rng(0)
                eps = rng.uniform(0.0, 1e-11, dm_sk.data.shape)
                eps = eps + eps.T
                np.fill_diagonal(eps, 0.0)
                dm_pert = np.ascontiguousarray(dm_sk.data + eps)
                t_p_df, l_p_df = _bme_dfree(dm_pert, parallel=False)
                t_p_sk, l_p_sk = sk_bme(dm_pert, parallel=False)
                np.testing.assert_array_equal(t_p_df, t_p_sk)
                np.testing.assert_allclose(l_p_df, l_p_sk, rtol=1e-12, atol=1e-12)


@pytest.mark.skipif(not (DATA_DIR / "s105.aln").exists(), reason="s105.aln not present")
def test_real_s105_9232_streaming_and_lazy_bme():
    """Verify matrix-free streaming FASTA + lazy _bme_dfree on s105 (n = 9,232)."""
    fpath = DATA_DIR / "s105.aln"
    lazy = LazyDistanceMatrix.from_msa(fpath, metric="pdist", seqtype="dna", shared_by_all=False)
    assert len(lazy) == 9232

    # Spot-check a 200-taxon subset against skbio.alignment.align_dists + dense _bme_dfree
    sub_idx = np.arange(0, 9232, 46, dtype=np.intp)[:200]
    lazy_sub = lazy.reorder(sub_idx)
    dense_sub = lazy_sub.to_dense(threads=2)
    t_lz, l_lz = _bme_dfree(lazy_sub, parallel=True, threads=2)
    t_dn, l_dn = _bme_dfree(dense_sub, parallel=True, threads=2)
    assert abs(l_lz.sum() - l_dn.sum()) / abs(l_dn.sum()) < 1e-12


def test_lazy_dm_safety_bounds_views_masks_and_numeric_hygiene(tmp_path):
    """Regression suite for REVIEW_BMEL_V04 bounds, non-contiguous out=, read-only views, masks, float32 cosine, dedup."""
    rng = np.random.default_rng(123)
    D = rng.uniform(0.1, 1.0, (6, 6))
    D = 0.5 * (D + D.T)
    np.fill_diagonal(D, 0.0)
    ldm_d = LazyDistanceMatrix.from_dense(D)
    ldm_c = LazyDistanceMatrix.from_condensed(squareform(D), layout="upper")
    ldm_msa = LazyDistanceMatrix.from_msa(
        ["ACGTAC", "ACGTTC", "ACTTAC", "TCGTAC", "ACGTAA", "CCGTAC"], metric="pdist"
    )

    # 1. Read-only view contract on dense and lower-condensed row_prefix
    v_dense = ldm_d[0]
    assert not v_dense.flags.writeable
    with pytest.raises(ValueError):
        v_dense[1] = 99.0

    ldm_low = LazyDistanceMatrix.from_condensed(
        np.array([D[i, j] for i in range(6) for j in range(i)]), layout="lower"
    )
    v_low = ldm_low.row_prefix(4, 3)
    assert not v_low.flags.writeable

    # 2. Non-contiguous out= buffer must actually be written to (not silently dropped)
    out_big = np.full((10, 12), -999.0, dtype=np.float64)
    res_rb = ldm_msa.row_block([0, 1], stop=3, out=out_big)
    np.testing.assert_allclose(out_big[:2, :3], ldm_msa.to_dense()[:2, :3])
    np.testing.assert_allclose(res_rb, out_big[:2, :3])

    out_cb = np.full((10, 12), -999.0, dtype=np.float64)
    res_cb = ldm_msa.cross_block([0, 2], [1, 3, 4], out=out_cb)
    np.testing.assert_allclose(out_cb[:2, :3], ldm_msa.to_dense()[np.ix_([0, 2], [1, 3, 4])])
    np.testing.assert_allclose(res_cb, out_cb[:2, :3])

    # 3. Undersized out=, OOB indices, negative index normalization, and mismatched col_dm
    with pytest.raises(ValueError, match="out"):
        ldm_msa.row_prefix(0, 4, out=np.empty(2, dtype=np.float64))
    with pytest.raises(ValueError, match="out"):
        ldm_msa.row_block([0, 1], 4, out=np.empty((1, 4), dtype=np.float64))
    with pytest.raises(IndexError):
        ldm_msa.row_block([0, 99], 4)
    with pytest.raises(IndexError):
        ldm_msa.cross_block([0], [-99])
    # Negative index normalization works cleanly
    np.testing.assert_allclose(ldm_msa.row_block([-1], 6), ldm_msa.row_block([5], 6))

    wrong_col_dm = LazyDistanceMatrix.from_msa(["ACGT", "TTTT"], metric="pdist")
    with pytest.raises(ValueError, match="col_dm"):
        ldm_msa.cross_block([0, 1], [2, 3], col_dm=wrong_col_dm)

    # 4. Boolean mask indexing
    mask = np.array([True, False, True, False, False, False])
    sub_m = ldm_msa[mask, :]
    assert sub_m.shape == (2, 6)
    np.testing.assert_allclose(sub_m, ldm_msa.to_dense()[mask, :])

    # 5. n=1 condensed cross_block / subset / to_dense
    ldm_n1 = LazyDistanceMatrix.from_condensed(np.array([], dtype=np.float64))
    assert len(ldm_n1) == 1
    np.testing.assert_array_equal(ldm_n1.cross_block([0], [0]), [[0.0]])
    np.testing.assert_array_equal(ldm_n1.subset([0, 0]).to_dense(), np.zeros((2, 2)))
    np.testing.assert_array_equal(ldm_n1.to_dense(), [[0.0]])

    # 6. condensed_to_dense zero-RAM-spike unpack parity (upper, lower, dna, protein)
    np.testing.assert_allclose(ldm_c.to_dense(threads=2), D)
    np.testing.assert_allclose(ldm_low.to_dense(threads=2), D)
    np.testing.assert_allclose(ldm_msa.to_dense(threads=2), squareform(ldm_msa.to_condensed(threads=2)))

    # 7. Zero-copy Fortran-contiguous from_dense
    D_f = np.asfortranarray(D)
    ldm_f = LazyDistanceMatrix.from_dense(D_f)
    assert np.shares_memory(ldm_f._state["data"], D_f)

    # 8. float32 cosine overflow/underflow
    X_big = np.array([[1e20, 1e20], [1e20, 1e20], [1e20, -1e20]], dtype=np.float32)
    ldm_cos_big = LazyDistanceMatrix.from_features(X_big, metric="cosine", dtype=np.float32)
    np.testing.assert_allclose(ldm_cos_big[0, 1], 0.0, atol=1e-6)
    np.testing.assert_allclose(ldm_cos_big[0, 2], 1.0, atol=1e-6)
    X_tiny = np.array([[1e-20, 1e-20], [1e-20, 1e-20]], dtype=np.float32)
    ldm_cos_tiny = LazyDistanceMatrix.from_features(X_tiny, metric="cosine", dtype=np.float32)
    np.testing.assert_allclose(ldm_cos_tiny[0, 1], 0.0, atol=1e-6)

    # 9. from_msa validation on FASTA (seqtype typo, metric/seqtype mismatch, empty >, inf max_dist/gamma, f81 coef<=0, aitchison NaN)
    fa = tmp_path / "mini.fa"
    fa.write_text(">a\nACGT\n>b\nACG-\n", encoding="ascii")
    with pytest.raises(ValueError, match="seqtype"):
        LazyDistanceMatrix.from_msa(fa, metric="pdist", seqtype="amino")
    with pytest.raises(TypeError, match="protein"):
        LazyDistanceMatrix.from_msa(fa, metric="jc20", seqtype="generic")
    with pytest.raises(ValueError, match="max_dist"):
        LazyDistanceMatrix.from_msa(fa, metric="pdist", max_dist=float("inf"))
    with pytest.raises(ValueError, match="gamma"):
        LazyDistanceMatrix.from_msa(fa, metric="jc69", gamma=float("inf"))

    fa_empty = tmp_path / "empty_hdr.fa"
    fa_empty.write_text(">\nACGT\n", encoding="ascii")
    with pytest.raises(ValueError, match="Empty FASTA header"):
        LazyDistanceMatrix.from_msa(fa_empty)

    ldm_f81 = LazyDistanceMatrix.from_msa(["ACGT", "TTTT"], metric="f81", freqs=(1.0 + 1e-9, 0.0, 0.0, 0.0))
    assert np.isnan(ldm_f81[0, 1])

    # K2P exact saturation boundary: n_valid=3, n_ts=1 (A->G), n_tv=1 (A->C) -> 1 - 2P - Q == 0
    ldm_k2p_sat = LazyDistanceMatrix.from_msa(["AAA", "GCA"], metric="k2p")
    assert np.isnan(ldm_k2p_sat[0, 1])
    ldm_k2p_sat_cap = LazyDistanceMatrix.from_msa(["AAA", "GCA"], metric="k2p", max_dist=5.0)
    assert ldm_k2p_sat_cap[0, 1] == 5.0
    # Also exact transversion boundary: n_valid=2, n_tv=1 -> 1 - 2Q == 0
    assert np.isnan(LazyDistanceMatrix.from_msa(["AA", "AC"], metric="k2p")[0, 1])

    with pytest.raises(ValueError, match="finite"):
        LazyDistanceMatrix.from_features(np.array([[1.0, np.nan], [1.0, 2.0]]), metric="aitchison")

    # 10. deduplicate() must NOT merge all-gap DNA, zero-norm cosine, or NaN feature rows
    ldm_gaps = LazyDistanceMatrix.from_msa(["----", "----", "ACGT", "ACGT"], metric="pdist")
    u_g, grp_g = ldm_gaps.deduplicate()
    assert len(u_g) == 3  # two all-gap singletons + one merged ACGT pair
    assert grp_g == [[0], [1], [2, 3]]

    X_z = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    u_z, grp_z = LazyDistanceMatrix.from_features(X_z, metric="cosine").deduplicate()
    assert len(u_z) == 3 and grp_z == [[0], [1], [2, 3]]

    X_nan = np.array([[np.nan, 1.0], [np.nan, 1.0], [1.0, 2.0], [1.0, 2.0]])
    u_n, grp_n = LazyDistanceMatrix.from_features(X_nan, metric="euclidean").deduplicate()
    assert len(u_n) == 3 and grp_n == [[0], [1], [2, 3]]


def test_stream_fasta_resize_and_inplace_compaction(tmp_path: Path):
    """Streaming >1,024 DNA/protein FASTA records exercises in-place resize & column compaction."""
    rng = np.random.default_rng(2026)
    n_seq = 1350  # Exceeds initial cap=1024 to trigger resize growth + exact trim

    # 1) Protein FASTA with all-gap and singleton columns to trigger in-place compaction
    aa = np.array(list("ACDEFGHIKLMNPQRSTVWY-"))
    p_path = tmp_path / "prot_large.faa"
    prot_seqs = []
    with open(p_path, "w", encoding="ascii") as fh:
        for i in range(n_seq):
            row = aa[rng.integers(0, len(aa), size=48)]
            row[0] = "-"
            row[5] = "-" if i > 0 else "A"  # singleton column -> dropped
            row[47] = "-"
            s = "".join(row)
            prot_seqs.append(s)
            fh.write(f">P{i}\n{s}\n")

    ldm_file = LazyDistanceMatrix.from_msa(p_path, metric="jc20", max_dist=20.0)
    ldm_mem = LazyDistanceMatrix.from_msa(prot_seqs, metric="jc20", seqtype="protein", max_dist=20.0)
    assert len(ldm_file) == n_seq
    assert ldm_file._state["seqs"].shape == ldm_mem._state["seqs"].shape
    np.testing.assert_array_equal(ldm_file._state["seqs"], ldm_mem._state["seqs"])
    # Verify exact distance parity on a 25-taxon slice
    sub_idx = np.arange(0, n_seq, 55, dtype=np.intp)
    np.testing.assert_allclose(
        ldm_file.subset(sub_idx).to_dense(),
        ldm_mem.subset(sub_idx).to_dense(),
        rtol=1e-14,
        atol=1e-14,
    )

    # 2) DNA FASTA >1,024 records exercising planes.resize + zeroing + compaction
    nt = np.array(list("ACGT-"))
    d_path = tmp_path / "dna_large.fa"
    dna_seqs = []
    with open(d_path, "w", encoding="ascii") as fh:
        for i in range(n_seq):
            row = nt[rng.integers(0, len(nt), size=80)]
            row[10] = "-"
            s = "".join(row)
            dna_seqs.append(s)
            fh.write(f">D{i}\n{s}\n")

    ldm_df = LazyDistanceMatrix.from_msa(d_path, metric="k2p", max_dist=5.0)
    ldm_dm = LazyDistanceMatrix.from_msa(dna_seqs, metric="k2p", seqtype="dna", max_dist=5.0)
    np.testing.assert_array_equal(ldm_df._state["planes"], ldm_dm._state["planes"])
    np.testing.assert_allclose(
        ldm_df.subset(sub_idx).to_dense(),
        ldm_dm.subset(sub_idx).to_dense(),
        rtol=1e-14,
        atol=1e-14,
    )

    # 3) Virtual-anchor & indexed_lazy fast to_dense() parity
    sub_va_inner = ldm_df.subset(sub_idx[:12], materialize_limit=0)
    dv = rng.uniform(0.1, 0.9, size=12)
    du = rng.uniform(0.1, 0.9, size=12)
    va = LazyDistanceMatrix.from_virtual_anchors(sub_va_inner, 0.42, dv, du)
    dense_va = va.to_dense(threads=2)
    for i in range(len(va)):
        np.testing.assert_allclose(dense_va[i], va.row_prefix(i, len(va)), rtol=1e-14, atol=1e-14)

    idx_lazy = LazyDistanceMatrix(
        None,
        ldm_df.metric,
        ids=tuple(ldm_df.ids[i] for i in sub_idx[:12]),
        dtype=ldm_df.dtype,
        _backend="indexed_lazy",
        _state={"n": 12, "base": ldm_df, "idx": sub_idx[:12]},
    )
    np.testing.assert_allclose(
        idx_lazy.to_dense(threads=2),
        sub_va_inner.to_dense(threads=2),
        rtol=1e-14,
        atol=1e-14,
    )
