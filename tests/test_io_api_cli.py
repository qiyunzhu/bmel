"""Standalone tests for native I/O (Newick, PHYLIP DM, PHYLIP MSA), Tree, unified API, and CLI.

Runs cleanly with ZERO dependency on `scikit-bio` (with optional interop checks
skipped automatically when `scikit-bio` is not installed).
"""

from __future__ import annotations

import gzip
import lzma
from pathlib import Path

import numpy as np
import pytest

import bmel
from bmel import (
    LazyDistanceMatrix,
    Tree,
    align_dists,
    bme,
    detect_input_format,
    nni,
    read_newick,
    read_phylip_dm,
    read_phylip_msa,
    spr,
    write_newick,
    write_phylip_dm,
)
from bmel.cli import main as cli_main

try:
    import skbio
    HAS_SKBIO = True
except ImportError:
    HAS_SKBIO = False


def _make_yule_dm(m: int, seed: int = 42, noise: float = 0.08) -> tuple[np.ndarray, tuple[str, ...]]:
    rng = np.random.default_rng(seed)
    adj = {0: [(1, 0.15)], 1: [(0, 0.15)]}
    leaves = [0, 1]
    nxt = 2
    while len(leaves) < m:
        leaf = leaves[int(rng.integers(0, len(leaves)))]
        nbr, w = adj[leaf][0]
        w1 = w * rng.uniform(0.25, 0.75)
        w2 = w - w1
        w3 = rng.uniform(0.05, 0.25)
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
    ids = tuple(f"taxon_{i:02d}" for i in range(m))
    return dm, ids


# ---------------------------------------------------------------------------
# 1. Newick round-trip & optional skbio TreeNode parity
# ---------------------------------------------------------------------------


def test_newick_roundtrip_and_rooted_unrooted(tmp_path: Path):
    dm, ids = _make_yule_dm(25, seed=7)
    tr = bme((dm, ids), neg_as_zero=False)
    nwk = tr.to_newick(neg_as_zero=False)
    assert nwk.endswith(";")

    # Round-trip from string and file
    tr2 = Tree.from_newick(nwk, ids=ids)
    np.testing.assert_allclose(tr2.total_length, tr.total_length, rtol=1e-8)

    p = tmp_path / "tree.nwk"
    tr.write(p, neg_as_zero=False)
    tr3 = Tree.from_newick(p, ids=ids)
    np.testing.assert_allclose(tr3.total_length, tr.total_length, rtol=1e-8)

    # Rooted tree with branch lengths, comments, and quoted names
    rooted_nwk = "((('sp a':1.0,sp_b:2.0)[95]:3.0,sp_c:4.0):5.0,(sp_d:6.0,sp_e:7.0):8.0);"
    topo, parsed_ids, lens = read_newick(rooted_nwk)
    assert parsed_ids == ("sp a", "sp_b", "sp_c", "sp_d", "sp_e")
    np.testing.assert_allclose(lens.sum(), 36.0, rtol=1e-12)

    # Re-root at a different taxon ordering
    alt_ids = ("sp_d", "sp_c", "sp a", "sp_b", "sp_e")
    topo2, parsed2, lens2 = read_newick(rooted_nwk, ids=alt_ids)
    assert parsed2 == alt_ids
    np.testing.assert_allclose(lens2.sum(), 36.0, rtol=1e-12)


@pytest.mark.skipif(not HAS_SKBIO, reason="scikit-bio not installed")
def test_skbio_treenode_interop():
    from skbio import DistanceMatrix

    dm, ids = _make_yule_dm(20, seed=19)
    dm_obj = DistanceMatrix(dm, ids=ids)
    tr = bme(dm_obj)
    tn = tr.to_skbio()
    assert tn.count(tips=True) == 20

    # Round-trip skbio.TreeNode -> bmel.nni / bmel.spr -> bmel.Tree
    tr_nni = nni(tn, dm_obj)
    tr_spr = spr(tn, dm_obj)
    assert tr_spr.total_length <= tr_nni.total_length + 1e-9
    assert tr_nni.to_skbio().compare_rfd(Tree.from_skbio(tn, ids=ids).to_skbio()) >= 0


# ---------------------------------------------------------------------------
# 2. PHYLIP alignment (single-line, sequential, interleaved, compressed)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("style", ["single", "sequential", "interleaved", "strict10", "gz"])
def test_phylip_alignment_reader_and_lazy_dm(tmp_path: Path, style: str):
    seqs = [
        ("seq_01", "ACGTACGTACGT--AACCGGTTACGTACGT"),
        ("seq_02", "ACGTTCGTACGT--AACCGGATACGTACGA"),
        ("seq_03", "TCGTACGAACGTNNTTCCGGTTACGTCCGT"),
        ("seq_04", "ACGTACGTACGTAACCGGTTAAACGTACGT"),
        ("seq_05", "GGGTACGTACGT--AACCGGTTACGTAGGG"),
    ]
    n_seqs = len(seqs)
    n_sites = len(seqs[0][1])

    # Write FASTA reference
    fa_path = tmp_path / "ref.fa"
    fa_path.write_text("".join(f">{k}\n{s}\n" for k, s in seqs), encoding="ascii")

    # Write PHYLIP alignment variant
    if style == "single":
        body = f" {n_seqs} {n_sites}\n" + "".join(f"{k}  {s}\n" for k, s in seqs)
        phy_path = tmp_path / "aln.phy"
        phy_path.write_text(body, encoding="ascii")
    elif style == "sequential":
        lines = [f"{n_seqs} {n_sites}\n"]
        for k, s in seqs:
            lines.append(f"{k}  {s[:10]}\n")
            lines.append(f"  {s[10:20]}\n")
            lines.append(f"  {s[20:]}\n")
        phy_path = tmp_path / "aln_seq.phy"
        phy_path.write_text("".join(lines), encoding="ascii")
    elif style == "interleaved":
        lines = [f" {n_seqs} {n_sites}\n"]
        for k, s in seqs:
            lines.append(f"{k:<10s} {s[:5]} {s[5:10]}\n")
        lines.append("\n")
        for _, s in seqs:
            lines.append(f"           {s[10:15]} {s[15:20]}\n")
        lines.append("\n")
        for _, s in seqs:
            lines.append(f"           {s[20:25]} {s[25:]}\n")
        phy_path = tmp_path / "aln_int.phy"
        phy_path.write_text("".join(lines), encoding="ascii")
    elif style == "strict10":
        # 10-char ID with no trailing space before sequence
        seqs10 = [(f"tax_{i:06d}", s) for i, (_, s) in enumerate(seqs)]
        lines = [f"{n_seqs} {n_sites}\n"] + [f"{k}{s}\n" for k, s in seqs10]
        phy_path = tmp_path / "aln_s10.phy"
        phy_path.write_text("".join(lines), encoding="ascii")
    elif style == "gz":
        body = f"{n_seqs} {n_sites}\n" + "".join(f"{k}\t{s}\n" for k, s in seqs)
        phy_path = tmp_path / "aln.phy.gz"
        with gzip.open(phy_path, "wt", encoding="ascii") as fh:
            fh.write(body)

    assert detect_input_format(phy_path) == "phylip-aln"
    ids_p, arr_p = read_phylip_msa(phy_path)
    assert arr_p.shape == (n_seqs, n_sites)

    cond_fa, _ = align_dists(fa_path, metric="jc69", shared_by_all=False, as_dm=False)
    cond_phy, _ = align_dists(phy_path, metric="jc69", shared_by_all=False, as_dm=False)
    np.testing.assert_allclose(cond_phy, cond_fa, rtol=1e-14, atol=1e-14)

    # Full matrix-free BME from PHYLIP alignment
    ldm_phy = LazyDistanceMatrix.from_msa(phy_path, metric="pdist", max_dist=1.0)
    tr_phy = bme(ldm_phy)
    tr_fa = bme(LazyDistanceMatrix.from_msa(fa_path, metric="pdist", max_dist=1.0))
    np.testing.assert_allclose(tr_phy.total_length, tr_fa.total_length, rtol=1e-13)


# ---------------------------------------------------------------------------
# 3. Unified standalone Python API (`bme`, `bnni`, `bspr`)
# ---------------------------------------------------------------------------


def test_unified_python_api_standalone(tmp_path: Path):
    dm, ids = _make_yule_dm(30, seed=101, noise=0.12)
    phy = tmp_path / "mat.phy"
    write_phylip_dm(dm, ids, path=phy, layout="lower")
    assert detect_input_format(phy) == "phylip-dm"

    dm_back, ids_back = read_phylip_dm(phy)
    assert ids_back == ids
    np.testing.assert_allclose(dm_back, dm, rtol=1e-7)

    # Exact BME vs Radius-10 BME from PHYLIP file
    t_ex = bme(phy, threads=2)
    t_r10 = bme(phy, radius=10, threads=2)
    assert isinstance(t_ex, Tree) and isinstance(t_r10, Tree)
    assert t_ex.n_taxa == 30

    # NNI + SPR (exact and batched, unbounded and radius-bounded)
    t_nni, st_n = nni(t_ex, (dm, ids), batch=False, return_stats=True, threads=2)
    t_spr, st_s = spr(t_nni, (dm, ids), batch=True, max_dist=8, return_stats=True, threads=2)
    assert t_nni.total_length <= t_ex.total_length + 1e-12
    assert t_spr.total_length <= t_nni.total_length + 1e-12


# ---------------------------------------------------------------------------
# 4. Standalone Linux CLI (`bmel.cli.main`)
# ---------------------------------------------------------------------------


def test_cli_end_to_end(tmp_path: Path, capsys):
    # A. Build + refine from PHYLIP distance matrix (.phy.gz)
    dm, ids = _make_yule_dm(24, seed=202, noise=0.14)
    phy_plain = tmp_path / "dists.phy"
    write_phylip_dm(dm, ids, path=phy_plain, layout="lower")
    phy_gz = tmp_path / "dists.phy.gz"
    with gzip.open(phy_gz, "wb") as fh:
        fh.write(phy_plain.read_bytes())

    out_bme = tmp_path / "bme.nwk"
    rc = cli_main(["-i", str(phy_gz), "-o", str(out_bme), "--threads", "2", "-v"])
    assert rc == 0
    tr_bme = Tree.from_newick(out_bme, ids=ids)
    assert tr_bme.n_taxa == 24

    # Streaming Radius-R BME directly from .phy.gz
    out_rr = tmp_path / "rr.nwk"
    rc = cli_main(["-i", str(phy_gz), "-o", str(out_rr), "--radius", "10", "--threads", "2"])
    assert rc == 0
    assert Tree.from_newick(out_rr, ids=ids).n_taxa == 24

    # Refine existing Newick tree with --nni --spr --batch
    out_ref = tmp_path / "refined.nwk"
    rc = cli_main([
        "-i", str(phy_gz), "-t", str(out_bme), "-o", str(out_ref),
        "--nni", "--spr", "--spr-radius", "6", "--batch", "--threads", "2",
    ])
    assert rc == 0
    tr_ref = Tree.from_newick(out_ref, ids=ids)
    assert tr_ref.total_length <= tr_bme.total_length + 1e-9

    # B. Build from FASTA alignment + stdout output (`-o -`) + `--dist-only`
    rng = np.random.default_rng(303)
    bases = np.array(list("ACGT"))
    aln_fa = tmp_path / "msa.fa.xz"
    lines = []
    for i in range(12):
        seq = "".join(bases[rng.integers(0, 4, size=120)])
        lines.append(f">s{i}\n{seq}\n")
    with lzma.open(aln_fa, "wt", encoding="ascii") as fh:
        fh.write("".join(lines))

    capsys.readouterr()
    rc = cli_main([
        "-i", str(aln_fa), "-o", "-", "--metric", "k2p", "--max-dist", "5.0",
        "--nni", "--spr", "--batch", "--materialize-dm", "--threads", "2",
    ])
    assert rc == 0
    stdout_nwk = capsys.readouterr().out.strip()
    assert stdout_nwk.endswith(";")
    assert Tree.from_newick(stdout_nwk).n_taxa == 12

    out_dm = tmp_path / "out.phy"
    rc = cli_main(["-i", str(aln_fa), "-o", str(out_dm), "--metric", "pdist", "--dist-only"])
    assert rc == 0
    dm_out, ids_out = read_phylip_dm(out_dm)
    assert dm_out.shape == (12, 12)
    assert len(ids_out) == 12


def test_nan_guards_in_nni_and_spr():
    dm, ids = _make_yule_dm(10, seed=55)
    tr = bme((dm, ids))
    dm_nan = dm.copy()
    dm_nan[2, 5] = dm_nan[5, 2] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        nni(tr, (dm_nan, ids))
    with pytest.raises(ValueError, match="NaN"):
        spr(tr, (dm_nan, ids))

