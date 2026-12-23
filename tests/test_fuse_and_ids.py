"""Regression tests for fuse(max_rounds=...) and duplicate taxon/sequence ID validation."""

from __future__ import annotations

import numpy as np
import pytest

from bmel import LazyDistanceMatrix, Tree, fuse, read_newick


def _patristic_dm(nwk: str, ids: tuple[str, ...]) -> np.ndarray:
    """Compute the additive pairwise distance matrix of a Newick tree (no skbio needed)."""
    topo, out_ids, lens = read_newick(nwk, ids=ids)
    m = len(out_ids)
    n = len(topo)
    # Row 0 represents taxon 0 and sits at the root junction; model an explicit
    # junction node `n` so taxon 0's pendant branch (lens[0]) is included.
    junction = n
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n + 1)]
    taxon_node = {0: 0}
    taxon_node.update({int(topo[u, 1]): u for u in range(1, n) if topo[u, 0] == 0})
    for u in range(1, n):
        p = int(topo[u, 2])
        w = float(lens[u])
        if p == 0:
            p = junction
        adj[u].append((p, w))
        adj[p].append((u, w))
    adj[0].append((junction, float(lens[0])))
    adj[junction].append((0, float(lens[0])))
    dm = np.zeros((m, m), dtype=np.float64)
    for i in range(m):
        dist = {taxon_node[i]: 0.0}
        stk = [taxon_node[i]]
        while stk:
            u = stk.pop()
            for v, w in adj[u]:
                if v not in dist:
                    dist[v] = dist[u] + w
                    stk.append(v)
        for j in range(i + 1, m):
            dm[i, j] = dm[j, i] = dist[taxon_node[j]]
    return dm


def _composite_fuse_case():
    """Two candidate trees, each optimal on one clade and scrambled on the other."""
    ids = tuple(f"t{i}" for i in range(9))
    true_nwk = (
        "((((t1:0.1,t2:0.1):0.4,(t3:0.1,t4:0.1):0.4):0.5,"
        "((t5:0.1,t6:0.1):0.4,(t7:0.1,t8:0.1):0.4):0.5):0.3,t0:0.2);"
    )
    t1 = Tree.from_newick(
        "((((t1:0.1,t2:0.1):0.4,(t3:0.1,t4:0.1):0.4):0.5,"
        "((t5:0.1,t7:0.1):0.4,(t6:0.1,t8:0.1):0.4):0.5):0.3,t0:0.2);",
        ids=ids,
    )
    t2 = Tree.from_newick(
        "((((t1:0.1,t3:0.1):0.4,(t2:0.1,t4:0.1):0.4):0.5,"
        "((t5:0.1,t6:0.1):0.4,(t7:0.1,t8:0.1):0.4):0.5):0.3,t0:0.2);",
        ids=ids,
    )
    return _patristic_dm(true_nwk, ids), ids, t1, t2


def test_fuse_max_rounds_zero_returns_best_input_unchanged():
    dm, ids, t1, t2 = _composite_fuse_case()
    fused0, st0 = fuse([t1, t2], (dm, ids), max_rounds=0, return_stats=True, neg_as_zero=False)
    assert st0["n_rounds"] == 0
    assert st0["n_swaps"] == 0
    assert st0["final_L"] == pytest.approx(st0["init_best_L"], rel=1e-12)
    assert fused0.total_length == pytest.approx(st0["init_best_L"], rel=1e-12)
    # The returned topology is one of the (tied) best input trees; lengths are
    # recomputed exact balanced lengths.
    from bmel._api import _coerce_tree_input

    assert any(np.array_equal(fused0.topology, _coerce_tree_input(t, ids)) for t in (t1, t2))

    # With one allowed round the composite optimum is recovered (strictly shorter).
    fused1, st1 = fuse([t1, t2], (dm, ids), max_rounds=1, return_stats=True, neg_as_zero=False)
    assert st1["n_rounds"] == 1
    assert st1["n_swaps"] >= 1
    assert st1["final_L"] < st0["init_best_L"] - 1e-6
    assert fused1.total_length == pytest.approx(st1["final_L"], rel=1e-12)


def test_fuse_max_rounds_rejects_negative_and_bool():
    dm, ids, t1, t2 = _composite_fuse_case()
    with pytest.raises(ValueError, match="max_rounds"):
        fuse([t1, t2], (dm, ids), max_rounds=-1)
    with pytest.raises(TypeError, match="max_rounds"):
        fuse([t1, t2], (dm, ids), max_rounds=True)


def test_tree_rejects_duplicate_taxon_ids():
    _dm, ids, *_trees = _composite_fuse_case()
    t1 = _trees[0]
    bad_ids = ("a", "a", *ids[2:])
    with pytest.raises(ValueError, match="duplicate"):
        Tree(t1.topology.copy(), bad_ids)
    # Normal construction is unaffected.
    assert Tree(t1.topology.copy(), ids).n_taxa == len(ids)


def test_msa_readers_reject_duplicate_sequence_ids(tmp_path):
    fasta = tmp_path / "dup.fa"
    fasta.write_text(">a\nACGTACGT\n>a\nACGTACGA\n>b\nACGTACGC\n>c\nACGTACGG\n")
    for metric in ("pdist", "jc69"):
        with pytest.raises(ValueError, match="Duplicate sequence/taxon ID 'a'"):
            LazyDistanceMatrix.from_msa(fasta, metric=metric, max_dist=1.0)

    phy = tmp_path / "dup.phy"
    phy.write_text("4 8\na ACGTACGT\na ACGTACGA\nb ACGTACGC\nc ACGTACGG\n")
    with pytest.raises(ValueError, match="Duplicate sequence/taxon ID 'a'"):
        LazyDistanceMatrix.from_msa(phy, metric="pdist", max_dist=1.0)

    # Explicit duplicate IDs for in-memory sources / files are rejected as well
    with pytest.raises(ValueError, match="Duplicate sequence/taxon ID 'x'"):
        LazyDistanceMatrix.from_msa(
            ["ACGTACGT", "ACGTACGA", "ACGTACGC"], metric="pdist", ids=["x", "x", "y"], max_dist=1.0
        )
    with pytest.raises(ValueError, match="Duplicate sequence/taxon ID 'a'"):
        LazyDistanceMatrix.from_msa(fasta, metric="pdist", ids=["a", "a", "c", "d"], max_dist=1.0)

    # Subsetting a provider with repeated indices remains supported (explicit duplicate rows)
    ldm = LazyDistanceMatrix.from_features(np.arange(12, dtype=np.float64).reshape(4, 3))
    assert ldm.subset([0, 0]).ids == ("0", "0")
