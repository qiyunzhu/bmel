"""Regression tests for I/O robustness and API polish (BOM, Newick paths, PHYLIP counts, row indexing)."""

from __future__ import annotations

import gzip

import numpy as np
import pytest

from bmel import LazyDistanceMatrix, bme, read_newick, read_phylip_dm, write_phylip_dm
from bmel._io import detect_input_format


def _random_dm(m: int = 5, seed: int = 0) -> tuple[np.ndarray, list[str]]:
    rng = np.random.default_rng(seed)
    a = rng.uniform(0.1, 1.0, size=(m, m))
    dm = 0.5 * (a + a.T)
    np.fill_diagonal(dm, 0.0)
    return np.ascontiguousarray(dm), [f"t{i}" for i in range(m)]


def test_utf8_bom_fasta_and_phylip_dm(tmp_path):
    fa = tmp_path / "bom.fa"
    content = b">a\nACGTACGT\n>b\nACGTACGA\n>c\nACGTACGC\n>d\nACGTACGG\n"
    fa.write_bytes(b"\xef\xbb\xbf" + content)
    assert detect_input_format(fa) == "fasta"
    ldm = LazyDistanceMatrix.from_msa(fa, metric="pdist")
    assert ldm.ids == ("a", "b", "c", "d")
    assert ldm[0, 1] == pytest.approx(0.125)

    fagz = tmp_path / "bom.fa.gz"
    with gzip.open(fagz, "wb") as fh:
        fh.write(b"\xef\xbb\xbf" + content)
    assert LazyDistanceMatrix.from_msa(fagz, metric="pdist").ids == ("a", "b", "c", "d")

    dm, ids = _random_dm()
    phy = tmp_path / "bom.phy"
    phy.write_bytes(b"\xef\xbb\xbf" + write_phylip_dm(dm, ids).encode("utf-8"))
    dm2, ids2 = read_phylip_dm(phy)
    assert ids2 == tuple(ids)
    np.testing.assert_allclose(dm2, dm)


def test_newick_path_with_special_characters_and_trailing_garbage(tmp_path):
    # A legitimate file path containing '(' or ';' must not be parsed as Newick text.
    p = tmp_path / "tree(1);v2.nwk"
    p.write_text("((a:1,b:2):1,c:3,d:4);")
    topo, ids, lens = read_newick(p)
    assert ids == ("a", "b", "c", "d")
    assert topo.shape == (5, 4)
    assert lens.sum() == pytest.approx(11.0)

    # Inline Newick still works, including trailing whitespace and comments.
    assert read_newick("((a:1,b:2):1,c:3,d:4);")[1] == ("a", "b", "c", "d")
    assert read_newick("((a,b),c);  \n")[1] == ("a", "b", "c")
    assert read_newick("((a,b),c);[comment] ")[1] == ("a", "b", "c")
    assert read_newick("[&R] ((a,b),c);")[1] == ("a", "b", "c")

    # Non-whitespace content after the terminating ';' is rejected.
    with pytest.raises(ValueError, match="after ';'"):
        read_newick("((a,b),c);extra")
    with pytest.raises(ValueError, match="after ';'"):
        read_newick("((a,b),c); (d,e,f);")


def test_phylip_wrapped_row_overrun_is_rejected(tmp_path):
    p = tmp_path / "overrun.phy"
    p.write_text("4\na\nb 1\nc 2 3\nd 4 5\n6 7 8\n")  # row 3 needs 3 values, gets 5
    with pytest.raises(ValueError, match="Row 3 has more than 3 values"):
        read_phylip_dm(p)

    p0 = tmp_path / "overrun_row0.phy"
    p0.write_text("3\na 0 1\n2 9 9 9\nb 1 0 3\nc 2 3 0\n")  # wrapped row 0 overruns
    with pytest.raises(ValueError, match="Row 0 has more than 3 values"):
        read_phylip_dm(p0)


def test_lazy_dm_row_selection_indexing():
    dm, _ = _random_dm(6, seed=3)
    ldm = LazyDistanceMatrix.from_dense(dm)
    np.testing.assert_allclose(ldm[[1, 2, 3]], dm[[1, 2, 3]])
    np.testing.assert_allclose(ldm[1:4], dm[1:4])
    np.testing.assert_allclose(ldm[np.array([4, 0])], dm[[4, 0]])
    mask = np.array([True, False, True, False, True, False])
    np.testing.assert_allclose(ldm[mask], dm[mask])
    np.testing.assert_allclose(ldm[-1], dm[-1])
    with pytest.raises(IndexError, match="Boolean row mask"):
        ldm[np.array([True, False])]
    with pytest.raises(IndexError):
        ldm[[0, 99]]


def test_radius_stats_report_effective_radius():
    dm, ids = _random_dm(5, seed=9)
    _, st = bme((dm, ids), radius=100, return_stats=True)
    assert st["radius"] == 100
    assert st["radius_effective"] == len(ids) + 1
    _, st2 = bme((dm, ids), radius=3, return_stats=True)
    assert st2["radius_effective"] == 3
