"""Regression tests: hamming metric honours case_insensitive (files default True)."""

from __future__ import annotations

import gzip

import numpy as np
import pytest

from bmel import LazyDistanceMatrix, read_phylip_dm
from bmel.cli import main as cli_main


def _write_fasta_mixed_case(path) -> None:
    path.write_text(">a\nACGTACGT\n>b\nacgtacgt\n>c\nACGTACGA\n>d\nacgtacga\n")


def test_hamming_fasta_case_folding_default_and_override(tmp_path):
    fa = tmp_path / "h.fa"
    _write_fasta_mixed_case(fa)

    # Files default to case_insensitive=True: lowercase copies are identical.
    d = LazyDistanceMatrix.from_msa(fa, metric="hamming").to_dense()
    assert d[0, 1] == 0.0 and d[2, 3] == 0.0
    assert d[0, 2] == pytest.approx(0.125)
    assert np.allclose(d, d.T) and np.all(np.diag(d) == 0.0)

    # Raw counts fold case as well.
    raw = LazyDistanceMatrix.from_msa(fa, metric="hamming", proportion=False).to_dense()
    assert raw[0, 1] == 0.0 and raw[0, 2] == pytest.approx(1.0)

    # Explicit opt-out keeps case-sensitive comparison.
    cs = LazyDistanceMatrix.from_msa(fa, metric="hamming", case_insensitive=False).to_dense()
    assert cs[0, 1] == 1.0
    assert cs[0, 2] == pytest.approx(0.125)

    # gzip FASTA behaves the same.
    gz = tmp_path / "h.fa.gz"
    with gzip.open(gz, "wt") as fh:
        fh.write(fa.read_text())
    assert LazyDistanceMatrix.from_msa(gz, metric="hamming").to_dense()[0, 1] == 0.0

    # Non-letter symbols (gaps) are compared verbatim as ordinary symbols.
    fa_gap = tmp_path / "h_gap.fa"
    fa_gap.write_text(">a\nACGT-ACGT\n>b\nacgt-acgt\n>c\nACGT-ACGA\n>d\nACGT-ACGG\n")
    dg = LazyDistanceMatrix.from_msa(fa_gap, metric="hamming").to_dense()
    assert dg[0, 1] == 0.0
    assert dg[0, 2] == pytest.approx(1.0 / 9.0)


def test_hamming_phylip_alignment_and_in_memory(tmp_path):
    phy = tmp_path / "h.phy"
    phy.write_text("4 8\na ACGTACGT\nb acgtacgt\nc ACGTACGA\nd acgtacga\n")
    assert LazyDistanceMatrix.from_msa(phy, metric="hamming").to_dense()[0, 1] == 0.0
    assert (
        LazyDistanceMatrix.from_msa(phy, metric="hamming", case_insensitive=False).to_dense()[0, 1]
        == 1.0
    )

    # In-memory sources default to case-sensitive (matching scikit-bio semantics) ...
    arr = np.array([list(s.encode("ascii")) for s in ("ACGTACGT", "acgtacgt", "ACGTACGA")], dtype=np.uint8)
    assert LazyDistanceMatrix.from_msa(arr, metric="hamming").to_dense()[0, 1] == 1.0
    # ... unless explicitly requested.
    assert (
        LazyDistanceMatrix.from_msa(arr, metric="hamming", case_insensitive=True).to_dense()[0, 1]
        == 0.0
    )


def test_hamming_cli_case_folding(tmp_path):
    fa = tmp_path / "h.fa"
    _write_fasta_mixed_case(fa)
    out = tmp_path / "h.phy"
    assert cli_main(["-i", str(fa), "--metric", "hamming", "--dist-only", "-o", str(out)]) == 0
    dm, ids = read_phylip_dm(out, dtype=np.float64)
    assert ids == ("a", "b", "c", "d")
    assert dm[0, 1] == pytest.approx(0.0)
    assert dm[0, 2] == pytest.approx(0.125)
