"""CLI regression tests: reject flags that the selected workflow would ignore."""

from __future__ import annotations

import numpy as np
import pytest

from bmel import bme, write_phylip_dm
from bmel.cli import main as cli_main


def _random_dm(m: int, seed: int) -> tuple[np.ndarray, tuple[str, ...]]:
    rng = np.random.default_rng(seed)
    a = rng.uniform(0.05, 1.5, size=(m, m))
    dm = 0.5 * (a + a.T)
    np.fill_diagonal(dm, 0.0)
    return np.ascontiguousarray(dm), tuple(f"t{i}" for i in range(m))


@pytest.mark.parametrize(
    "extra",
    [
        ["--place", "--nni"],
        ["--place", "--spr"],
        ["--place", "--radius", "4"],
        ["--place", "--starts", "2"],
        ["--init-tree", "{tree}", "--starts", "2", "--fuse"],
        ["--init-tree", "{tree}", "--radius", "4"],
        ["--fuse-trees", "{tree}", "--starts", "2"],
        ["--fuse-trees", "{tree}", "--radius", "4"],
        ["--divide", "5", "--max-rounds", "2"],
        ["--divide", "5", "--materialize-dm"],
        ["--spr-radius", "4"],
        ["--max-rounds", "2"],
        ["--radius", "1"],
        ["--threads", "0"],
        ["--tol", "-0.5"],
        ["--gamma", "0"],
        ["--max-dist", "0"],
        ["--dist-only", "--nni"],
        ["-b", "{backbone}", "--radius", "4"],
    ],
)
def test_cli_rejects_silently_ignored_flag_combinations(tmp_path, extra):
    dm, ids = _random_dm(8, 21)
    phy = tmp_path / "dm.phy"
    write_phylip_dm(dm, ids, path=phy, layout="lower")
    bb_path = tmp_path / "bb.nwk"
    bme((dm[:5, :5], ids[:5])).write(bb_path)
    tree_path = tmp_path / "tree.nwk"
    bme((dm, ids)).write(tree_path)
    out = tmp_path / "out.nwk"

    argv = ["-i", str(phy), "-o", str(out)]
    if "--place" in extra:
        argv += ["-b", str(bb_path)]
    argv += [a.format(tree=str(tree_path), backbone=str(bb_path)) for a in extra]
    with pytest.raises(SystemExit) as excinfo:
        cli_main(argv)
    assert excinfo.value.code == 2
    assert not out.exists()
