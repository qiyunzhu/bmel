"""Lightweight standalone phylogenetic tree container (`bmel.Tree`).

Wraps `bmel`'s flattened ``(2m - 3, 4)`` topology array, taxon IDs, and branch
lengths with zero external dependencies beyond NumPy, while providing seamless
conversion to/from Newick strings/files and optional `skbio.TreeNode` objects.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from ._io import _flatten_tree_root, read_newick, write_newick


def _validate_topology(topo: np.ndarray, m: int) -> None:
    """Validate a flattened ``(2m - 3, 4)`` binary tree topology in :math:`O(m)` time.

    Native engines index the topology array with Cython bounds checking disabled,
    so malformed node/taxon indices, inconsistent parent/sibling pointers, cycles,
    or disconnected components must be rejected before reaching those kernels.
    Raises ``ValueError`` with a diagnostic message if ``topo`` is not a valid
    strictly bifurcating unrooted binary tree rooted at row ``0``.
    """
    n = 2 * m - 3
    if topo.ndim != 2 or topo.shape != (n, 4):
        raise ValueError(
            f"Expected topology shape ({n}, 4) for {m} taxa, got {topo.shape}."
        )
    if not np.issubdtype(topo.dtype, np.integer):
        raise ValueError(f"Topology array must have an integer dtype, got {topo.dtype}.")
    if int(topo.min()) < 0 or int(topo.max()) >= n:
        raise ValueError(
            f"Topology contains node or taxon index outside [0, {n})."
        )

    left = topo[:, 0]
    right = topo[:, 1]
    parent = topo[:, 2]
    sibling = topo[:, 3]

    is_leaf = left == 0
    if is_leaf[0] or right[0] == 0:
        raise ValueError("Topology row 0 (root taxon) must have two child subtrees.")
    if left[0] == right[0]:
        raise ValueError("Topology root has identical left and right children.")

    leaf_taxa = right[1:][is_leaf[1:]]
    if leaf_taxa.size != m - 1 or not np.array_equal(
        np.sort(leaf_taxa), np.arange(1, m)
    ):
        raise ValueError(
            "Topology leaves must reference each taxon 1..m-1 exactly once."
        )

    inner = ~is_leaf
    inner_nodes = np.flatnonzero(inner)
    l_in = left[inner]
    r_in = right[inner]
    if np.any(r_in == 0) or np.any(l_in == r_in):
        raise ValueError(
            "Each internal topology node must have two distinct non-zero children."
        )
    if not (
        np.array_equal(parent[l_in], inner_nodes)
        and np.array_equal(parent[r_in], inner_nodes)
        and np.array_equal(sibling[l_in], r_in)
        and np.array_equal(sibling[r_in], l_in)
    ):
        raise ValueError("Topology parent/sibling pointers are inconsistent.")

    seen = np.zeros(n, dtype=bool)
    stack = [0]
    visited = 0
    while stack:
        u = stack.pop()
        if seen[u]:
            raise ValueError("Topology contains a cycle or a shared subtree.")
        seen[u] = True
        visited += 1
        lft = int(left[u])
        if lft != 0:
            stack.append(lft)
            stack.append(int(right[u]))
    if visited != n:
        raise ValueError("Topology is disconnected (unreachable nodes from root).")


class Tree:
    """Standalone unrooted binary phylogenetic tree returned by ``bmel``.

    Parameters
    ----------
    topology : ndarray of shape (2m - 3, 4), int
        Flattened tree array ``[left, right, parent, sibling]`` rooted at
        ``ids[0]``.
    ids : sequence of str
        Taxon identifiers of length ``m``.
    lengths : ndarray of shape (2m - 3,), float, optional
        Branch lengths corresponding to each row of ``topology``.

    Examples
    --------
    >>> import numpy as np
    >>> import bmel
    >>> dm = np.array([
    ...     [0.0, 0.2, 0.5, 0.5],
    ...     [0.2, 0.0, 0.5, 0.5],
    ...     [0.5, 0.5, 0.0, 0.2],
    ...     [0.5, 0.5, 0.2, 0.0],
    ... ])
    >>> tree = bmel.bme((dm, ["a", "b", "c", "d"]))
    >>> tree.n_taxa
    4
    >>> tree.to_newick()  # doctest: +SKIP
    '((c:0.1,d:0.1):0.3,b:0.1,a:0.1);'
    """

    def __init__(
        self,
        topology: np.ndarray,
        ids: list[str] | tuple[str, ...],
        lengths: np.ndarray | None = None,
    ):
        self.topology = np.ascontiguousarray(topology, dtype=np.intp)
        self.ids = tuple(str(x) for x in ids)
        if lengths is None:
            self.lengths = np.zeros(self.topology.shape[0], dtype=np.float64)
        else:
            self.lengths = np.ascontiguousarray(lengths)

        m = len(self.ids)
        if self.topology.shape != (2 * m - 3, 4):
            raise ValueError(
                f"Expected topology shape ({2 * m - 3}, 4) for {m} taxa, "
                f"got {self.topology.shape}."
            )
        if self.lengths.shape != (2 * m - 3,):
            raise ValueError(
                f"Expected lengths shape ({2 * m - 3},), got {self.lengths.shape}."
            )
        _validate_topology(self.topology, m)

    @property
    def n_taxa(self) -> int:
        """Number of tips (taxa) in the tree."""
        return len(self.ids)

    @property
    def total_length(self) -> float:
        """Total tree length summed in ``float64`` precision."""
        return float(self.lengths.sum(dtype=np.float64))

    def copy(self) -> Tree:
        """Return a deep copy of this tree."""
        return Tree(self.topology.copy(), self.ids, self.lengths.copy())

    def to_newick(self, neg_as_zero: bool = True, precision: int = 10) -> str:
        """Format this tree as an unrooted Newick string.

        Parameters
        ----------
        neg_as_zero : bool, default=True
            Clamp negative branch lengths to ``0.0``.
        precision : int, default=10
            Significant digits for branch lengths.

        Returns
        -------
        str
            Newick string ending with ``";"``.
        """
        return write_newick(
            self.topology,
            self.ids,
            self.lengths,
            path=None,
            neg_as_zero=neg_as_zero,
            precision=precision,
        )

    def write(
        self,
        path: str | Path,
        neg_as_zero: bool = True,
        precision: int = 10,
    ) -> str:
        """Write this tree in Newick format to ``path`` (or ``"-"`` for stdout).

        Parameters
        ----------
        path : str or Path
            Destination file path, or ``"-"`` to write to standard output.
        neg_as_zero : bool, default=True
            Clamp negative branch lengths to ``0.0``.
        precision : int, default=10
            Significant digits for branch lengths.

        Returns
        -------
        str
            The formatted Newick string.
        """
        return write_newick(
            self.topology,
            self.ids,
            self.lengths,
            path=path,
            neg_as_zero=neg_as_zero,
            precision=precision,
        )

    def to_skbio(self, neg_as_zero: bool = True):
        """Convert this tree to an unrooted ``skbio.TreeNode`` (optional interop).

        Requires ``scikit-bio`` to be installed.

        Parameters
        ----------
        neg_as_zero : bool, default=True
            Clamp negative branch lengths to ``0.0``.

        Returns
        -------
        skbio.TreeNode
            Unrooted phylogenetic tree with branch lengths assigned.
        """
        try:
            from skbio.tree._me import _to_treenode
        except ImportError as exc:
            raise ImportError(
                "Converting to `skbio.TreeNode` requires `scikit-bio` to be installed."
            ) from exc
        lens = self.lengths.copy()
        if neg_as_zero:
            lens[lens < 0] = 0.0
        return _to_treenode(self.topology, self.ids, lens, unroot=True)

    @classmethod
    def from_newick(
        cls,
        source: str | Path,
        ids: list[str] | tuple[str, ...] | None = None,
    ) -> Tree:
        """Construct a ``Tree`` from a Newick string or file.

        Parameters
        ----------
        source : str or Path
            Newick string or path to a Newick file (plain, ``.gz``, ``.xz``, ``.bz2``).
        ids : sequence of str, optional
            Target taxon ID ordering (e.g., matching a distance matrix).

        Returns
        -------
        Tree
            Parsed tree rooted at ``ids[0]``.
        """
        topo, out_ids, lens = read_newick(source, ids=ids)
        return cls(topo, out_ids, lens)

    @classmethod
    def from_skbio(
        cls,
        treenode,
        ids: list[str] | tuple[str, ...] | None = None,
    ) -> Tree:
        """Construct a ``Tree`` from a ``skbio.TreeNode`` (optional interop).

        Parameters
        ----------
        treenode : skbio.TreeNode
            Strictly bifurcating rooted or unrooted ``skbio.TreeNode``.
        ids : sequence of str, optional
            Target taxon ID ordering (defaults to tip order of ``treenode``).

        Returns
        -------
        Tree
            Converted tree rooted at ``ids[0]``.
        """
        if not (hasattr(treenode, "children") and hasattr(treenode, "parent")):
            raise TypeError(
                f"Expected a `skbio.TreeNode` object, got {type(treenode).__name__!r}."
            )
        root = treenode
        while len(root.children) == 1 and root.name is None:
            root = root.children[0]
        topo, out_ids, lens = _flatten_tree_root(root, ids=ids)
        return cls(topo, out_ids, lens)

    def __repr__(self) -> str:
        return f"Tree(n_taxa={self.n_taxa}, total_length={self.total_length:.6g})"


def _build_balanced_clade(
    members: list[int],
    out_topo: np.ndarray,
    out_lens: np.ndarray,
    root_slot: int,
    next_slot: int,
    par: int,
    sib: int,
) -> int:
    """Build a strictly binary balanced zero-length subtree on ``members`` (len >= 2).

    Rooted at already-allocated ``root_slot`` (preserving ``out_lens[root_slot]``)
    with depth :math:`\\lceil \\log_2 |\\text{members}| \\rceil`, allocating
    ``2 * len(members) - 2`` additional slots starting at ``next_slot``.
    """
    out_topo[root_slot, 2] = par
    out_topo[root_slot, 3] = sib
    stk: list[tuple[int, list[int]]] = [(root_slot, members)]
    while stk:
        u, mems = stk.pop()
        mid = len(mems) // 2
        left_m = mems[:mid]
        right_m = mems[mid:]
        l_slot = next_slot
        r_slot = next_slot + 1
        next_slot += 2

        out_topo[u, 0] = l_slot
        out_topo[u, 1] = r_slot
        out_topo[l_slot, 2] = u
        out_topo[l_slot, 3] = r_slot
        out_topo[r_slot, 2] = u
        out_topo[r_slot, 3] = l_slot
        out_lens[l_slot] = 0.0
        out_lens[r_slot] = 0.0

        if len(left_m) == 1:
            out_topo[l_slot, 0] = 0
            out_topo[l_slot, 1] = left_m[0]
        else:
            stk.append((l_slot, left_m))

        if len(right_m) == 1:
            out_topo[r_slot, 0] = 0
            out_topo[r_slot, 1] = right_m[0]
        else:
            stk.append((r_slot, right_m))
    return next_slot


def _expand_dedup_tree(
    unique_tree: Tree | None,
    orig_ids: tuple[str, ...],
    groups: list[list[int]],
    *,
    unique_dm=None,
    neg_as_zero: bool = True,
) -> Tree:
    """Re-attach deduplicated taxa as balanced zero-length binary subtrees in :math:`O(N)`.

    Handles degenerate cases ``U == 1`` (all taxa identical) and ``U == 2``
    (two unique groups separated by ``unique_dm[0, 1]``) as well as ``U >= 3``.
    """
    m = len(orig_ids)
    U = len(groups)
    if m < 3:
        raise ValueError("Tree must contain at least 3 taxa.")

    n_tot = 2 * m - 3
    if U == 1:
        out_topo = np.empty((n_tot, 4), dtype=np.intp)
        out_lens = np.zeros(n_tot, dtype=np.float64)
        _build_balanced_clade(groups[0][1:], out_topo, out_lens, 0, 1, 0, 0)
        return Tree(out_topo, orig_ids, out_lens)

    if U == 2:
        if unique_dm is None:
            raise ValueError("`unique_dm` is required when expanding a 2-group deduplicated tree.")
        d01 = float(unique_dm[0, 1])
        if math.isnan(d01):
            raise ValueError(
                "NaN distance encountered between the two unique taxa. "
                "Pass `max_dist` to clamp saturated / zero-overlap pairs."
            )
        if neg_as_zero and d01 < 0.0:
            d01 = 0.0
        out_topo = np.empty((n_tot, 4), dtype=np.intp)
        out_lens = np.zeros(n_tot, dtype=np.float64)
        dups0 = groups[0][1:]
        g1 = groups[1]
        if not dups0:
            out_lens[0] = d01
            _build_balanced_clade(g1, out_topo, out_lens, 0, 1, 0, 0)
        else:
            out_topo[0] = [1, 2, 0, 0]
            out_lens[0] = 0.0
            out_lens[1] = 0.0
            out_lens[2] = d01
            next_slot = 3
            if len(dups0) == 1:
                out_topo[1] = [0, dups0[0], 0, 2]
            else:
                next_slot = _build_balanced_clade(dups0, out_topo, out_lens, 1, next_slot, 0, 2)
            if len(g1) == 1:
                out_topo[2] = [0, g1[0], 0, 1]
            else:
                _build_balanced_clade(g1, out_topo, out_lens, 2, next_slot, 0, 1)
        return Tree(out_topo, orig_ids, out_lens)

    assert unique_tree is not None
    if U == m:
        return unique_tree

    n_u = 2 * U - 3
    out_topo = np.empty((n_tot, 4), dtype=np.intp)
    out_lens = np.empty(n_tot, dtype=np.float64)
    out_topo[:n_u] = unique_tree.topology
    out_lens[:n_u] = unique_tree.lengths

    # Record leaf node of each unique taxon u >= 1 before remapping taxon IDs
    leaf_node_of_u = np.empty(U, dtype=np.intp)
    leaf_node_of_u[0] = 0
    rep = np.array([g[0] for g in groups], dtype=np.intp)
    for node in range(1, n_u):
        if int(out_topo[node, 0]) == 0:
            u_tax = int(out_topo[node, 1])
            leaf_node_of_u[u_tax] = node
            out_topo[node, 1] = rep[u_tax]

    next_slot = n_u

    # Expand root taxon 0 duplicates first (if any) so children of old 0 update parent -> old0
    if len(groups[0]) >= 2:
        old0 = next_slot
        next_slot += 1
        old_l = int(out_topo[0, 0])
        old_r = int(out_topo[0, 1])
        out_topo[old0, 0] = old_l
        out_topo[old0, 1] = old_r
        out_topo[old_l, 2] = old0
        out_topo[old_r, 2] = old0
        out_lens[old0] = out_lens[0]

        dups0 = groups[0][1:]
        dup_slot = next_slot
        next_slot += 1
        out_topo[0] = [old0, dup_slot, 0, 0]
        out_lens[0] = 0.0
        out_topo[old0, 2] = 0
        out_topo[old0, 3] = dup_slot
        out_lens[dup_slot] = 0.0
        if len(dups0) == 1:
            out_topo[dup_slot] = [0, dups0[0], 0, old0]
        else:
            next_slot = _build_balanced_clade(
                dups0, out_topo, out_lens, dup_slot, next_slot, 0, old0
            )

    # Expand all non-root unique representatives with duplicates
    for u in range(1, U):
        if len(groups[u]) >= 2:
            leaf_u = int(leaf_node_of_u[u])
            par = int(out_topo[leaf_u, 2])
            sib = int(out_topo[leaf_u, 3])
            next_slot = _build_balanced_clade(
                groups[u], out_topo, out_lens, leaf_u, next_slot, par, sib
            )

    return Tree(out_topo, orig_ids, out_lens)
