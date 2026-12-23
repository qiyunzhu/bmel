"""Exact Balanced Minimum Evolution (BME) Tree-Fusing (Goloboff 1999 adapted to BME).

Combines multiple candidate binary trees on the same taxon set (e.g., from
multiple random taxon-order starts or independent heuristics) by identifying
shared clades via deterministic 128-bit XOR split hashing, scoring internal
clade topologies in :math:`O(n)` using the exact Pauplin telescoping identity

.. math::

    L_{\\text{int}}(A) = \\sum_{v \\in A \\setminus \\{a\\}} l_T(v) - \\tfrac{1}{2}\\,\\text{ad2l}_T[\\text{left}(a)],

splicing improving clades from donor trees into the best tree, and verifying
every round with an exact ``float64`` total tree-length evaluation so that
:math:`L(T_{\\text{fused}}) \\le \\min_k L(T_k)` is strictly guaranteed.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from ._bme_dfree import _compute_tree_ad2
from ._lazy_dm import LazyDistanceMatrix
from ._tree import Tree


def _parse_tol(tol: float) -> float:
    if isinstance(tol, (bool, np.bool_)):
        raise TypeError("`tol` must be a non-negative number.")
    val = float(tol)
    if not (math.isfinite(val) and val >= 0.0):
        raise ValueError(f"`tol` must be a non-negative finite number, got {tol!r}.")
    return val


def _hash_and_score_clades(
    topo: np.ndarray,
    order: np.ndarray,
    ad2: np.ndarray,
    total_L: float,
    h1: np.ndarray,
    h2: np.ndarray,
):
    """Compute bottom-up 128-bit XOR split hashes, leaf counts, and exact ``L_int`` for both sides.

    Uses ``float64`` ``ad2`` directly so internal clade scores remain exact in
    ``float64`` even when ``dm`` is ``float32``.

    Returns
    -------
    sig1, sig2 : ndarray of shape (n,), uint64
    n_leaves : ndarray of shape (n,), intp
    L_int_low : ndarray of shape (n,), float64
        Exact internal Pauplin length for lower clade ``u^L`` (``u >= 1``).
    L_int_up : ndarray of shape (n,), float64
        Exact internal Pauplin length for upper/complement clade ``u^U`` (``u >= 1``).
    """
    n = int(topo.shape[0])
    sig1 = np.zeros(n, dtype=np.uint64)
    sig2 = np.zeros(n, dtype=np.uint64)
    n_leaves = np.zeros(n, dtype=np.intp)
    sum_in = np.zeros(n, dtype=np.float64)
    edge_len = np.zeros(n, dtype=np.float64)
    L_int_low = np.zeros(n, dtype=np.float64)
    L_int_up = np.zeros(n, dtype=np.float64)

    for i in range(n - 1, 0, -1):
        u = int(order[i])
        lft = int(topo[u, 0])
        rgt = int(topo[u, 1])
        sib = int(topo[u, 3])
        if lft == 0:
            sig1[u] = h1[rgt]
            sig2[u] = h2[rgt]
            n_leaves[u] = 1
            edge_len[u] = 0.5 * (
                float(ad2[0, u]) + float(ad2[1, u]) - float(ad2[1, sib])
            )
        else:
            sig1[u] = sig1[lft] ^ sig1[rgt]
            sig2[u] = sig2[lft] ^ sig2[rgt]
            n_leaves[u] = n_leaves[lft] + n_leaves[rgt]
            edge_len[u] = 0.5 * (
                float(ad2[0, u])
                + float(ad2[1, u])
                - float(ad2[1, sib])
                - float(ad2[0, lft])
            )
            s = sum_in[lft] + sum_in[rgt] + edge_len[lft] + edge_len[rgt]
            sum_in[u] = s
            L_int_low[u] = s - 0.5 * float(ad2[0, lft])
            L_int_up[u] = (total_L - edge_len[u] - s) - 0.5 * float(ad2[1, sib])

    return sig1, sig2, n_leaves, L_int_low, L_int_up


def _collect_subtree_nodes_and_taxa(
    topo: np.ndarray, root: int
) -> tuple[list[int], set[int]]:
    """Collect all node IDs and tip taxon IDs in the subtree rooted at ``root``."""
    nodes: list[int] = []
    taxa: set[int] = set()
    stk = [int(root)]
    while stk:
        u = stk.pop()
        nodes.append(u)
        lft = int(topo[u, 0])
        if lft == 0:
            taxa.add(int(topo[u, 1]))
        else:
            stk.append(int(topo[u, 1]))
            stk.append(lft)
    return nodes, taxa


def _clades_structurally_equal(
    topo_a: np.ndarray, u_a: int, topo_b: np.ndarray, u_b: int
) -> bool:
    """Return True iff rooted clades ``(topo_a, u_a)`` and ``(topo_b, u_b)`` are identical."""
    # Canonical bottom-up frozenset-like representation by min taxon ID
    def _canon(topo: np.ndarray, root: int):
        # Postorder stack: (node, visited)
        stk: list[tuple[int, bool]] = [(int(root), False)]
        res: dict[int, tuple] = {}
        while stk:
            u, done = stk.pop()
            lft = int(topo[u, 0])
            if lft == 0:
                t = int(topo[u, 1])
                res[u] = (t, t)
            elif not done:
                stk.append((u, True))
                stk.append((int(topo[u, 1]), False))
                stk.append((lft, False))
            else:
                rgt = int(topo[u, 1])
                ml, cl = res[lft]
                mr, cr = res[rgt]
                if ml < mr:
                    res[u] = (ml, (cl, cr))
                else:
                    res[u] = (mr, (cr, cl))
        return res[int(root)][1]

    return _canon(topo_a, u_a) == _canon(topo_b, u_b)


def _splice_clades(
    target_topo: np.ndarray,
    swaps: list[tuple[int, np.ndarray, int]],
) -> np.ndarray:
    """Return a copy of ``target_topo`` with disjoint clades replaced by donors.

    Each entry in ``swaps`` is ``(target_node, donor_topo, donor_node)``, where
    all ``target_node`` subtrees are mutually disjoint and each pair shares the
    exact same leaf set.
    """
    out = target_topo.copy()
    for u_tgt, donor_topo, u_don in swaps:
        tgt_nodes, _ = _collect_subtree_nodes_and_taxa(out, u_tgt)
        don_nodes, _ = _collect_subtree_nodes_and_taxa(donor_topo, u_don)
        if len(tgt_nodes) != len(don_nodes):
            raise RuntimeError("Clade splice size mismatch.")

        # Map donor root `u_don` -> `u_tgt`, and remaining donor nodes -> remaining target slots
        tgt_rest = [x for x in tgt_nodes if x != u_tgt]
        don_rest = [x for x in don_nodes if x != u_don]
        mapping = {int(u_don): int(u_tgt)}
        for dn, tn in zip(don_rest, tgt_rest):
            mapping[int(dn)] = int(tn)

        par_u = int(out[u_tgt, 2])
        sib_u = int(out[u_tgt, 3])

        for dn in don_nodes:
            tn = mapping[int(dn)]
            lft = int(donor_topo[dn, 0])
            rgt = int(donor_topo[dn, 1])
            if lft == 0:
                out[tn, 0] = 0
                out[tn, 1] = rgt  # taxon ID
            else:
                out[tn, 0] = mapping[lft]
                out[tn, 1] = mapping[rgt]

            if dn == u_don:
                out[tn, 2] = par_u
                out[tn, 3] = sib_u
            else:
                out[tn, 2] = mapping[int(donor_topo[dn, 2])]
                out[tn, 3] = mapping[int(donor_topo[dn, 3])]

    return out


def _fuse_topologies(
    topos: list[np.ndarray],
    dm_in: np.ndarray | LazyDistanceMatrix,
    *,
    tol: float = 1e-7,
    max_rounds: int = 10,
    parallel: bool | int = 500,
    threads: int | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Core rooting-invariant BME Tree-Fusing engine on flattened topologies."""
    tol = _parse_tol(tol)
    if isinstance(max_rounds, (bool, np.bool_)):
        raise TypeError("`max_rounds` must be a non-negative integer.")
    max_rounds_i = int(max_rounds)
    if max_rounds_i < 0:
        raise ValueError(f"`max_rounds` must be >= 0, got {max_rounds!r}.")
    if len(topos) < 1:
        raise ValueError("`trees` must contain at least one tree.")

    n = int(topos[0].shape[0])
    m = (n + 3) // 2

    # Evaluate exact ad2, lens, total_L for every input tree
    evals = []
    for k, topo in enumerate(topos):
        ad2_k, lens_k, L_k, ord_k, sz_k, _ = _compute_tree_ad2(
            dm_in, topo, parallel=parallel, threads=threads
        )
        if not math.isfinite(L_k) or not np.all(np.isfinite(lens_k)):
            raise ValueError(
                "Non-finite (NaN or Inf) distance encountered in `fuse` distance matrix. "
                "For alignments with zero-overlap or saturated pairs, pass `max_dist`."
            )
        evals.append((L_k, k, topo, ad2_k, lens_k, ord_k, sz_k))

    # Best starting tree
    evals.sort(key=lambda x: x[0])
    best_L, _, best_topo, best_ad2, best_lens, best_ord, best_sz = evals[0]
    best_topo = best_topo.copy()
    init_best_L = best_L
    input_lengths = [0.0] * len(topos)
    for L_k, k, *_ in evals:
        input_lengths[k] = float(L_k)

    if len(topos) == 1 or m < 5 or max_rounds_i == 0:
        return best_topo, best_lens, {
            "n_trees": len(topos),
            "n_rounds": 0,
            "n_swaps": 0,
            "init_best_L": float(init_best_L),
            "final_L": float(best_L),
            "input_lengths": input_lengths,
        }

    # Deterministic 128-bit XOR hashes for taxa 0..m-1
    rng = np.random.default_rng(0x5F3759DF12345678)
    h_vals = rng.integers(0, 1 << 64, size=(m, 2), dtype=np.uint64)
    h1 = h_vals[:, 0]
    h2 = h_vals[:, 1]

    # Build rooting-invariant donor lookup for BOTH sides of every unrooted split:
    #   donor_best_low[key] = best (L_int_low, donor_idx, donor_node)  for |u^L| >= 3
    #   donor_best_up[key]  = best (L_int_up,  donor_idx, donor_node)  for |u^U| >= 3, |u^L| >= 2
    donor_best_low: dict[tuple[int, int, int], tuple[float, int, int]] = {}
    donor_best_up: dict[tuple[int, int, int], tuple[float, int, int]] = {}
    for L_k, k, topo_k, ad2_k, _lens_k, ord_k, _ in evals:
        s1, s2, nl, lint_low, lint_up = _hash_and_score_clades(
            topo_k, ord_k, ad2_k, float(L_k), h1, h2
        )
        for u in range(1, n):
            if int(topo_k[u, 0]) == 0:
                continue
            cnt = int(nl[u])
            key = (int(s1[u]), int(s2[u]), cnt)
            if cnt >= 3:
                val_l = float(lint_low[u])
                prev_l = donor_best_low.get(key)
                if prev_l is None or val_l < prev_l[0]:
                    donor_best_low[key] = (val_l, k, u)
            if cnt >= 2 and (m - cnt) >= 3:
                val_u = float(lint_up[u])
                prev_u = donor_best_up.get(key)
                if prev_u is None or val_u < prev_u[0]:
                    donor_best_up[key] = (val_u, k, u)

    total_swaps = 0
    n_rounds = 0

    for _ in range(max_rounds_i):
        s1_b, s2_b, nl_b, lint_low_b, lint_up_b = _hash_and_score_clades(
            best_topo, best_ord, best_ad2, float(best_L), h1, h2
        )

        # Find all shared splits in `best_topo` where either the lower side u^L
        # or the upper/complement side u^U has a strictly shorter donor topology.
        low_candidates: list[tuple[float, int, int, int]] = []
        up_candidates: list[tuple[float, int, int, int]] = []
        for u in range(1, n):
            if int(best_topo[u, 0]) == 0:
                continue
            cnt = int(nl_b[u])
            key = (int(s1_b[u]), int(s2_b[u]), cnt)
            if cnt >= 3:
                don_l = donor_best_low.get(key)
                if don_l is not None:
                    don_lint, don_idx, don_u = don_l
                    gain = float(lint_low_b[u]) - don_lint
                    if gain > tol:
                        low_candidates.append((gain, u, don_idx, don_u))
            if cnt >= 2 and (m - cnt) >= 3:
                don_u_entry = donor_best_up.get(key)
                if don_u_entry is not None:
                    don_lint, don_idx, don_u = don_u_entry
                    gain = float(lint_up_b[u]) - don_lint
                    if gain > tol:
                        up_candidates.append((gain, u, don_idx, don_u))

        if not low_candidates and not up_candidates:
            break

        # Sort descending by internal Pauplin gain
        low_candidates.sort(key=lambda x: x[0], reverse=True)
        up_candidates.sort(key=lambda x: x[0], reverse=True)

        # Build preorder index map to check ancestor-descendant disjointness in O(1)
        pos_in_ord = np.empty(n, dtype=np.intp)
        pos_in_ord[best_ord] = np.arange(n, dtype=np.intp)

        # Select maximal ancestor-descendant disjoint batch of verified lower swaps
        batch_swaps: list[tuple[int, np.ndarray, int]] = []
        chosen_intervals: list[tuple[int, int]] = []
        verified_cands: list[tuple[float, str, int, np.ndarray, int]] = []

        for gain, u, don_idx, don_u in low_candidates:
            lo = int(pos_in_ord[u])
            hi = lo + int(best_sz[u])
            overlaps = False
            for c_lo, c_hi in chosen_intervals:
                if lo < c_hi and c_lo < hi:
                    overlaps = True
                    break
            if overlaps and len(verified_cands) >= 16:
                continue

            don_topo = topos[don_idx]
            _, tgt_taxa = _collect_subtree_nodes_and_taxa(best_topo, u)
            _, don_taxa = _collect_subtree_nodes_and_taxa(don_topo, don_u)
            if tgt_taxa != don_taxa:
                continue
            if _clades_structurally_equal(best_topo, u, don_topo, don_u):
                continue

            if len(verified_cands) < 16:
                verified_cands.append((gain, "low", u, don_topo, don_u))
            if not overlaps:
                chosen_intervals.append((lo, hi))
                batch_swaps.append((u, don_topo, don_u))

        # Verify top complement-side (upper) candidates
        up_verified = 0
        for gain, u, don_idx, don_u in up_candidates:
            if up_verified >= 16:
                break
            don_topo = topos[don_idx]
            _, tgt_taxa = _collect_subtree_nodes_and_taxa(best_topo, u)
            _, don_taxa = _collect_subtree_nodes_and_taxa(don_topo, don_u)
            if tgt_taxa != don_taxa:
                continue
            verified_cands.append((gain, "up", u, don_topo, don_u))
            up_verified += 1

        if not verified_cands:
            break

        verified_cands.sort(key=lambda x: x[0], reverse=True)

        # Try full disjoint lower batch first when available
        accepted = False
        if batch_swaps:
            cand_topo = _splice_clades(best_topo, batch_swaps)
            c_ad2, c_lens, c_L, c_ord, c_sz, _ = _compute_tree_ad2(
                dm_in, cand_topo, parallel=parallel, threads=threads
            )
            if c_L < best_L - tol:
                best_topo = cand_topo
                best_ad2 = c_ad2
                best_lens = c_lens
                best_L = c_L
                best_ord = c_ord
                best_sz = c_sz
                total_swaps += len(batch_swaps)
                n_rounds += 1
                accepted = True

        # Fallback / complement swaps: try top verified candidates (lower or upper)
        if not accepted:
            for _, side_kind, u, don_topo, don_u in verified_cands[:16]:
                if side_kind == "low":
                    cand_topo = _splice_clades(best_topo, [(u, don_topo, don_u)])
                else:
                    # Transplanting upper/complement side u^U from donor_topo onto u^L
                    # is exact: keep best_topo's lower clade u inside donor_topo at don_u.
                    cand_topo = _splice_clades(don_topo, [(don_u, best_topo, u)])
                    if _clades_structurally_equal(best_topo, 0, cand_topo, 0):
                        continue
                c_ad2, c_lens, c_L, c_ord, c_sz, _ = _compute_tree_ad2(
                    dm_in, cand_topo, parallel=parallel, threads=threads
                )
                if c_L < best_L - tol:
                    best_topo = cand_topo
                    best_ad2 = c_ad2
                    best_lens = c_lens
                    best_L = c_L
                    best_ord = c_ord
                    best_sz = c_sz
                    total_swaps += 1
                    n_rounds += 1
                    accepted = True
                    break

        if not accepted:
            break

    return best_topo, best_lens, {
        "n_trees": len(topos),
        "n_rounds": n_rounds,
        "n_swaps": total_swaps,
        "init_best_L": float(init_best_L),
        "final_L": float(best_L),
        "input_lengths": input_lengths,
    }


def fuse(
    trees: Sequence,
    dm,
    *,
    tol: float = 1e-7,
    max_rounds: int = 10,
    neg_as_zero: bool = True,
    dtype=np.float64,
    threads: int | None = None,
    return_stats: bool = False,
):
    """Combine multiple phylogenetic trees via exact BME Tree-Fusing (Goloboff 1999).

    Identifies clades shared across the input trees, transplants superior
    sub-topologies into the best tree, and validates every round using exact
    ``float64`` balanced tree lengths so the fused tree is strictly guaranteed
    to be at least as short as the best input tree.

    Parameters
    ----------
    trees : sequence of (Tree, skbio.TreeNode, str, or Path)
        Candidate binary phylogenetic trees on the same taxon set.
    dm : ndarray, (ndarray, ids), LazyDistanceMatrix, skbio.DistanceMatrix, or Path
        Pairwise distance matrix or matrix-free distance provider.
    tol : float, default=1e-7
        Minimum strict decrease in ``float64`` total tree length required to
        accept a clade swap.
    max_rounds : int, default=10
        Maximum number of fusing rounds. ``0`` disables fusing and returns the
        shortest input tree unchanged.
    neg_as_zero : bool, default=True
        Clamp negative branch lengths to ``0.0`` in the returned tree.
    dtype : numpy dtype, default=np.float64
        Working precision when reading a PHYLIP file from disk.
    threads : int, optional
        Maximum number of OpenMP threads.
    return_stats : bool, default=False
        If True, return ``(tree, stats)``.

    Returns
    -------
    tree : Tree
        Fused unrooted phylogenetic tree with exact balanced branch lengths.
    stats : dict, optional
        Returned only when ``return_stats=True``.

    See Also
    --------
    bme : Reconstruct trees with ``starts=k, fuse=True``.
    dnc : Divide-and-Conquer BME with optional multi-start fusing.

    Examples
    --------
    >>> import numpy as np
    >>> import bmel
    >>> dm = np.array([
    ...     [0.0, 0.2, 0.6, 0.6, 0.9],
    ...     [0.2, 0.0, 0.6, 0.6, 0.9],
    ...     [0.6, 0.6, 0.0, 0.2, 0.7],
    ...     [0.6, 0.6, 0.2, 0.0, 0.7],
    ...     [0.9, 0.9, 0.7, 0.7, 0.0],
    ... ])
    >>> ids = ["a", "b", "c", "d", "e"]
    >>> t1 = bmel.bme((dm, ids), starts=1, seed=1)
    >>> t2 = bmel.bme((dm, ids), starts=1, seed=2)
    >>> fused = bmel.fuse([t1, t2], (dm, ids))
    >>> fused.total_length <= min(t1.total_length, t2.total_length) + 1e-12
    True
    """
    from ._api import _coerce_dm_input, _coerce_tree_input

    tree_list = list(trees)
    if not tree_list:
        raise ValueError("`trees` must contain at least one tree.")

    dm_in, ids, _ = _coerce_dm_input(dm, dtype=dtype, allow_phylip_stream=False)
    topos = [_coerce_tree_input(t, ids) for t in tree_list]

    best_topo, best_lens, stats = _fuse_topologies(
        topos,
        dm_in,
        tol=tol,
        max_rounds=max_rounds,
        parallel=500,
        threads=threads,
    )

    if neg_as_zero:
        best_lens = best_lens.copy()
        best_lens[best_lens < 0.0] = 0.0

    tree_obj = Tree(best_topo, ids, best_lens)
    if return_stats:
        return tree_obj, stats
    return tree_obj
