"""Delta-Free Exact Balanced Nearest Neighbor Interchange (BNNI) in O(n) memory.

Replaces the O(n^2) `adm` matrix of `skbio.tree.nni(balanced=True)` and FastME
with `ad2[2, N]` + `ad3[4, N]` (6N floats total, strictly O(n) working RAM),
supporting both dense 2D `ndarray` inputs and matrix-free `LazyDistanceMatrix`
providers.

Supports two execution modes:
- `batch=False` (default): 100% exact steepest-descent BNNI, mathematically
  equivalent to Desper & Gascuel (2002) / FastME / `skbio.tree.nni(balanced=True)`.
- `batch=True`: Simultaneous non-overlapping improving NNI rounds (following
  Guindon & Gascuel 2003, *Syst. Biol.* 52:696-704 / PhyML), applying all
  vertex-disjoint improving swaps per round with an exact `float64` rollback
  guard and single-swap fallback to guarantee strict convergence to a true
  BNNI local optimum.
"""

from __future__ import annotations

import math

import numpy as np

from ._c_bnni import (
    bal_all_swaps_d23,
    bal_bnni_matvec_dense,
    bal_bnni_matvec_tile,
    bal_bnni_swap_finish,
    bal_bnni_swap_prep,
    bal_init_ad2_ad3_dense,
    bal_init_ad2_ad3_finalize,
    bal_init_ad2_ad3_tile,
    bal_lengths_d2_f64,
    calc_sizes_deeps,
    get_num_threads,
    preorder_tree,
    swap_branches_bnni,
)
from ._lazy_dm import LazyDistanceMatrix, _as_c_symmetric


def _parse_tol(tol: float) -> float:
    if isinstance(tol, (bool, np.bool_)):
        raise TypeError("`tol` must be a non-negative number.")
    val = float(tol)
    if not (math.isfinite(val) and val >= 0.0):
        raise ValueError(f"`tol` must be a non-negative finite number, got {tol!r}.")
    return val


def _bnni_dfree(
    dm: np.ndarray | LazyDistanceMatrix,
    tree: np.ndarray,
    order: np.ndarray | None = None,
    lens: np.ndarray | None = None,
    tol: float = 1e-7,
    batch: bool = False,
    parallel: bool | int = 500,
    threads: int | None = None,
    return_stats: bool = False,
):
    """Run Delta-Free Exact BNNI on a flattened tree array in place.

    Parameters
    ----------
    dm : ndarray of shape (m, m) or LazyDistanceMatrix
        Symmetric pairwise distance matrix or matrix-free distance provider.
    tree : ndarray of shape (2m - 3, 4), int
        Flattened tree topology array (`[left, right, parent, sibling]`), modified in place.
    order : ndarray of shape (2m - 3,), int, optional
        Preorder traversal array (rebuilt in place if omitted).
    lens : ndarray of shape (2m - 3,), dtype, optional
        Output array for estimated balanced branch lengths.
    tol : float, default=1e-7
        Minimum strict decrease in float64 total balanced tree length required
        to accept a move.
    batch : bool, default=False
        If False, exact steepest-descent BNNI (1 swap per step). If True, apply
        simultaneous non-overlapping improving swaps per round (Guindon & Gascuel
        2003) with exact float64 verification and single-swap fallback.
    parallel : bool or int, default=500
        Taxon count threshold for OpenMP parallelization (False/0 disables).
    threads : int, optional
        Explicit OpenMP thread count cap.
    return_stats : bool, default=False
        If True, also return a dict with `n_swaps`, `n_rounds`, `init_L`, `final_L`.

    Returns
    -------
    tree : ndarray of shape (2m - 3, 4), int
    lens : ndarray of shape (2m - 3,), dtype
    stats : dict (only if `return_stats=True`)
    """
    tol = _parse_tol(tol)
    if threads is not None and int(threads) < 1:
        raise ValueError(f"`threads` must be a positive integer, got {threads!r}.")

    is_lazy = isinstance(dm, LazyDistanceMatrix)
    if is_lazy and dm.is_dense:
        dm = dm._state["data"]
        is_lazy = False

    if is_lazy:
        dtype = dm.dtype
        m = len(dm)
    else:
        dm = np.asarray(dm)
        if dm.ndim != 2 or dm.shape[0] != dm.shape[1]:
            raise ValueError(
                f"Distance matrix must be square 2D, got shape {dm.shape}."
            )
        dm = _as_c_symmetric(dm)
        dtype = dm.dtype
        m = dm.shape[0]
        if m > 0 and not np.all(np.isfinite(dm.diagonal())):
            raise ValueError("Non-finite distance encountered on distance matrix diagonal.")

    if m < 3:
        raise ValueError(f"BNNI requires at least 3 taxa, got {m}.")

    from ._tree import _validate_topology

    tree = np.ascontiguousarray(tree, dtype=np.intp)
    n = tree.shape[0]
    if n != 2 * m - 3:
        raise ValueError(f"Tree has {n} nodes, expected 2*m - 3 = {2 * m - 3}.")
    _validate_topology(tree, m)

    if lens is None:
        lens = np.empty(n, dtype=dtype)
    else:
        if not isinstance(lens, np.ndarray):
            raise TypeError("`lens` must be a 1D C-contiguous NumPy array or None.")
        if lens.ndim != 1 or lens.shape[0] != n:
            raise ValueError(f"`lens` must have shape ({n},), got {lens.shape}.")
        if lens.dtype != np.dtype(dtype):
            raise ValueError(
                f"`lens` dtype {lens.dtype} does not match distance matrix dtype {np.dtype(dtype)}."
            )
        if not lens.flags["C_CONTIGUOUS"] or not lens.flags["WRITEABLE"]:
            raise ValueError("`lens` must be a writeable C-contiguous array.")
    max_t = get_num_threads()
    avail_threads = max_t if threads is None else min(int(threads), max_t)
    if avail_threads <= 1 or not parallel:
        use_par = False
        num_threads = 1
    elif parallel is True:
        use_par = True
        num_threads = avail_threads
    else:
        use_par = m >= int(parallel)
        num_threads = avail_threads if use_par else 1

    stack = np.empty(n, dtype=np.intp)
    index = np.empty(n, dtype=np.intp)
    if order is None:
        order = np.empty(n, dtype=np.intp)
        preorder_tree(tree, order, index, stack)
    else:
        order = np.ascontiguousarray(order, dtype=np.intp)
        if order.ndim != 1 or order.shape[0] != n:
            raise ValueError(f"`order` must have shape ({n},), got {order.shape}.")
        ref_order = np.empty(n, dtype=np.intp)
        ref_index = np.empty(n, dtype=np.intp)
        preorder_tree(tree, ref_order, ref_index, stack)
        if not np.array_equal(order, ref_order):
            raise ValueError("`order` must equal the preorder traversal of `tree`.")
        index[order] = np.arange(n, dtype=np.intp)

    sizes = np.empty(n, dtype=np.intp)
    deeps = np.empty(n, dtype=np.intp)
    calc_sizes_deeps(tree, order, sizes, deeps)

    ad2 = np.empty((2, n), dtype=np.float64)
    ad3 = np.empty((4, n), dtype=np.float64)

    # Thread-local scratch for O(T * n) exact initialization of (ad2, ad3)
    n_thr = num_threads if use_par else 1
    thr_acc = np.empty((n_thr, 6, n), dtype=np.float64)
    thr_adkl = np.empty((n_thr, n), dtype=np.float64)
    thr_adku = np.empty((n_thr, n), dtype=np.float64)
    thr_anc_buf = np.empty((n_thr, n), dtype=np.intp)
    partial_dots = np.empty(n_thr * 64, dtype=np.float64)
    leaf_nodes = np.empty(m, dtype=np.intp)

    if is_lazy:
        max_tile_bytes = 16 * 1024 * 1024
        tile_rows = max(4, min(64, max_tile_bytes // max(1, m * dtype.itemsize)))
        dm_tile_buf = np.empty((tile_rows, m), dtype=dtype)
    else:
        tile_rows = 0
        dm_tile_buf = None

    def _init_ad23():
        if not is_lazy:
            bal_init_ad2_ad3_dense(
                dm,
                tree,
                order,
                ad2,
                ad3,
                thr_acc,
                thr_adkl,
                thr_adku,
                thr_anc_buf,
                leaf_nodes,
                use_par,
                num_threads,
                True,
            )
        else:
            thr_acc.fill(0.0)
            # Collect leaf nodes and their taxon IDs
            mask_leaf = tree[1:, 0] == 0
            ln = np.flatnonzero(mask_leaf).astype(np.intp) + 1
            lt = tree[ln, 1].astype(np.intp)
            n_l = ln.shape[0]
            a0 = 0
            while a0 < n_l:
                a1 = min(a0 + tile_rows, n_l)
                nt = a1 - a0
                tile_view = dm_tile_buf.ravel()[: nt * m].reshape(nt, m)
                tile = dm.row_block(lt[a0:a1], m, out=tile_view, threads=num_threads)
                bal_init_ad2_ad3_tile(
                    tile,
                    ln[a0:a1],
                    nt,
                    tree,
                    order,
                    thr_acc,
                    thr_adkl,
                    thr_adku,
                    thr_anc_buf,
                    use_par,
                    num_threads,
                    True,
                )
                a0 = a1
            bal_init_ad2_ad3_finalize(thr_acc, ad2, ad3, True)

    _init_ad23()
    init_L = best_L = bal_lengths_d2_f64(lens, ad2, tree)
    if not math.isfinite(init_L) or not np.all(np.isfinite(lens)):
        raise ValueError(
            "Non-finite (NaN or Inf) distance encountered in BNNI input distance matrix. "
            "For alignments with zero-overlap or saturated pairs, pass `max_dist` "
            "(e.g., 1.0 for pdist, 5.0 for DNA JC69/K2P, 20.0 for protein JC20)."
        )

    # Fewer than 4 taxa: no internal edges
    nodes = np.flatnonzero(tree[1:, 0]).astype(np.intp) + 1
    nb = nodes.shape[0]
    if nb == 0:
        if return_stats:
            return tree, lens, {
                "n_swaps": 0,
                "n_rounds": 0,
                "init_L": init_L,
                "final_L": best_L,
            }
        return tree, lens

    gains = np.zeros(nb, dtype=np.float64)
    sides = np.empty(nb, dtype=np.intp)

    # Scratch arrays for exact single-swap O(s_swap * n) update
    npots = np.ldexp(1.0, -np.arange(m + 4, dtype=np.int32))
    tax_small = np.empty(m, dtype=np.intp)
    w_small = np.empty(m, dtype=np.float64)
    w_large_tax = np.empty(m, dtype=np.float64)
    out_large_tax = np.empty(m, dtype=np.float64)
    out_small = np.empty(m, dtype=np.float64)
    anc_nodes = np.empty(m, dtype=np.intp)
    cuz_nodes = np.empty(m, dtype=np.intp)
    tax_diff_buf = np.empty(m, dtype=np.float64)
    node_diff = np.empty(n, dtype=np.float64)
    anc_diff_u = np.empty(m, dtype=np.float64)

    def _apply_one_swap(target: int, side: int):
        small_is_bc, n_small, n_anc = bal_bnni_swap_prep(
            target,
            side,
            tree,
            order,
            index,
            sizes,
            deeps,
            npots,
            tax_small,
            w_small,
            w_large_tax,
            anc_nodes,
            cuz_nodes,
        )
        if not is_lazy:
            bal_bnni_matvec_dense(
                dm,
                tax_small,
                w_small,
                w_large_tax,
                n_small,
                out_large_tax,
                out_small,
                partial_dots,
                use_par,
                num_threads,
            )
        else:
            a0 = 0
            while a0 < n_small:
                a1 = min(a0 + tile_rows, n_small)
                nt = a1 - a0
                tile_view = dm_tile_buf.ravel()[: nt * m].reshape(nt, m)
                tile = dm.row_block(
                    tax_small[a0:a1], m, out=tile_view, threads=num_threads
                )
                bal_bnni_matvec_tile(
                    tile,
                    nt,
                    a0 == 0,
                    w_small[a0:a1],
                    w_large_tax,
                    out_large_tax,
                    out_small[a0:a1],
                    partial_dots,
                    use_par,
                    num_threads,
                )
                a0 = a1

        bal_bnni_swap_finish(
            target,
            side,
            bool(small_is_bc),
            n_small,
            n_anc,
            tax_small,
            out_large_tax,
            out_small,
            anc_nodes,
            cuz_nodes,
            tree,
            order,
            index,
            sizes,
            deeps,
            npots,
            ad2,
            ad3,
            tax_diff_buf,
            node_diff,
            anc_diff_u,
        )
        swap_branches_bnni(target, side, tree, order, index, stack, sizes, deeps)

    tol4 = 4.0 * tol
    n_swaps = 0
    n_rounds = 0

    if batch:
        prev_tree = np.empty_like(tree)
        prev_order = np.empty_like(order)
        prev_sizes = np.empty_like(sizes)
        prev_deeps = np.empty_like(deeps)
        prev_ad2 = np.empty_like(ad2)
        prev_ad3 = np.empty_like(ad3)
        prev_lens = np.empty_like(lens)
        used = np.zeros(n, dtype=np.uint8)

    while True:
        bal_all_swaps_d23(gains, sides, nodes, ad2, ad3, tree, use_par, num_threads)
        branch = int(gains.argmax())
        if float(gains[branch]) <= tol4:
            break

        if not batch:
            target = int(nodes[branch])
            side = int(sides[branch])
            _apply_one_swap(target, side)
            new_L = bal_lengths_d2_f64(lens, ad2, tree)
            if not (best_L - new_L > tol):
                # Roll back via self-inverse swap to guarantee termination
                _apply_one_swap(target, side)
                bal_lengths_d2_f64(lens, ad2, tree)
                break
            best_L = new_L
            n_swaps += 1
            n_rounds += 1
        else:
            # Select maximal greedy batch of vertex-disjoint improving swaps
            cand_idx = np.flatnonzero(gains > tol4)
            if cand_idx.size <= 4:
                # Late rounds with few candidates: exact 1-by-1 is faster than full re-init
                target = int(nodes[branch])
                side = int(sides[branch])
                _apply_one_swap(target, side)
                new_L = bal_lengths_d2_f64(lens, ad2, tree)
                if not (best_L - new_L > tol):
                    _apply_one_swap(target, side)
                    bal_lengths_d2_f64(lens, ad2, tree)
                    break
                best_L = new_L
                n_swaps += 1
                n_rounds += 1
                continue

            # Sort candidates by descending gain
            order_c = cand_idx[np.argsort(-gains[cand_idx], kind="mergesort")]
            used.fill(0)
            chosen: list[tuple[int, int]] = []
            for bi in order_c:
                v = int(nodes[bi])
                p = int(tree[v, 2])
                s = int(tree[v, 3])
                l = int(tree[v, 0])
                r = int(tree[v, 1])
                gp = int(tree[p, 2]) if p != 0 else -1
                if (
                    used[v]
                    or used[p]
                    or used[s]
                    or used[l]
                    or used[r]
                    or (gp >= 0 and used[gp])
                ):
                    continue
                used[v] = used[p] = used[s] = used[l] = used[r] = 1
                if gp >= 0:
                    used[gp] = 1
                chosen.append((v, int(sides[bi])))

            if len(chosen) <= 4:
                target, side = chosen[0]
                _apply_one_swap(target, side)
                new_L = bal_lengths_d2_f64(lens, ad2, tree)
                if not (best_L - new_L > tol):
                    _apply_one_swap(target, side)
                    bal_lengths_d2_f64(lens, ad2, tree)
                    break
                best_L = new_L
                n_swaps += 1
                n_rounds += 1
                continue

            # Save snapshot before applying simultaneous batch
            np.copyto(prev_tree, tree)
            np.copyto(prev_order, order)
            np.copyto(prev_sizes, sizes)
            np.copyto(prev_deeps, deeps)
            np.copyto(prev_ad2, ad2)
            np.copyto(prev_ad3, ad3)
            np.copyto(prev_lens, lens)

            # Decide whether incremental O(sum s_swap * n) updates are cheaper than
            # a full O(n^2) rebuild of (ad2, ad3). In lazy mode, `_init_ad23()` evaluates
            # m - 1 full rows (m*(m-1) pairs) vs. 0.5*m^2 in dense mode, so raise the
            # switch-over threshold to 0.85 * m for lazy providers.
            est_inc_rows = 0
            for v, side in chosen:
                n_bc = (int(sizes[tree[v, 3]]) + int(sizes[tree[v, side]]) + 2) >> 1
                est_inc_rows += min(n_bc, m - n_bc)

            rebuild_thresh = (m * 17) // 20 if is_lazy else (m >> 1)
            if est_inc_rows < rebuild_thresh:
                for v, side in chosen:
                    _apply_one_swap(v, side)
            else:
                # Apply all disjoint topology swaps directly (rebuilding preorder once)
                for v, side in chosen:
                    c1 = int(tree[v, side])
                    c2 = int(tree[v, 1 - side])
                    p = int(tree[v, 2])
                    s = int(tree[v, 3])
                    if tree[p, 0] == s:
                        tree[p, 0] = c1
                    else:
                        tree[p, 1] = c1
                    tree[v, side] = s
                    tree[v, 3] = c1
                    tree[c1, 2] = p
                    tree[c1, 3] = v
                    tree[s, 2] = v
                    tree[s, 3] = c2
                    tree[c2, 3] = s

                preorder_tree(tree, order, index, stack)
                calc_sizes_deeps(tree, order, sizes, deeps)
                _init_ad23()
            new_L = bal_lengths_d2_f64(lens, ad2, tree)

            if not (best_L - new_L > tol):
                # Batch overshot: roll back and fall back to exact #1 single swap
                np.copyto(tree, prev_tree)
                np.copyto(order, prev_order)
                index[order] = np.arange(n, dtype=np.intp)
                np.copyto(sizes, prev_sizes)
                np.copyto(deeps, prev_deeps)
                np.copyto(ad2, prev_ad2)
                np.copyto(ad3, prev_ad3)
                np.copyto(lens, prev_lens)

                target, side = chosen[0]
                _apply_one_swap(target, side)
                new_L = bal_lengths_d2_f64(lens, ad2, tree)
                if not (best_L - new_L > tol):
                    _apply_one_swap(target, side)
                    bal_lengths_d2_f64(lens, ad2, tree)
                    break
                best_L = new_L
                n_swaps += 1
                n_rounds += 1
            else:
                best_L = new_L
                n_swaps += len(chosen)
                n_rounds += 1

    if return_stats:
        return tree, lens, {
            "n_swaps": n_swaps,
            "n_rounds": n_rounds,
            "init_L": init_L,
            "final_L": best_L,
        }
    return tree, lens


def bnni_dfree(
    tree,
    dm,
    neg_as_zero: bool = True,
    tol: float = 1e-7,
    batch: bool = False,
    parallel: bool | int = 500,
    threads: int | None = None,
    return_stats: bool = False,
):
    """High-level Delta-Free Exact BNNI returning `skbio.TreeNode`.

    Accepts `skbio.DistanceMatrix` (dense or condensed) or `LazyDistanceMatrix`.
    """
    from skbio.tree._me import _root_from_treenode, _to_treenode

    if isinstance(dm, LazyDistanceMatrix):
        dm_in = dm
        ids = dm.ids
        dtype = dm.dtype
    elif getattr(dm, "_flags", {}).get("CONDENSED", False):
        dm_in = LazyDistanceMatrix.from_condensed(dm.data, layout="upper", ids=dm.ids)
        ids = dm.ids
        dtype = dm_in.dtype
    else:
        dm_in = dm.data
        ids = dm.ids
        dtype = dm.dtype

    tree_arr = _root_from_treenode(tree, ids)
    order = np.arange(tree_arr.shape[0], dtype=np.intp)
    lens = np.empty(tree_arr.shape[0], dtype=dtype)

    res = _bnni_dfree(
        dm_in,
        tree_arr,
        order=order,
        lens=lens,
        tol=tol,
        batch=batch,
        parallel=parallel,
        threads=threads,
        return_stats=return_stats,
    )
    if return_stats:
        tree_arr, lens, stats = res
    else:
        tree_arr, lens = res

    if neg_as_zero:
        lens[lens < 0] = 0.0

    tn = _to_treenode(tree_arr, ids, lens, unroot=True)
    if return_stats:
        return tn, stats
    return tn
