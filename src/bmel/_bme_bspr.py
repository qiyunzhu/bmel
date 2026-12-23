"""Delta-Free Heavy-Light Exact BSPR (Option B) & Radius-r Bounded BSPR (Option A).

Completely eliminates the O(n^2) `adm` matrix of FastME 2.0 and `skbio.tree.spr()`
via a two-pass O(n log n)-RAM, O(n^2)-time/round engine:
  - Pass 1 (Sethi-Ullman Heavy-Light Bottom-Up): evaluates all spine SPR moves
    using strictly <= floor(log2(m)) + 2 row buffers per thread (1x leaf-row read).
  - Pass 2 (Preorder Top-Down `row_up` + Exact Disjoint-Pair Matvec): evaluates
    all intra-clade downward SPR moves in O(n) RAM and exact m*(m-1)/2 pair reads.

Supports:
  - Option B (`max_dist=None`): 100% exact unbounded Balanced SPR (Hordijk &
    Gascuel 2005; Lefort et al. 2015), mathematically equivalent to FastME 2.0
    and `skbio.tree.spr(balanced=True)` when `batch=False`.
  - Option A (`max_dist=r`): Radius-r bounded BSPR (following Hordijk & Gascuel
    2005, §6 `MAX_DIST`), plus direct zero-read search on Phase 2's sparse Delta_R
    hash table when `R >= r + 2`.
  - Execution modes: `batch=False` (exact steepest descent, 1 move per round)
    and `batch=True` (simultaneous collision-free improving moves per round,
    extending Guindon & Gascuel 2003 / PhyML with an exact float64 rollback guard
    and single-move fallback).
"""

from __future__ import annotations

import heapq
import math

import numpy as np

from ._c_bnni import (
    bal_init_ad2_ad3_dense,
    bal_init_ad2_ad3_finalize,
    bal_init_ad2_ad3_tile,
    bal_lengths_d2_f64,
    preorder_tree,
)
from ._c_bspr import (
    delta_r_bspr_search,
    get_num_threads,
    hl_bspr_pass1_clade_tile,
    hl_bspr_pass1_dense,
    hl_bspr_pass1_skel_combine,
    hl_bspr_pass2_dense,
    init_row_up_root,
    pass2_lazy_finish_node,
    pass2_lazy_matvec_tile,
    pass2_lazy_prep_node,
    precompute_ad2_and_dv,
    reindex_preorder,
    spr_apply,
)
from ._lazy_dm import LazyDistanceMatrix, _as_c_symmetric


def _parse_tol(tol: float) -> float:
    if isinstance(tol, (bool, np.bool_)):
        raise TypeError("`tol` must be a non-negative number.")
    val = float(tol)
    if not (math.isfinite(val) and val >= 0.0):
        raise ValueError(f"`tol` must be a non-negative finite number, got {tol!r}.")
    return val


def _partition_clades_bounded(
    tree: np.ndarray,
    sizes: np.ndarray,
    max_clades: int,
    min_clade_size: int = 15,
):
    """Split root 0 top-down by largest clade into at most `max_clades` disjoint clades.

    Guarantees `len(clade_roots) <= max_clades` on EVERY tree topology (including
    comb trees!), so `clade_rows` is strictly bounded by `max_clades * N`.
    Returns `(clade_roots, skel_preorder, skel_postorder)`.
    """
    if max_clades <= 1 or sizes[0] <= min_clade_size:
        return (
            np.array([0], dtype=np.intp),
            np.empty(0, dtype=np.intp),
            np.empty(0, dtype=np.intp),
        )

    # Max-heap of (-size, node_id)
    heap: list[tuple[int, int]] = [(-int(sizes[0]), 0)]
    skel_pre: list[int] = []
    while len(heap) < max_clades:
        neg_sz, u = heap[0]
        if -neg_sz <= min_clade_size or tree[u, 0] == 0:
            break
        heapq.heappop(heap)
        skel_pre.append(u)
        lft = int(tree[u, 0])
        rgt = int(tree[u, 1])
        heapq.heappush(heap, (-int(sizes[lft]), lft))
        heapq.heappush(heap, (-int(sizes[rgt]), rgt))

    # Preorder-indexed tree -> sorting by node ID gives exact preorder!
    skel_pre.sort()
    clade_roots = sorted(u for _, u in heap)
    skel_pre_arr = np.array(skel_pre, dtype=np.intp)
    skel_post_arr = skel_pre_arr[::-1].copy()
    return np.array(clade_roots, dtype=np.intp), skel_pre_arr, skel_post_arr


def _select_disjoint_spr_batch(
    tree: np.ndarray,
    deeps: np.ndarray,
    best_dls: np.ndarray,
    best_prunes: np.ndarray,
    best_dirs: np.ndarray,
    best_regs: np.ndarray,
    tol4: float,
) -> list[tuple[float, int, int, int]]:
    """Greedily select a collision-free batch of improving SPR moves.

    Locks the full path between `prune` and `regraft` plus all 1-hop neighbors
    (parent, sibling, children, and root children if root 0 is touched), ensuring
    that applying moves sequentially in place reads/writes strictly disjoint tree
    pointers.
    """
    n = tree.shape[0]
    cand_pars = np.flatnonzero(best_dls < -tol4)
    if cand_pars.size == 0:
        return []

    # Sort by most negative dl first (stable mergesort -> deterministic tie break)
    order_c = cand_pars[np.argsort(best_dls[cand_pars], kind="mergesort")]
    locked = np.zeros(n, dtype=np.uint8)
    chosen: list[tuple[float, int, int, int]] = []

    for par in order_c:
        dl = float(best_dls[par])
        prune = int(best_prunes[par])
        pdir = int(best_dirs[par])
        regraft = int(best_regs[par])

        # Trace path between `prune` and `regraft` via parent pointers + depths
        path_nodes: list[int] = []
        u = prune
        v = regraft
        du = int(deeps[u])
        dv = int(deeps[v])
        while du > dv:
            path_nodes.append(u)
            u = int(tree[u, 2])
            du -= 1
        while dv > du:
            path_nodes.append(v)
            v = int(tree[v, 2])
            dv -= 1
        while u != v:
            path_nodes.append(u)
            path_nodes.append(v)
            u = int(tree[u, 2])
            v = int(tree[v, 2])
        path_nodes.append(u)  # LCA

        # Build footprint: path + 1-hop neighbors (parent, sibling, children)
        # plus children of sib(prune) if par(prune) == 0, and root children if 0 touched.
        footprint: list[int] = []
        collision = False
        for w in path_nodes:
            if locked[w]:
                collision = True
                break
            footprint.append(w)
            p_w = int(tree[w, 2])
            s_w = int(tree[w, 3])
            l_w = int(tree[w, 0])
            r_w = int(tree[w, 1])
            for nb in (p_w, s_w):
                if locked[nb]:
                    collision = True
                    break
                footprint.append(nb)
            if collision:
                break
            if l_w != 0:
                if locked[l_w] or locked[r_w]:
                    collision = True
                    break
                footprint.append(l_w)
                footprint.append(r_w)
        if collision:
            continue

        # Extra safety when down-pruning child of root or regrafting onto root
        if pdir == 0:
            par_p = int(tree[prune, 2])
            if par_p == 0:
                sib_p = int(tree[prune, 3])
                sl = int(tree[sib_p, 0])
                sr = int(tree[sib_p, 1])
                if sl != 0 and (locked[sl] or locked[sr]):
                    continue
                if sl != 0:
                    footprint.append(sl)
                    footprint.append(sr)
            else:
                gp = int(tree[par_p, 2])
                ps = int(tree[par_p, 3])
                if locked[gp] or locked[ps]:
                    continue
                footprint.append(gp)
                footprint.append(ps)
            if regraft == 0:
                l0 = int(tree[0, 0])
                r0 = int(tree[0, 1])
                if locked[l0] or locked[r0]:
                    continue
                footprint.append(l0)
                footprint.append(r0)

        for w in footprint:
            locked[w] = 1
        chosen.append((dl, prune, pdir, regraft))

    return chosen


def _bspr_dfree(
    dm: np.ndarray | LazyDistanceMatrix,
    tree: np.ndarray,
    order: np.ndarray | None = None,
    lens: np.ndarray | None = None,
    max_dist: int | None = None,
    tol: float = 1e-7,
    batch: bool = False,
    parallel: bool | int = 500,
    threads: int | None = None,
    max_rounds: int | None = None,
    delta_r_init: tuple | None = None,
    return_stats: bool = False,
):
    """Run Delta-Free Heavy-Light Exact BSPR (Option B) or Radius-r BSPR (Option A).

    Parameters
    ----------
    dm : ndarray of shape (m, m) or LazyDistanceMatrix
        Symmetric pairwise distance matrix or matrix-free distance provider.
    tree : ndarray of shape (2m - 3, 4), int
        Flattened tree topology array, modified in place.
    order : ndarray of shape (2m - 3,), int, optional
        Preorder traversal array, modified in place.
    lens : ndarray of shape (2m - 3,), dtype, optional
        Output array for estimated balanced branch lengths.
    max_dist : int, optional
        Maximum SPR regraft topological distance `r` (None or 0 = Option B: 100%
        exact unbounded BSPR; `r >= 1` = Option A: Radius-r bounded BSPR).
    tol : float, default=1e-7
        Minimum strict decrease in float64 total balanced tree length required
        to accept a move.
    batch : bool, default=False
        If False, exact steepest descent (1 move per round; mathematically
        equivalent to FastME 2.0 & `skbio.tree.spr(balanced=True)` when
        `max_dist=None`). If True, apply all collision-free improving SPR moves
        per round with exact float64 rollback and single-move fallback.
    parallel : bool or int, default=500
        Taxon count threshold for OpenMP parallelization.
    threads : int, optional
        Explicit OpenMP thread count cap.
    max_rounds : int, optional
        Optional cap on number of SPR rounds (None = run to full convergence).
    delta_r_init : tuple `(keys, vals, ad2, R)`, optional
        Optional prebuilt sparse Delta_R hash table from Phase 2 (`_bme_radius_r`)
        for zero-read Round 1 search when `max_dist <= R - 2`.
    return_stats : bool, default=False
        If True, also return a dict with `n_moves`, `n_rounds`, `init_L`, `final_L`.

    Returns
    -------
    tree : ndarray of shape (2m - 3, 4), int
    lens : ndarray of shape (2m - 3,), dtype
    stats : dict (only if `return_stats=True`)
    """
    tol = _parse_tol(tol)
    r_cap = 0 if max_dist is None else int(max_dist)
    if r_cap < 0:
        raise ValueError(f"`max_dist` must be None or >= 0, got {r_cap}.")
    if max_rounds is not None and int(max_rounds) < 0:
        raise ValueError(f"`max_rounds` must be None or >= 0, got {max_rounds}.")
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
        raise ValueError(f"BSPR requires at least 3 taxa, got {m}.")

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

    n_thr = num_threads if use_par else 1
    stack = np.empty(n, dtype=np.intp)
    tmp_tree = np.empty_like(tree)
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

    # Validate delta_r_init usability before reindexing
    use_delta_r_once = False
    delta_r_exact = False
    if delta_r_init is not None:
        _, _, _, R_dr = delta_r_init
        if R_dr < 3:
            raise ValueError(f"Delta_R radius R={R_dr} must be >= 3 for BSPR.")
        delta_r_exact = R_dr >= m - 1
        # Only use Delta_R for Round 1 when it covers the full requested search radius
        use_delta_r_once = delta_r_exact or (r_cap > 0 and r_cap <= R_dr - 2)

    # Preorder-reindex so order[i] == index[i] == i (skip if already preordered and using delta_r_init)
    arange_n = np.arange(n, dtype=np.intp)
    if not use_delta_r_once:
        if np.array_equal(order, arange_n):
            index[:] = arange_n
        else:
            reindex_preorder(tree, order, tmp_tree, index)

    ad2 = np.empty((2, n), dtype=np.float64)
    ad3_dummy = np.empty((1, 1), dtype=np.float64)
    dv1_sub = np.empty(n, dtype=np.float64)
    dv2_sub = np.empty(n, dtype=np.float64)
    sizes = np.empty(n, dtype=np.intp)
    deeps = np.empty(n, dtype=np.intp)
    npots = np.ldexp(1.0, -np.arange(m + 4, dtype=np.int32))

    # Scratch for exact O(T * n) ad2-only computation (3x smaller than ad2+ad3!)
    thr_acc = np.empty((n_thr, 2, n), dtype=np.float64)
    thr_adkl = np.empty((n_thr, n), dtype=np.float64)
    thr_adku = np.empty((n_thr, n), dtype=np.float64)
    thr_anc_buf_init = np.empty((n_thr, n), dtype=np.intp)
    leaf_nodes = np.empty(m, dtype=np.intp)

    if is_lazy:
        max_tile_bytes = 16 * 1024 * 1024
        tile_rows = max(4, min(64, max_tile_bytes // max(1, m * dtype.itemsize)))
        max_tile_elems = max(tile_rows * m, max_tile_bytes // dtype.itemsize)
        dm_tile_buf = np.empty(max_tile_elems, dtype=dtype)
        dm_row0_buf = np.empty(m, dtype=dtype)
    else:
        max_tile_bytes = 0
        tile_rows = 0
        max_tile_elems = 0
        dm_tile_buf = None
        dm_row0_buf = None

    def _compute_ad2_and_L() -> float:
        if not is_lazy:
            bal_init_ad2_ad3_dense(
                dm,
                tree,
                order,
                ad2,
                ad3_dummy,
                thr_acc,
                thr_adkl,
                thr_adku,
                thr_anc_buf_init,
                leaf_nodes,
                use_par,
                num_threads,
                False,
            )
        else:
            thr_acc.fill(0.0)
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
                    thr_anc_buf_init,
                    use_par,
                    num_threads,
                    False,
                )
                a0 = a1
            bal_init_ad2_ad3_finalize(thr_acc, ad2, ad3_dummy, False)
        precompute_ad2_and_dv(ad2, tree, order, dv1_sub, dv2_sub, sizes, deeps)
        return bal_lengths_d2_f64(lens, ad2, tree)

    if delta_r_exact:
        _, _, ad2_in, _ = delta_r_init
        ad2[:] = ad2_in
        precompute_ad2_and_dv(ad2, tree, order, dv1_sub, dv2_sub, sizes, deeps)
        init_L = best_L = bal_lengths_d2_f64(lens, ad2, tree)
    else:
        init_L = best_L = _compute_ad2_and_L()

    if not math.isfinite(init_L) or not np.all(np.isfinite(lens)):
        raise ValueError(
            "Non-finite (NaN or Inf) distance encountered in BSPR input distance matrix. "
            "For alignments with zero-overlap or saturated pairs, pass `max_dist` "
            "(e.g., 1.0 for pdist, 5.0 for DNA JC69/K2P, 20.0 for protein JC20)."
        )

    if m < 4:
        if return_stats:
            return tree, lens, {
                "n_moves": 0,
                "n_rounds": 0,
                "init_L": init_L,
                "final_L": best_L,
            }
        return tree, lens

    # Scratch for Heavy-Light Pass 1 & Pass 2 (strictly O(n log n) RAM!)
    pool_slots = math.ceil(math.log2(max(2, m))) + 4
    max_clades = max(1, 4 * n_thr) if use_par else 1

    if not is_lazy:
        thr_row_pools = np.empty((n_thr, pool_slots, n), dtype=np.float64)
        clade_rows = np.empty((max_clades, n), dtype=np.float64)
        clade_id_of_node = np.empty(n, dtype=np.intp)
        thr_rec_node = np.empty((n_thr, n), dtype=np.intp)
        thr_rec_state = np.empty((n_thr, n), dtype=np.intp)
        thr_slot_stk = np.empty((n_thr, pool_slots + 2), dtype=np.intp)
        thr_anc_buf = np.empty((n_thr, n), dtype=np.intp)
        thr_l_nodes = np.empty((n_thr, m), dtype=np.intp)
        thr_l_taxa = np.empty((n_thr, m), dtype=np.intp)
        thr_l_w = np.empty((n_thr, m), dtype=np.float64)
        thr_r_nodes = np.empty((n_thr, m), dtype=np.intp)
        thr_r_taxa = np.empty((n_thr, m), dtype=np.intp)
        thr_r_w = np.empty((n_thr, m), dtype=np.float64)
    else:
        # Lazy mode uses ONE shared O(n log n) pool (parallelism happens inside dm.row_block!)
        lazy_sub_pool = np.empty((pool_slots, n), dtype=np.float64)
        lazy_skel_pool = np.empty((pool_slots, n), dtype=np.float64)
        leaf_to_tile = np.empty(n, dtype=np.intp)
        rec_node_1 = np.empty(n, dtype=np.intp)
        rec_state_1 = np.empty(n, dtype=np.intp)
        slot_stk_1 = np.empty(pool_slots + 2, dtype=np.intp)
        anc_buf_1 = np.empty(n, dtype=np.intp)
        small_nodes = np.empty(m, dtype=np.intp)
        small_taxa = np.empty(m, dtype=np.intp)
        small_w = np.empty(m, dtype=np.float64)
        large_nodes = np.empty(m, dtype=np.intp)
        large_taxa = np.empty(m, dtype=np.intp)
        large_w = np.empty(m, dtype=np.float64)

    n_thr_stk = n_thr if (not is_lazy or use_delta_r_once) else 1
    thr_stk_node = np.empty((n_thr_stk, n), dtype=np.intp)
    thr_stk_dap = np.empty((n_thr_stk, n), dtype=np.float64)
    thr_stk_dl = np.empty((n_thr_stk, n), dtype=np.float64)
    thr_stk_w = np.empty((n_thr_stk, n), dtype=np.float64)
    thr_stk_step = np.empty((n_thr_stk, n), dtype=np.intp)

    row_up = np.empty(n, dtype=np.float64)
    sib_vec = np.empty(n, dtype=np.float64)

    best_dls = np.empty(n, dtype=np.float64)
    best_prunes = np.empty(n, dtype=np.intp)
    best_dirs = np.empty(n, dtype=np.intp)
    best_regs = np.empty(n, dtype=np.intp)

    prev_tree = np.empty_like(tree)
    prev_order = np.empty_like(order)
    prev_lens = np.empty_like(lens)

    def _run_search_dense():
        best_dls.fill(0.0)
        best_prunes.fill(0)
        best_dirs.fill(0)
        best_regs.fill(0)

        clade_roots, skel_pre, skel_post = _partition_clades_bounded(
            tree, sizes, max_clades
        )
        for ci, cr in enumerate(clade_roots):
            clade_id_of_node[cr] = ci

        # Pass 1: Sethi-Ullman Heavy-Light Bottom-Up (all spine moves)
        hl_bspr_pass1_dense(
            dm,
            tree,
            sizes,
            ad2,
            dv1_sub,
            dv2_sub,
            r_cap,
            clade_roots,
            skel_post,
            clade_id_of_node,
            thr_row_pools,
            clade_rows,
            thr_rec_node,
            thr_rec_state,
            thr_slot_stk,
            thr_anc_buf,
            thr_stk_node,
            thr_stk_dap,
            thr_stk_dl,
            thr_stk_w,
            thr_stk_step,
            best_dls,
            best_prunes,
            best_dirs,
            best_regs,
            use_par,
            num_threads,
        )

        # Pass 2: Preorder Top-Down `row_up` + Exact Disjoint-Pair Matvec (all intra-clade moves)
        init_row_up_root(dm[0], tree, row_up)
        hl_bspr_pass2_dense(
            dm,
            tree,
            sizes,
            deeps,
            npots,
            ad2,
            dv1_sub,
            dv2_sub,
            r_cap,
            skel_pre,
            clade_roots,
            row_up,
            sib_vec,
            thr_l_nodes,
            thr_l_taxa,
            thr_l_w,
            thr_r_nodes,
            thr_r_taxa,
            thr_r_w,
            thr_stk_node,
            thr_stk_dap,
            thr_stk_dl,
            thr_stk_w,
            thr_stk_step,
            best_dls,
            best_prunes,
            best_dirs,
            best_regs,
            use_par,
            num_threads,
        )

    def _run_search_lazy():
        best_dls.fill(0.0)
        best_prunes.fill(0)
        best_dirs.fill(0)
        best_regs.fill(0)

        # Pass 1 (lazy): Sethi-Ullman over super-tree of small clades (<= tile_rows leaves each)
        max_clade_nodes = 2 * tile_rows - 1
        rec_stk: list[list[int]] = [[0, 0]]
        slot_stk_py: list[int] = []
        next_slot = 0

        while rec_stk:
            u, st = rec_stk[-1]
            if sizes[u] <= max_clade_nodes or tree[u, 0] == 0:
                rec_stk.pop()
                # Fetch all <= tile_rows leaf rows of clade u in one parallel call
                u_end = u + int(sizes[u])
                sub_tree = tree[u:u_end]
                loc_leaves = np.flatnonzero(sub_tree[:, 0] == 0) + u
                loc_taxa = tree[loc_leaves, 1].astype(np.intp)
                nt = loc_leaves.shape[0]
                for ti_idx, lnode in enumerate(loc_leaves):
                    leaf_to_tile[lnode] = ti_idx
                tile_view = dm_tile_buf.ravel()[: nt * m].reshape(nt, m)
                tile = dm.row_block(loc_taxa, m, out=tile_view, threads=num_threads)

                sl = next_slot
                next_slot += 1
                hl_bspr_pass1_clade_tile(
                    u,
                    tile,
                    leaf_to_tile,
                    tree,
                    sizes,
                    ad2,
                    dv1_sub,
                    dv2_sub,
                    r_cap,
                    lazy_sub_pool,
                    rec_node_1,
                    rec_state_1,
                    slot_stk_1,
                    anc_buf_1,
                    thr_stk_node[0],
                    thr_stk_dap[0],
                    thr_stk_dl[0],
                    thr_stk_w[0],
                    thr_stk_step[0],
                    best_dls,
                    best_prunes,
                    best_dirs,
                    best_regs,
                    lazy_skel_pool[sl],
                )
                slot_stk_py.append(sl)
                continue

            lft = int(tree[u, 0])
            rgt = int(tree[u, 1])
            heavy, light = (lft, rgt) if sizes[lft] >= sizes[rgt] else (rgt, lft)
            if st == 0:
                rec_stk[-1][1] = 1
                rec_stk.append([heavy, 0])
            elif st == 1:
                rec_stk[-1][1] = 2
                rec_stk.append([light, 0])
            else:
                rec_stk.pop()
                s_light = slot_stk_py.pop()
                s_heavy = slot_stk_py[-1]
                next_slot -= 1
                if heavy == lft:
                    row_l = lazy_skel_pool[s_heavy]
                    row_r = lazy_skel_pool[s_light]
                else:
                    row_l = lazy_skel_pool[s_light]
                    row_r = lazy_skel_pool[s_heavy]
                hl_bspr_pass1_skel_combine(
                    u,
                    tree,
                    sizes,
                    ad2,
                    dv1_sub,
                    dv2_sub,
                    r_cap,
                    row_l,
                    row_r,
                    thr_stk_node[0],
                    thr_stk_dap[0],
                    thr_stk_dl[0],
                    thr_stk_w[0],
                    thr_stk_step[0],
                    best_dls,
                    best_prunes,
                    best_dirs,
                    best_regs,
                )
                if heavy != lft:
                    # hl_bspr_pass1_skel_combine wrote combined row into row_l (= s_light);
                    # move into s_heavy so stack invariant holds
                    np.copyto(lazy_skel_pool[s_heavy], lazy_skel_pool[s_light])

        # Pass 2 (lazy): Preorder top-down `row_up` + exact cross-block matvec
        # Evaluates strictly C(m-1, 2) pairs across all internal nodes (vs O(m^2 log m))!
        row0 = dm.row_prefix(0, m, out=dm_row0_buf, threads=num_threads)
        init_row_up_root(row0, tree, row_up)
        for par in range(n):
            if tree[par, 0] == 0:
                continue
            _, ns, nl = pass2_lazy_prep_node(
                par,
                tree,
                sizes,
                deeps,
                npots,
                small_nodes,
                small_taxa,
                small_w,
                large_nodes,
                large_taxa,
                large_w,
            )
            if ns == 1 and nl == 1:
                # Cherry fast path: single O(1) scalar distance lookup (zero OpenMP overhead)
                d_val = float(dm[int(small_taxa[0]), int(large_taxa[0])])
                sib_vec[large_nodes[0]] = small_w[0] * d_val
                sib_vec[small_nodes[0]] = large_w[0] * d_val
            else:
                tile_rows_nl = max(1, min(64, max_tile_elems // max(1, nl)))
                large_cols = large_taxa[:nl]
                col_dm_large = (
                    dm.subset(large_cols, materialize_limit=0)
                    if ns > tile_rows_nl
                    else None
                )
                a0 = 0
                while a0 < ns:
                    a1 = min(a0 + tile_rows_nl, ns)
                    nt = a1 - a0
                    tile_view = dm_tile_buf[: nt * nl].reshape(nt, nl)
                    tile = dm.cross_block(
                        small_taxa[a0:a1],
                        large_cols,
                        col_dm=col_dm_large,
                        out=tile_view,
                        threads=num_threads,
                    )
                    pass2_lazy_matvec_tile(
                        tile,
                        nt,
                        a0 == 0,
                        small_nodes[a0:a1],
                        small_w[a0:a1],
                        large_nodes,
                        large_w,
                        nl,
                        sib_vec,
                    )
                    a0 = a1
            pass2_lazy_finish_node(
                par,
                tree,
                sizes,
                ad2,
                dv1_sub,
                dv2_sub,
                r_cap,
                row_up,
                sib_vec,
                thr_stk_node[0],
                thr_stk_dap[0],
                thr_stk_dl[0],
                thr_stk_w[0],
                thr_stk_step[0],
                best_dls,
                best_prunes,
                best_dirs,
                best_regs,
            )

    tol4 = 4.0 * tol
    n_moves = 0
    n_rounds = 0

    while True:
        if max_rounds is not None and n_rounds >= max_rounds:
            break

        if use_delta_r_once:
            keys_dr, vals_dr, _, R_dr = delta_r_init
            r_eff = R_dr - 2 if r_cap == 0 else min(r_cap, R_dr - 2)
            best_dls.fill(0.0)
            best_prunes.fill(0)
            best_dirs.fill(0)
            best_regs.fill(0)
            int_nodes = np.flatnonzero(tree[:, 0]).astype(np.intp)
            delta_r_bspr_search(
                keys_dr,
                vals_dr,
                ad2,
                tree,
                dv1_sub,
                dv2_sub,
                int_nodes,
                r_eff,
                thr_stk_node,
                thr_stk_dap,
                thr_stk_dl,
                thr_stk_w,
                thr_stk_step,
                best_dls,
                best_prunes,
                best_dirs,
                best_regs,
                use_par,
                num_threads,
            )
            use_delta_r_once = False
        elif not is_lazy:
            _run_search_dense()
        else:
            _run_search_lazy()

        # Global best move (deterministic lowest parent ID tie-break)
        best_par = int(np.argmin(best_dls))
        best_dl = float(best_dls[best_par]) * 0.25
        if best_dl >= -tol:
            break

        np.copyto(prev_tree, tree)
        np.copyto(prev_order, order)
        np.copyto(prev_lens, lens)

        if not batch:
            prune = int(best_prunes[best_par])
            pdir = int(best_dirs[best_par])
            regraft = int(best_regs[best_par])
            spr_apply(prune, pdir, regraft, tree, order, stack)
            reindex_preorder(tree, order, tmp_tree, index)
            new_L = _compute_ad2_and_L()
            if not (best_L - new_L > tol):
                np.copyto(tree, prev_tree)
                np.copyto(order, prev_order)
                np.copyto(lens, prev_lens)
                break
            best_L = new_L
            n_moves += 1
            n_rounds += 1
        else:
            chosen = _select_disjoint_spr_batch(
                tree, deeps, best_dls, best_prunes, best_dirs, best_regs, tol4
            )
            if not chosen:
                break

            n_ch = len(chosen)
            for idx_m, (_, prune, pdir, regraft) in enumerate(chosen):
                spr_apply(
                    prune,
                    pdir,
                    regraft,
                    tree,
                    order,
                    stack,
                    rebuild_order=(idx_m == n_ch - 1),
                )
            reindex_preorder(tree, order, tmp_tree, index)
            new_L = _compute_ad2_and_L()

            if not (best_L - new_L > tol):
                # Batch overshot: roll back and fall back to exact #1 single move
                np.copyto(tree, prev_tree)
                np.copyto(order, prev_order)
                np.copyto(lens, prev_lens)

                _, prune, pdir, regraft = chosen[0]
                spr_apply(prune, pdir, regraft, tree, order, stack)
                reindex_preorder(tree, order, tmp_tree, index)
                new_L = _compute_ad2_and_L()
                if not (best_L - new_L > tol):
                    np.copyto(tree, prev_tree)
                    np.copyto(order, prev_order)
                    np.copyto(lens, prev_lens)
                    break
                best_L = new_L
                n_moves += 1
                n_rounds += 1
            else:
                best_L = new_L
                n_moves += len(chosen)
                n_rounds += 1

    if return_stats:
        return tree, lens, {
            "n_moves": n_moves,
            "n_rounds": n_rounds,
            "init_L": init_L,
            "final_L": best_L,
            "max_dist": max_dist,
            "batch": batch,
        }
    return tree, lens


def bspr_dfree(
    tree,
    dm,
    max_dist: int | None = None,
    neg_as_zero: bool = True,
    tol: float = 1e-7,
    batch: bool = False,
    parallel: bool | int = 500,
    threads: int | None = None,
    max_rounds: int | None = None,
    return_stats: bool = False,
):
    """High-level Delta-Free Heavy-Light Exact BSPR / Radius-r BSPR returning `skbio.TreeNode`.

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

    res = _bspr_dfree(
        dm_in,
        tree_arr,
        order=order,
        lens=lens,
        max_dist=max_dist,
        tol=tol,
        batch=batch,
        parallel=parallel,
        threads=threads,
        max_rounds=max_rounds,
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
