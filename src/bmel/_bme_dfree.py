"""Delta-Free Exact Balanced Minimum Evolution (BME) tree reconstruction.

Mirrors the API and flattened array conventions of `skbio.tree._me._bme`, while
completely eliminating the O(n^2) `adm` matrix (using only O(n) working memory)
and achieving O(n^2) average-case time on Yule-Harding trees.

Supports both dense C-contiguous 2D `ndarray` inputs (zero-copy fast path) and
matrix-free `LazyDistanceMatrix` providers (bit-packed MSA, condensed 1D, features,
or generic Python callables) using strictly O(n) bounded scratch memory.
"""

from __future__ import annotations

import math

import numpy as np

from ._c_bme_dfree import (
    bal_ad2_insert_dfree,
    bal_ad2_matvec_tile,
    bal_ad2_step3_finish_reg,
    bal_ad2_step3_finish_root,
    bal_ad2_step3_prep,
    bal_lengths_d2,
    bal_step12_fused,
    bal_step12_fused_row,
    get_num_threads,
    insert_taxon,
)
from ._c_bnni import (
    bal_init_ad2_ad3_dense,
    bal_init_ad2_ad3_finalize,
    bal_init_ad2_ad3_tile,
    bal_lengths_d2_f64,
    calc_sizes_deeps,
    preorder_tree,
)
from ._lazy_dm import LazyDistanceMatrix, _as_c_symmetric


def _compute_tree_ad2(
    dm: np.ndarray | LazyDistanceMatrix,
    tree: np.ndarray,
    order: np.ndarray | None = None,
    *,
    parallel: bool | int = 500,
    threads: int | None = None,
):
    """Compute exact ``ad2`` and balanced branch lengths for an existing binary tree.

    Supports dense 2D ``ndarray`` (whose leading ``B x B`` block matches the
    ``B = (tree.shape[0] + 3) // 2`` taxa in ``tree``) or ``LazyDistanceMatrix``.

    Returns
    -------
    ad2 : ndarray of shape (2, n), dtype
    lens : ndarray of shape (n,), dtype
    total_L : float
        Exact ``float64`` sum of balanced branch lengths.
    order : ndarray of shape (n,), intp
    sizes : ndarray of shape (n,), intp
    deeps : ndarray of shape (n,), intp
    """
    if threads is not None and int(threads) < 1:
        raise ValueError(f"`threads` must be a positive integer, got {threads!r}.")
    is_lazy = isinstance(dm, LazyDistanceMatrix)
    if is_lazy and dm.is_dense:
        dm = dm._state["data"]
        is_lazy = False

    if is_lazy:
        dtype = dm.dtype
        m_dm = len(dm)
    else:
        dm = np.asarray(dm)
        if dm.ndim != 2 or dm.shape[0] != dm.shape[1]:
            raise ValueError(
                f"Distance matrix must be square 2D, got shape {dm.shape}."
            )
        dm = _as_c_symmetric(dm)
        dtype = dm.dtype
        m_dm = dm.shape[0]
        if m_dm > 0 and not np.all(np.isfinite(dm.diagonal())):
            raise ValueError("Non-finite distance encountered on distance matrix diagonal.")

    tree = np.ascontiguousarray(tree, dtype=np.intp)
    n = int(tree.shape[0])
    if n < 3 or (n + 3) % 2 != 0:
        raise ValueError(f"Invalid flattened binary tree node count {n}.")
    B = (n + 3) // 2
    if B > m_dm:
        raise ValueError(f"Tree has {B} taxa, but distance matrix has only {m_dm}.")

    max_t = get_num_threads()
    avail_threads = max_t if threads is None else min(int(threads), max_t)
    if avail_threads <= 1 or not parallel:
        use_par = False
        num_threads = 1
    elif parallel is True:
        use_par = True
        num_threads = avail_threads
    else:
        use_par = B >= int(parallel)
        num_threads = avail_threads if use_par else 1

    if order is None:
        order = np.empty(n, dtype=np.intp)
        index = np.empty(n, dtype=np.intp)
        stack = np.empty(n, dtype=np.intp)
        preorder_tree(tree, order, index, stack)
    else:
        order = np.ascontiguousarray(order, dtype=np.intp)

    sizes = np.empty(n, dtype=np.intp)
    deeps = np.empty(n, dtype=np.intp)
    calc_sizes_deeps(tree, order, sizes, deeps)

    ad2 = np.empty((2, n), dtype=np.float64)
    ad3_dummy = np.empty((4, 1), dtype=np.float64)
    lens = np.empty(n, dtype=dtype)

    n_thr = num_threads if use_par else 1
    thr_acc = np.empty((n_thr, 2, n), dtype=np.float64)
    thr_adkl = np.empty((n_thr, n), dtype=np.float64)
    thr_adku = np.empty((n_thr, n), dtype=np.float64)
    thr_anc_buf = np.empty((n_thr, n), dtype=np.intp)

    if not is_lazy:
        leaf_nodes = np.empty(B, dtype=np.intp)
        bal_init_ad2_ad3_dense(
            dm,
            tree,
            order,
            ad2,
            ad3_dummy,
            thr_acc,
            thr_adkl,
            thr_adku,
            thr_anc_buf,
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
        max_tile_bytes = 16 * 1024 * 1024
        tile_rows = max(4, min(64, max_tile_bytes // max(1, B * dtype.itemsize)))
        dm_tile_buf = np.empty((tile_rows, B), dtype=dtype)
        a0 = 0
        while a0 < n_l:
            a1 = min(a0 + tile_rows, n_l)
            nt = a1 - a0
            tile_view = dm_tile_buf.ravel()[: nt * B].reshape(nt, B)
            tile = dm.row_block(lt[a0:a1], B, out=tile_view, threads=num_threads)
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
                False,
            )
            a0 = a1
        bal_init_ad2_ad3_finalize(thr_acc, ad2, ad3_dummy, False)

    total_L = bal_lengths_d2_f64(lens, ad2, tree)
    return ad2, lens, total_L, order, sizes, deeps


def _bme_dfree(
    dm: np.ndarray | LazyDistanceMatrix,
    parallel: bool | int = 500,
    factor: int = 2,
    max_depth: int = 0,
    return_stats: bool = False,
    threads: int | None = None,
    backbone_topo: np.ndarray | None = None,
):
    """Run Delta-Free Exact BME on a dense 2D `ndarray` or a `LazyDistanceMatrix`.

    Parameters
    ----------
    dm : ndarray of shape (m, m) or LazyDistanceMatrix
        Symmetric pairwise distance matrix or matrix-free distance provider (read-only).
    parallel : bool or int, default=500
        Taxon count threshold for enabling OpenMP parallelization (False/0 disables;
        True enables immediately for testing).
    factor : int, default=2
        Clade-chunking factor (`enc = num_threads * factor`).
    max_depth : int, default=0
        Optional depth cutoff for side-A leaves in Step 3 (0 = 100% exact).
    return_stats : bool, default=False
        If True, also return a dict with `s_history` (smaller-side leaf counts).
    threads : int, optional
        Explicit OpenMP thread count cap (None uses all OpenMP threads; 1 disables
        multi-threading).

    Returns
    -------
    tree : ndarray of shape (2m - 3, 4), int
    lens : ndarray of shape (2m - 3,), dtype
    stats : dict (only if `return_stats=True`)
    """
    if int(max_depth) < 0:
        raise ValueError(f"`max_depth` must be >= 0, got {max_depth!r}.")
    max_depth = int(max_depth)
    if threads is not None and int(threads) < 1:
        raise ValueError(f"`threads` must be a positive integer, got {threads!r}.")

    is_lazy = isinstance(dm, LazyDistanceMatrix)
    if is_lazy and dm.is_dense:
        # Zero-copy unwrap for dense-backed LazyDistanceMatrix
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
        raise ValueError("Distance matrix must contain at least 3 taxa.")

    N = 2 * m - 3
    max_t = get_num_threads()
    avail_threads = max_t if threads is None else min(int(threads), max_t)

    if avail_threads <= 1 or not parallel:
        num_threads = 1
        tree_par_th = N + 1
        matvec_par_th = 1 << 60
    elif parallel is True:
        num_threads = avail_threads
        tree_par_th = 64
        matvec_par_th = 256
    else:
        num_threads = avail_threads
        par_taxa = max(3, int(parallel))
        tree_par_th = max(256, par_taxa * 4)
        matvec_par_th = 32768

    chunk_factor = max(1, int(factor))

    # Flattened tree topology (left, right, parent, sibling)
    tree = np.empty((N, 4), dtype=np.intp)
    order = np.empty(N, dtype=np.intp)
    sizes = np.empty(N, dtype=np.intp)
    deeps = np.empty(N, dtype=np.intp)
    ad2 = np.empty((2, N), dtype=dtype)

    if backbone_topo is None:
        tree[:3] = [
            [1, 2, 0, 0],
            [0, 1, 0, 2],
            [0, 2, 0, 1],
        ]
        order[:3] = [0, 1, 2]
        sizes[:3] = [3, 1, 1]
        deeps[:3] = [0, 1, 1]

        ad2[0, 0] = ad2[1, 0] = 0.0
        d12 = dm[1, 2]
        d01 = dm[0, 1]
        d02 = dm[0, 2]
        if not (math.isfinite(d12) and math.isfinite(d01) and math.isfinite(d02)):
            raise ValueError(
                "Distance matrix contains non-finite (NaN or Inf) value in initial triplet (taxa 0..2). "
                "For alignments with zero-overlap or saturated pairs, pass `max_dist` "
                "(e.g., 1.0 for pdist, 5.0 for DNA JC69/K2P, 20.0 for protein JC20)."
            )
        ad2[0, 1] = ad2[0, 2] = d12
        ad2[1, 1] = d01
        ad2[1, 2] = d02
        start_k = 3
        n = 3
    else:
        bb = np.ascontiguousarray(backbone_topo, dtype=np.intp)
        if bb.ndim != 2 or bb.shape[1] != 4:
            raise ValueError("`backbone_topo` must have shape (2*B - 3, 4).")
        n_bb = int(bb.shape[0])
        if n_bb < 3 or (n_bb + 3) % 2 != 0:
            raise ValueError(f"Invalid backbone node count {n_bb}.")
        B = (n_bb + 3) // 2
        if B > m:
            raise ValueError(f"Backbone has {B} taxa, exceeding distance matrix size {m}.")
        from ._tree import _validate_topology

        _validate_topology(bb, B)
        tree[:n_bb] = bb
        ad2_bb, lens_bb, init_L, ord_bb, sz_bb, dp_bb = _compute_tree_ad2(
            dm,
            tree[:n_bb],
            parallel=parallel,
            threads=threads,
        )
        if not math.isfinite(init_L) or not np.all(np.isfinite(lens_bb)):
            raise ValueError(
                "Non-finite (NaN or Inf) distance encountered in backbone distance matrix. "
                "For alignments with zero-overlap or saturated pairs, pass `max_dist` "
                "(e.g., 1.0 for pdist, 5.0 for DNA JC69/K2P, 20.0 for protein JC20)."
            )
        order[:n_bb] = ord_bb
        sizes[:n_bb] = sz_bb
        deeps[:n_bb] = dp_bb
        ad2[:, :n_bb] = ad2_bb
        start_k = B
        n = n_bb

    # O(n) taxon-to-subtree balanced average distances
    adk = np.empty((2, N), dtype=dtype)

    # Branch length changes / final branch lengths
    lens = np.empty(N, dtype=dtype)
    lens[0] = 0.0

    # Precomputed negative powers of 2
    npots = np.ldexp(dtype.type(1.0), -np.arange(m + 2, dtype=np.int32))

    # Preallocated O(n) scratch arrays for Step 3
    ancs = np.empty(m, dtype=np.intp)
    cuz_starts = np.empty(m, dtype=np.intp)
    cuz_ends = np.empty(m, dtype=np.intp)
    tax_a = np.empty(m, dtype=np.intp)
    w_a = np.empty(m, dtype=dtype)
    w_b_tax = np.empty(m, dtype=dtype)
    d_to_a_tax = np.empty(m, dtype=dtype)
    d_a_to_b = np.empty(m, dtype=dtype)
    d_node = np.empty(N, dtype=dtype)
    d_anc_u = np.empty(m, dtype=dtype)

    # Reusable O(n) clade-chunk scratch arrays + O(T * 64) L1-resident partial-dot scratch
    if num_threads > 1 and tree_par_th <= N:
        clade_starts = np.empty(N, dtype=np.intp)
        clade_ends = np.empty(N, dtype=np.intp)
        clade_voff = np.empty(N, dtype=np.intp)
        chunk_bounds = np.empty(N + 1, dtype=np.intp)
        trunk_idx = np.empty(N, dtype=np.intp)
        trunk_voff = np.empty(N, dtype=np.intp)
        chunk_min_i = np.empty(N, dtype=np.intp)
        chunk_min_len = np.empty(N, dtype=dtype)
        partial_dots = np.empty(num_threads * 64, dtype=dtype)
    else:
        clade_starts = np.empty(1, dtype=np.intp)
        clade_ends = np.empty(1, dtype=np.intp)
        clade_voff = np.empty(1, dtype=np.intp)
        chunk_bounds = np.empty(2, dtype=np.intp)
        trunk_idx = np.empty(1, dtype=np.intp)
        trunk_voff = np.empty(1, dtype=np.intp)
        chunk_min_i = np.empty(1, dtype=np.intp)
        chunk_min_len = np.empty(1, dtype=dtype)
        partial_dots = np.empty(max(1, num_threads) * 64, dtype=dtype)

    s_history = np.empty(m - start_k, dtype=np.intp) if return_stats else None

    if not is_lazy:
        # =====================================================================
        # Zero-copy dense fast path (100% identical to v0.2)
        # =====================================================================
        for k in range(start_k, m):
            itag = bal_step12_fused(
                n,
                k,
                dm,
                ad2,
                adk,
                lens,
                tree,
                order,
                sizes,
                tree_par_th,
                num_threads,
                chunk_factor,
                clade_starts,
                clade_ends,
                clade_voff,
                chunk_bounds,
                trunk_idx,
                trunk_voff,
                chunk_min_i,
                chunk_min_len,
            )
            if not (math.isfinite(adk[0, 0]) and math.isfinite(adk[1, 0])):
                raise ValueError(
                    f"Non-finite (NaN or Inf) distance encountered at taxon {k}. "
                    "For alignments with zero-overlap or saturated pairs, pass `max_dist` "
                    "(e.g., 1.0 for pdist, 5.0 for DNA JC69/K2P, 20.0 for protein JC20)."
                )
            size_tag = sizes[order[itag]]
            s_k = bal_ad2_insert_dfree(
                n,
                k,
                itag,
                dm,
                ad2,
                adk,
                tree,
                order,
                sizes,
                deeps,
                npots,
                ancs,
                cuz_starts,
                cuz_ends,
                tax_a,
                w_a,
                w_b_tax,
                d_to_a_tax,
                d_a_to_b,
                d_node,
                d_anc_u,
                clade_starts,
                clade_ends,
                clade_voff,
                chunk_bounds,
                trunk_idx,
                trunk_voff,
                partial_dots,
                tree_par_th,
                matvec_par_th,
                num_threads,
                chunk_factor,
                max_depth,
            )
            if return_stats:
                s_history[k - start_k] = s_k
            insert_taxon(k, itag, size_tag, tree, order)
            n += 2
    else:
        # =====================================================================
        # Matrix-free lazy path (bounded <= 16 MiB tile scratch, strictly O(n) RAM)
        # =====================================================================
        dm_row_buf = np.empty(m, dtype=dtype)
        max_tile_bytes = 16 * 1024 * 1024
        tile_rows = max(4, min(32, max_tile_bytes // max(1, m * dtype.itemsize)))
        dm_tile_buf = np.empty((tile_rows, m), dtype=dtype)

        for k in range(start_k, m):
            # Step 1+2: compute/fetch row prefix d(k, 0..k-1) on the fly
            dm_k = dm.row_prefix(k, k, out=dm_row_buf, threads=num_threads)
            itag = bal_step12_fused_row(
                n,
                dm_k,
                ad2,
                adk,
                lens,
                tree,
                order,
                sizes,
                tree_par_th,
                num_threads,
                chunk_factor,
                clade_starts,
                clade_ends,
                clade_voff,
                chunk_bounds,
                trunk_idx,
                trunk_voff,
                chunk_min_i,
                chunk_min_len,
            )
            if not (math.isfinite(adk[0, 0]) and math.isfinite(adk[1, 0])):
                raise ValueError(
                    f"Non-finite (NaN or Inf) distance encountered at taxon {k}. "
                    "For alignments with zero-overlap or saturated pairs, pass `max_dist` "
                    "(e.g., 1.0 for pdist, 5.0 for DNA JC69/K2P, 20.0 for protein JC20)."
                )
            size_tag = sizes[order[itag]]

            # Step 3: prepare spine / weights, fetch only required rows, then finish
            mode, aux, s_k, n_chunks, n_trunk = bal_ad2_step3_prep(
                n,
                k,
                itag,
                tree,
                order,
                sizes,
                deeps,
                npots,
                ancs,
                cuz_starts,
                cuz_ends,
                tax_a,
                w_a,
                w_b_tax,
                clade_starts,
                clade_ends,
                clade_voff,
                chunk_bounds,
                trunk_idx,
                trunk_voff,
                tree_par_th,
                num_threads,
                chunk_factor,
                max_depth,
            )

            if mode == 0:
                dm_row = dm.row_prefix(0, k, out=dm_row_buf, threads=num_threads)
                bal_ad2_step3_finish_root(
                    n,
                    dm_row,
                    ad2,
                    adk,
                    tree,
                    order,
                    sizes,
                    deeps,
                    npots,
                    d_node,
                    clade_starts,
                    clade_ends,
                    clade_voff,
                    chunk_bounds,
                    trunk_idx,
                    trunk_voff,
                    tree_par_th,
                    num_threads,
                    chunk_factor,
                )
            elif mode == 1:
                dm_row = dm.row_prefix(aux, k, out=dm_row_buf, threads=num_threads)
                bal_ad2_step3_finish_reg(
                    n,
                    k,
                    itag,
                    1,
                    0,
                    n_chunks,
                    n_trunk,
                    dm_row,
                    ad2,
                    adk,
                    tree,
                    order,
                    sizes,
                    deeps,
                    npots,
                    ancs,
                    cuz_starts,
                    cuz_ends,
                    tax_a,
                    w_b_tax,
                    d_to_a_tax,
                    d_a_to_b,
                    d_node,
                    d_anc_u,
                    clade_starts,
                    clade_ends,
                    clade_voff,
                    chunk_bounds,
                    trunk_idx,
                    trunk_voff,
                    tree_par_th,
                    num_threads,
                    chunk_factor,
                )
            else:
                n_a = aux
                a0 = 0
                while a0 < n_a:
                    a1 = min(a0 + tile_rows, n_a)
                    n_tile = a1 - a0
                    # Reinterpret contiguous prefix of dm_tile_buf as (n_tile, k) view
                    tile_view = dm_tile_buf.ravel()[: n_tile * k].reshape(n_tile, k)
                    tile = dm.row_block(
                        tax_a[a0:a1], k, out=tile_view, threads=num_threads
                    )
                    bal_ad2_matvec_tile(
                        tile,
                        n_tile,
                        k,
                        a0 == 0,
                        w_a[a0:a1],
                        w_b_tax,
                        d_to_a_tax,
                        d_a_to_b[a0:a1],
                        partial_dots,
                        matvec_par_th,
                        num_threads,
                    )
                    a0 = a1

                bal_ad2_step3_finish_reg(
                    n,
                    k,
                    itag,
                    2,
                    n_a,
                    n_chunks,
                    n_trunk,
                    dm_row_buf,
                    ad2,
                    adk,
                    tree,
                    order,
                    sizes,
                    deeps,
                    npots,
                    ancs,
                    cuz_starts,
                    cuz_ends,
                    tax_a,
                    w_b_tax,
                    d_to_a_tax,
                    d_a_to_b,
                    d_node,
                    d_anc_u,
                    clade_starts,
                    clade_ends,
                    clade_voff,
                    chunk_bounds,
                    trunk_idx,
                    trunk_voff,
                    tree_par_th,
                    num_threads,
                    chunk_factor,
                )

            if return_stats:
                s_history[k - start_k] = s_k
            insert_taxon(k, itag, size_tag, tree, order)
            n += 2

    # Final exact balanced branch lengths from `ad2` alone in O(n)
    bal_lengths_d2(lens, ad2, tree)
    if not np.all(np.isfinite(lens)):
        raise ValueError(
            "Non-finite (NaN or Inf) branch length computed; check input distance matrix."
        )

    if return_stats:
        return tree, lens, {"s_history": s_history}
    return tree, lens


def bme_dfree(
    dm,
    neg_as_zero: bool = True,
    parallel: bool | int = 500,
    factor: int = 2,
    max_depth: int = 0,
    return_stats: bool = False,
    threads: int | None = None,
):
    """High-level wrapper accepting `skbio.DistanceMatrix` or `LazyDistanceMatrix`.

    Condensed `skbio.DistanceMatrix` inputs are consumed directly via
    `LazyDistanceMatrix.from_condensed` without densifying into an O(n^2) matrix.
    """
    from skbio.tree._me import _to_treenode

    if isinstance(dm, LazyDistanceMatrix):
        dm_in = dm
        ids = dm.ids
    elif getattr(dm, "_flags", {}).get("CONDENSED", False):
        dm_in = LazyDistanceMatrix.from_condensed(dm.data, layout="upper", ids=dm.ids)
        ids = dm.ids
    else:
        dm_in = dm.data
        ids = dm.ids

    res = _bme_dfree(
        dm_in,
        parallel=parallel,
        factor=factor,
        max_depth=max_depth,
        return_stats=return_stats,
        threads=threads,
    )
    if return_stats:
        tree, lens, stats = res
    else:
        tree, lens = res

    if neg_as_zero:
        lens[lens < 0] = 0.0

    tn = _to_treenode(tree, ids, lens, unroot=True)
    if return_stats:
        return tn, stats
    return tn
