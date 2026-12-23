"""Radius-R Sparse Delta_R Single-Pass Streaming BME tree reconstruction.

Maintains a flat open-addressing Cython hash table storing the exact set of
disjoint subtree pairs `{u, v}` with topological subtree distance
`2 <= dist_sub(u, v) <= R`, plus the `(2, N)` `ad2` array for O(k) Step 2
branch search and O(n) final branch lengths.

Key properties:
- Strictly single-pass over input distances `dm[k, :k]` (zero Step 3 distance
  matrix reads / alignment recomputations).
- O(C_R + depth) Step 3 per taxon insertion (independent of n!), where C_R is
  the size of the local radius-R ball around the insertion edge.
- Supports dense 2D `ndarray`, `LazyDistanceMatrix` (bit-packed MSA, condensed
  1D, features, callables), and streaming PHYLIP distance matrices directly
  from disk (plain, `.gz`, `.xz`, `.bz2`) in O(C_R * n) RAM.
- Exactness guarantee: when `R >= m`, matches exact Desper & Gascuel (2002) BME
  bit-for-bit; for finite `R` (e.g., `R = 8, 10, 12`), distant-2 error decays as
  O(2^{-(R-1)}).
"""

from __future__ import annotations

import bz2
import gzip
import lzma
import math
from pathlib import Path

import numpy as np

from ._c_bme_dfree import (
    bal_lengths_d2,
    bal_step12_fused,
    bal_step12_fused_row,
    get_num_threads,
    insert_taxon,
)
from ._c_radius_r import (
    bal_radius_r_step3,
    ht_init_triplet,
    ht_rehash,
)
from ._lazy_dm import LazyDistanceMatrix, _as_c_symmetric


def _open_text_maybe_compressed(path: str | Path):
    p = str(path)
    if p.endswith(".gz"):
        return gzip.open(p, "rt", encoding="utf-8-sig", errors="replace")
    if p.endswith(".xz"):
        return lzma.open(p, "rt", encoding="utf-8-sig", errors="replace")
    if p.endswith(".bz2"):
        return bz2.open(p, "rt", encoding="utf-8-sig", errors="replace")
    return open(p, "rt", encoding="utf-8-sig", errors="replace")


def _next_pow2(x: int) -> int:
    if x <= 1:
        return 1
    return 1 << (x - 1).bit_length()


def iter_phylip_lower_rows(
    path: str | Path,
    dtype=np.float64,
):
    """Stream a PHYLIP distance matrix row-by-row in strictly O(n) RAM.

    Supports strict lower-triangular (no diagonal), lower-triangular with
    diagonal, and full square PHYLIP matrices (plain, `.gz`, `.xz`, `.bz2`),
    including rows wrapped across multiple lines.

    Yields `(m, row_iter)` where `m` is the taxon count and `row_iter` yields
    `(k, taxon_id, row_prefix_ndarray)` for `k = 0 .. m - 1`, where
    `row_prefix_ndarray` is a 1D `ndarray` view of length `k` containing
    `d(k, 0 .. k - 1)`. Note that the underlying row buffer is reused across
    iterations; callers that need to retain rows must copy them.
    """
    dtype = np.dtype(dtype)
    fh = _open_text_maybe_compressed(path)

    # Read header line (number of taxa)
    try:
        m = None
        for line in fh:
            s = line.strip()
            if s:
                m = int(s.split()[0])
                break
        if m is None or m < 2:
            raise ValueError(f"Invalid PHYLIP distance matrix header in {path!r}: m={m}")
    except Exception:
        fh.close()
        raise

    def _row_gen():
        buf = np.empty(m, dtype=dtype)
        # Mode inferred from row 0:
        #   0 tokens after id -> strict lower-triangular (row k has k floats)
        #   1 token  after id -> lower-triangular with diagonal (row k has k + 1 floats)
        #   m tokens after id -> full square (row k has m floats)
        fmt_mode = None
        try:
            for k in range(m):
                # Read first non-empty line for taxon k
                first_line = ""
                for raw in fh:
                    if raw.strip():
                        first_line = raw
                        break
                if not first_line:
                    raise ValueError(
                        f"Unexpected EOF at taxon {k} of {m} in {path!r}."
                    )

                parts = first_line.lstrip().split(None, 1)
                tid = parts[0]
                rest = parts[1] if len(parts) > 1 else ""

                if k == 0:
                    vals = (
                        np.fromstring(rest, sep=" ", dtype=dtype)
                        if rest.strip()
                        else np.empty(0, dtype=dtype)
                    )
                    if vals.size == 0:
                        fmt_mode = "lower"
                    elif vals.size == 1:
                        fmt_mode = "lower_diag"
                    elif vals.size == m:
                        fmt_mode = "square"
                    else:
                        # Could be wrapped square matrix starting on row 0
                        filled = vals.size
                        while filled < m:
                            nxt = fh.readline()
                            if not nxt:
                                raise ValueError(
                                    f"Unexpected EOF reading wrapped row 0 in {path!r}."
                                )
                            more = np.fromstring(nxt, sep=" ", dtype=dtype)
                            if filled + more.size > m:
                                raise ValueError(
                                    f"Row 0 has more than {m} values in {path!r}."
                                )
                            filled += more.size
                        fmt_mode = "square"
                    yield 0, tid, buf[:0]
                    continue

                if fmt_mode == "lower":
                    expected = k
                elif fmt_mode == "lower_diag":
                    expected = k + 1
                else:
                    expected = m

                filled = 0
                if rest.strip():
                    vals = np.fromstring(rest, sep=" ", dtype=dtype)
                    n_v = vals.size
                    if n_v > expected:
                        raise ValueError(
                            f"Row {k} has {n_v} values, expected {expected} in {path!r}."
                        )
                    take = min(n_v, k)
                    if take > 0:
                        buf[:take] = vals[:take]
                    filled = n_v

                while filled < expected:
                    nxt = fh.readline()
                    if not nxt:
                        raise ValueError(
                            f"Unexpected EOF while completing row {k} "
                            f"({filled}/{expected}) in {path!r}."
                        )
                    if not nxt.strip():
                        continue
                    more = np.fromstring(nxt, sep=" ", dtype=dtype)
                    n_m = more.size
                    if filled + n_m > expected:
                        raise ValueError(
                            f"Row {k} has more than {expected} values in {path!r}."
                        )
                    if filled < k:
                        take = min(n_m, k - filled)
                        buf[filled : filled + take] = more[:take]
                    filled += n_m

                yield k, tid, buf[:k]
        finally:
            fh.close()

    return m, _row_gen()


def _bme_radius_r(
    dm: np.ndarray | LazyDistanceMatrix | str | Path,
    radius: int = 10,
    parallel: bool | int = 500,
    factor: int = 2,
    return_stats: bool = False,
    threads: int | None = None,
    dtype=np.float64,
    _step_callback=None,
):
    """Run Radius-R Sparse Delta_R Single-Pass Streaming BME.

    Parameters
    ----------
    dm : ndarray of shape (m, m), LazyDistanceMatrix, or path to PHYLIP file
        Symmetric pairwise distance matrix, matrix-free distance provider, or
        path to a PHYLIP distance matrix (`.phy`, `.phy.gz`, `.phy.xz`, `.phy.bz2`).
    radius : int, default=10
        Maximum topological subtree distance `R` tracked in the sparse hash
        table (`R >= 2`; recommended `8..12` for practical speed/accuracy;
        `R >= m` recovers exact BME bit-for-bit).
    parallel : bool or int, default=500
        Taxon count threshold for OpenMP parallelization in Step 1+2 and lazy
        row computation (False/0 disables; True enables immediately).
    factor : int, default=2
        Clade-chunking factor (`enc = num_threads * factor`).
    return_stats : bool, default=False
        If True, also return a dict with hash-table and streaming statistics
        (`n_live`, `ht_cap`, `rehashes`, `entries_per_taxon`, `radius`, `ids`).
    threads : int, optional
        Explicit OpenMP thread count cap (None uses all available threads).
    dtype : numpy dtype, default=np.float64
        Working floating-point dtype when streaming from a PHYLIP file.

    Returns
    -------
    tree : ndarray of shape (2m - 3, 4), int
    lens : ndarray of shape (2m - 3,), dtype
    stats : dict (only if `return_stats=True`)
    """
    R_in = int(radius)
    if R_in < 2:
        raise ValueError(f"`radius` must be >= 2, got {R_in}.")

    if threads is not None and int(threads) < 1:
        raise ValueError(f"`threads` must be a positive integer, got {threads!r}.")

    source_kind = "dense"
    phylip_iter = None
    stream_ids = None

    if isinstance(dm, (str, Path)):
        source_kind = "phylip"
        dtype = np.dtype(dtype)
        if dtype not in (np.float32, np.float64):
            dtype = np.dtype(np.float64)
        m, phylip_iter = iter_phylip_lower_rows(dm, dtype=dtype)
        stream_ids = []
    elif isinstance(dm, LazyDistanceMatrix):
        if dm.is_dense:
            dm = dm._state["data"]
            dtype = dm.dtype
            m = dm.shape[0]
            source_kind = "dense"
        else:
            dtype = dm.dtype
            m = len(dm)
            source_kind = "lazy"
    else:
        dm = np.asarray(dm)
        if dm.ndim != 2 or dm.shape[0] != dm.shape[1]:
            raise ValueError(
                f"Distance matrix must be square 2D, got shape {dm.shape}."
            )
        dm = _as_c_symmetric(dm)
        dtype = dm.dtype
        m = dm.shape[0]
        source_kind = "dense"

    if source_kind == "dense" and m > 0 and not np.all(np.isfinite(dm.diagonal())):
        raise ValueError("Non-finite distance encountered on distance matrix diagonal.")

    if m < 3:
        if phylip_iter is not None:
            phylip_iter.close()
        raise ValueError("Distance matrix must contain at least 3 taxa.")

    # Effective radius: dist_sub(u, v) <= m on any m-taxon binary tree
    R = min(R_in, m + 1)

    N = 2 * m - 3
    max_t = get_num_threads()
    avail_threads = max_t if threads is None else min(int(threads), max_t)

    if avail_threads <= 1 or not parallel:
        num_threads = 1
        tree_par_th = N + 1
    elif parallel is True:
        num_threads = avail_threads
        tree_par_th = 64
    else:
        num_threads = avail_threads
        par_taxa = max(3, int(parallel))
        tree_par_th = max(256, par_taxa * 4)

    chunk_factor = max(1, int(factor))

    # Flattened tree topology (left, right, parent, sibling)
    tree = np.empty((N, 4), dtype=np.intp)
    tree[:3] = [
        [1, 2, 0, 0],
        [0, 1, 0, 2],
        [0, 2, 0, 1],
    ]

    order = np.empty(N, dtype=np.intp)
    order[:3] = [0, 1, 2]

    sizes = np.empty(N, dtype=np.intp)
    sizes[:3] = [3, 1, 1]

    # O(n) distant-2 balanced average distances
    ad2 = np.empty((2, N), dtype=dtype)
    ad2[0, 0] = ad2[1, 0] = 0.0

    try:
        # Read initial triplet distances (strictly single-pass for PHYLIP!)
        if source_kind == "phylip":
            _, id0, _ = next(phylip_iter)
            _, id1, row1 = next(phylip_iter)
            d01 = float(row1[0])
            _, id2, row2 = next(phylip_iter)
            d02 = float(row2[0])
            d12 = float(row2[1])
            stream_ids.extend((id0, id1, id2))
        else:
            d01 = float(dm[0, 1])
            d02 = float(dm[0, 2])
            d12 = float(dm[1, 2])

        if not (math.isfinite(d12) and math.isfinite(d01) and math.isfinite(d02)):
            raise ValueError(
                "Distance matrix contains non-finite (NaN or Inf) value in initial triplet (taxa 0..2). "
                "For alignments with zero-overlap or saturated pairs, pass `max_dist` "
                "(e.g., 1.0 for pdist, 5.0 for DNA JC69/K2P, 20.0 for protein JC20)."
            )
        ad2[0, 1] = ad2[0, 2] = d12
        ad2[1, 1] = d01
        ad2[1, 2] = d02

        # O(n) taxon-to-subtree balanced average distances
        adk = np.empty((2, N), dtype=dtype)

        # Branch length changes / final branch lengths
        lens = np.empty(N, dtype=dtype)
        lens[0] = 0.0

        # Precomputed negative powers of 2
        npots = np.ldexp(dtype.type(1.0), -np.arange(max(m + 2, R + 4), dtype=np.int32))

        # Flat open-addressing hash table for sparse Delta_R
        # Estimate initial capacity: ~min(N * 2^(R/2), N^2/2) * 2, capped sensibly
        est_per_taxon = min(N, int(2.0 ** (0.5 * min(R, 20)) * 3.5) + 8)
        est_entries = min(N * N // 2 + 16, m * est_per_taxon)
        # Start modest so small trees stay L1/L2-hot and grow smoothly if needed
        cap = _next_pow2(max(256, min(est_entries * 2, max(4096, m * 64))))
        keys = np.zeros(cap, dtype=np.uint64)
        vals = np.empty(cap, dtype=dtype)
        n_live, n_used = ht_init_triplet(keys, vals, dtype.type(d01), dtype.type(d02), dtype.type(d12))
        n_rehashes = 0

        if _step_callback is not None:
            _step_callback(2, 3, tree, order, keys, vals, n_live)

        # Preallocated local-ball scratch arrays for bal_radius_r_step3
        r_bound = min(R, N)
        ball_cap = min(N + 4, (1 << min(R, 60)) + 4)
        ancs = np.empty(r_bound + 4, dtype=np.intp)
        dfs_node = np.empty(2 * r_bound + 8, dtype=np.intp)
        dfs_depth = np.empty(2 * r_bound + 8, dtype=np.intp)
        anc_stack = np.empty(r_bound + 4, dtype=np.intp)
        low_nodes = np.empty(ball_cap, dtype=np.intp)
        low_depths = np.empty(ball_cap, dtype=np.intp)
        up_nodes = np.empty(ball_cap, dtype=np.intp)
        up_dups = np.empty(ball_cap, dtype=np.intp)
        low_counts = np.empty(R + 2, dtype=np.intp)
        low_offsets = np.empty(R + 2, dtype=np.intp)
        low_sorted = np.empty(ball_cap, dtype=np.intp)

        # Reusable O(n) clade-chunk scratch arrays for Step 1+2
        if num_threads > 1 and tree_par_th <= N:
            clade_starts = np.empty(N, dtype=np.intp)
            clade_ends = np.empty(N, dtype=np.intp)
            clade_voff = np.empty(N, dtype=np.intp)
            chunk_bounds = np.empty(N + 1, dtype=np.intp)
            trunk_idx = np.empty(N, dtype=np.intp)
            trunk_voff = np.empty(N, dtype=np.intp)
            chunk_min_i = np.empty(N, dtype=np.intp)
            chunk_min_len = np.empty(N, dtype=dtype)
        else:
            clade_starts = np.empty(1, dtype=np.intp)
            clade_ends = np.empty(1, dtype=np.intp)
            clade_voff = np.empty(1, dtype=np.intp)
            chunk_bounds = np.empty(2, dtype=np.intp)
            trunk_idx = np.empty(1, dtype=np.intp)
            trunk_voff = np.empty(1, dtype=np.intp)
            chunk_min_i = np.empty(1, dtype=np.intp)
            chunk_min_len = np.empty(1, dtype=dtype)

        dm_row_buf = np.empty(m, dtype=dtype) if source_kind == "lazy" else None
        max_ball_new = 1 << min(R + 1, 60)

        n = 3
        for k in range(3, m):
            # Step 1+2: single-pass fetch of row prefix d(k, 0..k-1)
            if source_kind == "dense":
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
            elif source_kind == "lazy":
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
            else:
                _, tid, dm_k = next(phylip_iter)
                stream_ids.append(tid)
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

            # Rehash / grow hash table before Step 3 so load+tombstones stays < 65%
            max_step_new = 3 + 2 * min(n, max_ball_new)
            if (n_used + max_step_new) * 100 >= cap * 65:
                # Need new_cap large enough that live + max_step_new <= 45% of new_cap
                min_needed = ((n_live + max_step_new) * 100) // 45 + 1
                new_cap = _next_pow2(max(cap, min_needed))
                # If tombstones alone pushed us over 65% while live entries fit comfortably
                # in current `cap` (<= 45%), rehash at same `cap` to purge tombstones!
                if (n_live + max_step_new) * 100 < cap * 45:
                    new_cap = cap
                new_keys = np.zeros(new_cap, dtype=np.uint64)
                new_vals = np.empty(new_cap, dtype=dtype)
                n_live, n_used = ht_rehash(keys, vals, new_keys, new_vals)
                keys = new_keys
                vals = new_vals
                cap = new_cap
                n_rehashes += 1

            # Step 3: Local radius-R hash-table + ad2 update (ZERO distance reads!)
            n_live, n_used = bal_radius_r_step3(
                n,
                itag,
                R,
                keys,
                vals,
                n_live,
                n_used,
                ad2,
                adk,
                tree,
                order,
                sizes,
                npots,
                ancs,
                dfs_node,
                dfs_depth,
                anc_stack,
                low_nodes,
                low_depths,
                up_nodes,
                up_dups,
                low_counts,
                low_offsets,
                low_sorted,
            )

            # Step 4: Insert taxon into flattened tree & preorder array
            insert_taxon(k, itag, size_tag, tree, order)
            n += 2

            if _step_callback is not None:
                _step_callback(k, n, tree, order, keys, vals, n_live)
    finally:
        if phylip_iter is not None:
            phylip_iter.close()

    # Final exact balanced branch lengths from `ad2` alone in O(n)
    bal_lengths_d2(lens, ad2, tree)
    if not np.all(np.isfinite(lens)):
        raise ValueError(
            "Non-finite (NaN or Inf) branch length computed; check input distance matrix."
        )

    if return_stats:
        stats = {
            "radius": R_in,
            "radius_effective": int(R),
            "n_live": int(n_live),
            "ht_cap": int(cap),
            "rehashes": int(n_rehashes),
            "entries_per_taxon": float(n_live) / float(m),
            "ht_mb": float(cap * (8 + dtype.itemsize)) / (1024.0 * 1024.0),
        }
        if stream_ids is not None:
            stats["ids"] = stream_ids
        return tree, lens, stats
    return tree, lens


def bme_radius_r(
    dm,
    radius: int = 10,
    neg_as_zero: bool = True,
    parallel: bool | int = 500,
    factor: int = 2,
    return_stats: bool = False,
    threads: int | None = None,
    dtype=np.float64,
):
    """High-level Radius-R Sparse Delta_R Single-Pass BME returning `skbio.TreeNode`.

    Accepts `skbio.DistanceMatrix` (dense or condensed), `LazyDistanceMatrix`,
    or a file path (`str`/`Path`) to a PHYLIP distance matrix (`.phy`, `.phy.gz`,
    `.phy.xz`, `.phy.bz2`), which is streamed directly from disk in O(C_R * n) RAM.
    """
    from skbio.tree._me import _to_treenode

    is_phylip = isinstance(dm, (str, Path))
    if is_phylip:
        dm_in = dm
        ids = None
    elif isinstance(dm, LazyDistanceMatrix):
        dm_in = dm
        ids = dm.ids
    elif getattr(dm, "_flags", {}).get("CONDENSED", False):
        dm_in = LazyDistanceMatrix.from_condensed(dm.data, layout="upper", ids=dm.ids)
        ids = dm.ids
    else:
        dm_in = dm.data
        ids = dm.ids

    res = _bme_radius_r(
        dm_in,
        radius=radius,
        parallel=parallel,
        factor=factor,
        return_stats=return_stats or is_phylip,
        threads=threads,
        dtype=dtype,
    )
    if return_stats or is_phylip:
        tree, lens, stats = res
        if is_phylip:
            ids = stats.pop("ids")
    else:
        tree, lens = res

    if neg_as_zero:
        lens[lens < 0] = 0.0

    tn = _to_treenode(tree, ids, lens, unroot=True)
    if return_stats:
        return tn, stats
    return tn
