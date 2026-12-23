"""Unified high-level standalone Python API for ``bmel``.

Provides :func:`bme`, :func:`nni`, and :func:`spr` (paired with :func:`~bmel.place`,
:func:`~bmel.fuse`, and :func:`~bmel.dnc`) operating cleanly on NumPy arrays,
:class:`~bmel.LazyDistanceMatrix`, PHYLIP files, Newick files, and (optionally,
via duck typing) ``scikit-bio`` objects, returning standalone :class:`~bmel.Tree`
instances with zero hard dependency on ``scikit-bio``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ._bme_bnni import _bnni_dfree
from ._bme_bspr import _bspr_dfree
from ._bme_dfree import _bme_dfree
from ._bme_radius_r import _bme_radius_r
from ._dnc import _remap_topology_taxa
from ._fuse import _fuse_topologies
from ._io import read_newick, read_phylip_dm
from ._lazy_dm import LazyDistanceMatrix, _as_c_symmetric
from ._place import _extract_backbone_tree
from ._tree import Tree, _expand_dedup_tree


def _coerce_dm_input(dm, dtype=np.float64, allow_phylip_stream: bool = False):
    """Normalize distance-matrix inputs to ``(dm_engine_in, ids, out_dtype)``."""
    if isinstance(dm, LazyDistanceMatrix):
        return dm, dm.ids, dm.dtype

    if isinstance(dm, (str, Path)):
        if allow_phylip_stream:
            return dm, None, np.dtype(dtype)
        arr, ids = read_phylip_dm(dm, dtype=dtype)
        return arr, ids, arr.dtype

    if isinstance(dm, tuple) and len(dm) == 2:
        arr, ids = dm
        arr = np.asarray(arr)
        if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
            raise ValueError(
                f"Expected a square 2D distance matrix, got shape {arr.shape}."
            )
        ids_t = tuple(str(x) for x in ids)
        if len(ids_t) != arr.shape[0]:
            raise ValueError(
                f"Expected {arr.shape[0]} taxon IDs, got {len(ids_t)}."
            )
        if len(set(ids_t)) != len(ids_t):
            raise ValueError("Distance matrix contains duplicate taxon IDs.")
        arr = _as_c_symmetric(arr)
        return arr, ids_t, arr.dtype

    # Duck-type skbio.DistanceMatrix without requiring scikit-bio at import time
    if hasattr(dm, "data") and hasattr(dm, "ids"):
        flags = getattr(dm, "_flags", {})
        if isinstance(flags, dict) and flags.get("CONDENSED", False):
            ldm = LazyDistanceMatrix.from_condensed(dm.data, layout="upper", ids=dm.ids)
            return ldm, ldm.ids, ldm.dtype
        arr = np.asarray(dm.data)
        if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
            raise ValueError(
                f"Expected a square 2D distance matrix, got shape {arr.shape}."
            )
        arr = _as_c_symmetric(arr)
        return arr, tuple(str(x) for x in dm.ids), arr.dtype

    # Plain 2D ndarray
    arr = np.asarray(dm)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(
            f"Expected a square 2D distance matrix, got shape {arr.shape}."
        )
    arr = _as_c_symmetric(arr)
    ids = tuple(str(i) for i in range(arr.shape[0]))
    return arr, ids, arr.dtype


def _coerce_tree_input(tree, ids: tuple[str, ...]) -> np.ndarray:
    """Normalize input tree (`bmel.Tree`, `skbio.TreeNode`, or Newick str/Path)
    into a fresh flattened ``(2m - 3, 4)`` topology array rooted at ``ids[0]``.
    """
    if isinstance(tree, Tree):
        if tree.ids == ids:
            return tree.topology.copy()
        # Re-root/reorder via Newick round-trip if taxon order differs
        topo, _, _ = read_newick(tree.to_newick(neg_as_zero=False), ids=ids)
        return topo

    if isinstance(tree, (str, Path)):
        topo, _, _ = read_newick(tree, ids=ids)
        return topo

    # Duck-type skbio.TreeNode
    if hasattr(tree, "tips") and hasattr(tree, "preorder"):
        t_obj = Tree.from_skbio(tree, ids=ids)
        return t_obj.topology.copy()

    raise TypeError(
        f"Unsupported tree input type {type(tree).__name__!r}. "
        "Expected `bmel.Tree`, `skbio.TreeNode`, Newick string, or file path."
    )


def _permute_dm(dm_in, ids: tuple[str, ...], perm: np.ndarray):
    """Permute ``dm_in`` by ``perm`` without unnecessary dense copies."""
    m = len(ids)
    if isinstance(dm_in, LazyDistanceMatrix):
        return dm_in.subset(perm)
    if perm.shape[0] == m and np.array_equal(perm, np.arange(m, dtype=np.intp)):
        return dm_in
    if perm.shape[0] <= 4096:
        return np.ascontiguousarray(dm_in[np.ix_(perm, perm)])
    return LazyDistanceMatrix.from_dense(dm_in, ids=ids).subset(
        perm, materialize_limit=0
    )


def bme(
    dm,
    *,
    radius: int | None = None,
    backbone=None,
    starts: int = 0,
    fuse: bool = False,
    seed: int | None = None,
    dedup: bool = False,
    tol: float = 1e-7,
    neg_as_zero: bool = True,
    dtype=np.float64,
    threads: int | None = None,
    return_stats: bool = False,
):
    """Reconstruct a Balanced Minimum Evolution (BME) phylogenetic tree.

    Supports **Exact** :math:`\\Delta`-Free BME (``radius=None``, :math:`O(n)`
    working memory, :math:`O(n^2)` average-case time on Yule trees),
    **Radius-**:math:`R` Sparse :math:`\\Delta_R` single-pass streaming BME
    (``radius=R``, strictly one distance evaluation per pair), sequential
    growth from an existing ``backbone`` tree, and multi-start random taxon
    orderings with optional exact BME Tree-Fusing (``starts=k, fuse=True``).

    Parameters
    ----------
    dm : ndarray, (ndarray, ids), LazyDistanceMatrix, skbio.DistanceMatrix, or Path
        Input pairwise distance matrix, matrix-free provider (e.g., from
        :meth:`LazyDistanceMatrix.from_msa`), or path to a PHYLIP distance
        matrix file (plain, ``.gz``, ``.xz``, or ``.bz2``).
    radius : int, optional
        If ``None`` (default), runs 100% exact :math:`\\Delta`-Free BME
        (mathematically equivalent to Desper & Gascuel 2002 / FastME BME). If
        an integer ``R >= 2`` (recommended ``10`` or ``12``), runs the
        single-pass Radius-:math:`R` sparse :math:`\\Delta_R` heuristic.
    backbone : Tree, skbio.TreeNode, str, or Path, optional
        Optional initial binary backbone tree on a subset of ``B >= 3`` taxa
        from ``dm``. Remaining taxa are inserted sequentially into the backbone
        using exact :math:`\\Delta`-Free BME (requires ``radius=None``).
    starts : int, default=0
        Number of randomly shuffled taxon-order starts. ``0`` (default) uses
        the original taxon order; ``k >= 1`` runs ``k`` independent shuffled
        orderings and returns the shortest tree (or fuses them if ``fuse=True``).
    fuse : bool, default=False
        If True (with ``starts >= 2``), combine the ``starts`` trees via exact
        BME Tree-Fusing (:func:`~bmel.fuse`).
    seed : int, optional
        Random seed controlling taxon-order permutations when ``starts >= 1``.
    dedup : bool, default=False
        If True, deduplicate identical raw-data taxa (sequence alignments or
        feature matrices in :class:`~bmel.LazyDistanceMatrix`) before tree
        construction and re-attach duplicates as balanced zero-length binary
        subtrees at the end (exact under BME). Not supported for distance
        matrices or with ``backbone``.
    tol : float, default=1e-7
        Convergence tolerance used when ``fuse=True``.
    neg_as_zero : bool, default=True
        Clamp negative estimated branch lengths to ``0.0``.
    dtype : numpy dtype, default=np.float64
        Working floating-point precision when reading a PHYLIP file from disk.
    threads : int, optional
        Maximum number of OpenMP threads (``None`` uses all available cores;
        ``1`` disables multi-threading).
    return_stats : bool, default=False
        If True, return ``(tree, stats)`` with algorithm diagnostics.

    Returns
    -------
    tree : Tree
        Reconstructed unrooted phylogenetic tree with balanced branch lengths.
    stats : dict, optional
        Returned only when ``return_stats=True``.

    See Also
    --------
    nni : Linear-space exact Balanced NNI refinement.
    spr : Heavy-Light exact or Radius-:math:`r` Balanced SPR refinement.
    place : Exact fixed-backbone BME phylogenetic placement.
    fuse : Exact BME Tree-Fusing across candidate trees.
    dnc : Recursive Virtual-Anchor Divide-and-Conquer BME.
    LazyDistanceMatrix : Matrix-free on-the-fly sequence distance provider.

    Examples
    --------
    >>> import numpy as np
    >>> import bmel
    >>> dm = np.array([
    ...     [0.0, 0.2, 0.6, 0.6],
    ...     [0.2, 0.0, 0.6, 0.6],
    ...     [0.6, 0.6, 0.0, 0.2],
    ...     [0.6, 0.6, 0.2, 0.0],
    ... ])
    >>> tree = bmel.bme((dm, ["a", "b", "c", "d"]))
    >>> round(tree.total_length, 4)
    0.8
    """
    starts_i = int(starts)
    if starts_i < 0:
        raise ValueError("`starts` must be >= 0.")
    if backbone is not None and radius is not None:
        raise ValueError(
            "`backbone` is supported for exact BME (`radius=None`) or `bmel.dnc(...)`, "
            "not single-pass Radius-R BME."
        )
    if dedup:
        if backbone is not None:
            raise ValueError("`dedup=True` cannot be combined with `backbone`.")
        if not isinstance(dm, LazyDistanceMatrix):
            raise ValueError(
                "`dedup=True` is supported for raw-data `LazyDistanceMatrix` inputs "
                "(alignments or feature matrices), not distance matrices."
            )
        unique_dm, groups = dm.deduplicate(threads=threads)
        if len(groups) < 3:
            tree_obj = _expand_dedup_tree(
                None, dm.ids, groups, unique_dm=unique_dm, neg_as_zero=neg_as_zero
            )
            if return_stats:
                return tree_obj, {
                    "n_unique": len(groups),
                    "n_duplicates": len(dm) - len(groups),
                }
            return tree_obj
        res_u = bme(
            unique_dm,
            radius=radius,
            starts=starts_i,
            fuse=fuse,
            seed=seed,
            dedup=False,
            tol=tol,
            neg_as_zero=neg_as_zero,
            dtype=dtype,
            threads=threads,
            return_stats=return_stats,
        )
        if return_stats:
            tree_u, st_u = res_u
            st_u = dict(st_u)
            st_u["n_unique"] = len(groups)
            st_u["n_duplicates"] = len(dm) - len(groups)
            return _expand_dedup_tree(
                tree_u, dm.ids, groups, neg_as_zero=neg_as_zero
            ), st_u
        return _expand_dedup_tree(res_u, dm.ids, groups, neg_as_zero=neg_as_zero)

    # Fast streaming PHYLIP path: Radius-R, single original-order run, no backbone
    if radius is not None and starts_i == 0 and backbone is None:
        is_phylip = isinstance(dm, (str, Path))
        dm_in, ids, _ = _coerce_dm_input(dm, dtype=dtype, allow_phylip_stream=True)
        res = _bme_radius_r(
            dm_in,
            radius=int(radius),
            parallel=500,
            threads=threads,
            dtype=dtype,
            return_stats=return_stats or is_phylip,
        )
        if return_stats or is_phylip:
            topo, lens, stats = res
            if is_phylip:
                ids = tuple(stats.pop("ids"))
        else:
            topo, lens = res
            stats = None

        if neg_as_zero:
            lens = lens.copy()
            lens[lens < 0] = 0.0
        tree_obj = Tree(topo, ids, lens)
        if return_stats:
            return tree_obj, stats
        return tree_obj

    dm_in, ids, _ = _coerce_dm_input(dm, dtype=dtype, allow_phylip_stream=False)
    m = len(ids)

    bb_topo = None
    bb_idx = None
    q_idx = None
    if backbone is not None:
        bb_topo, bb_ids = _extract_backbone_tree(backbone)
        B = len(bb_ids)
        if B < 3:
            raise ValueError("Backbone tree must contain at least 3 taxa.")
        if len(set(bb_ids)) != B:
            raise ValueError("Backbone tree contains duplicate taxon IDs.")
        id_to_idx = {tid: idx for idx, tid in enumerate(ids)}
        if len(id_to_idx) != len(ids):
            raise ValueError("Distance matrix contains duplicate taxon IDs.")
        missing = [tid for tid in bb_ids if tid not in id_to_idx]
        if missing:
            raise ValueError(
                f"Backbone taxon {missing[0]!r} not found in distance matrix."
            )
        bb_set = set(bb_ids)
        bb_idx = np.array([id_to_idx[tid] for tid in bb_ids], dtype=np.intp)
        q_idx = np.array(
            [idx for idx, tid in enumerate(ids) if tid not in bb_set], dtype=np.intp
        )

    def _run_single(perm: np.ndarray | None, want_stats: bool):
        if perm is not None:
            dm_ord = _permute_dm(dm_in, ids, perm)
        elif bb_idx is not None:
            perm = np.concatenate([bb_idx, q_idx])
            dm_ord = _permute_dm(dm_in, ids, perm)
        else:
            dm_ord = dm_in

        if radius is None:
            res = _bme_dfree(
                dm_ord,
                parallel=500,
                threads=threads,
                return_stats=want_stats,
                backbone_topo=bb_topo,
            )
        else:
            res = _bme_radius_r(
                dm_ord,
                radius=int(radius),
                parallel=500,
                threads=threads,
                dtype=dtype,
                return_stats=want_stats,
            )

        if want_stats:
            t_raw, l_raw, st_raw = res
        else:
            t_raw, l_raw = res
            st_raw = None

        if perm is not None and not np.array_equal(perm, np.arange(m, dtype=np.intp)):
            t_raw, l_raw = _remap_topology_taxa(t_raw, l_raw, perm, ids)
        return t_raw, l_raw, st_raw

    if starts_i == 0:
        topo, lens, stats = _run_single(None, return_stats)
    else:
        rng = np.random.default_rng(seed)
        topos: list[np.ndarray] = []
        lens_list: list[np.ndarray] = []
        for _ in range(starts_i):
            if bb_idx is not None:
                perm = np.concatenate([bb_idx, rng.permutation(q_idx)])
            else:
                perm = rng.permutation(m).astype(np.intp)
            t_k, l_k, _ = _run_single(perm, False)
            topos.append(t_k)
            lens_list.append(l_k)

        if starts_i == 1:
            topo, lens = topos[0], lens_list[0]
            stats = {
                "starts": 1,
                "fused": False,
                "start_lengths": [float(lens.sum(dtype=np.float64))],
                "best_start": 0,
            }
        elif fuse:
            topo, lens, fuse_stats = _fuse_topologies(
                topos, dm_in, tol=tol, parallel=500, threads=threads
            )
            stats = {
                "starts": starts_i,
                "fused": True,
                "fuse_stats": fuse_stats,
            }
        else:
            lengths_f64 = [float(l_k.sum(dtype=np.float64)) for l_k in lens_list]
            best_i = int(np.argmin(lengths_f64))
            topo, lens = topos[best_i], lens_list[best_i]
            stats = {
                "starts": starts_i,
                "fused": False,
                "start_lengths": lengths_f64,
                "best_start": best_i,
            }

    if neg_as_zero:
        lens = lens.copy()
        lens[lens < 0] = 0.0

    tree_obj = Tree(topo, ids, lens)
    if return_stats:
        return tree_obj, stats
    return tree_obj


def nni(
    tree,
    dm,
    *,
    batch: bool = False,
    tol: float = 1e-7,
    neg_as_zero: bool = True,
    dtype=np.float64,
    threads: int | None = None,
    return_stats: bool = False,
):
    """Refine a phylogenetic tree via :math:`\\Delta`-Free Exact Balanced NNI (:math:`O(n)` RAM).

    Eliminates the :math:`O(n^2)` average-distance matrix of FastME and
    ``scikit-bio`` by maintaining only distant-2 (``ad2``) and distant-3
    (``ad3``) subtree distances (:math:`6N` floats total).

    Parameters
    ----------
    tree : Tree, skbio.TreeNode, str, or Path
        Initial strictly bifurcating tree (rooted or unrooted).
    dm : ndarray, (ndarray, ids), LazyDistanceMatrix, skbio.DistanceMatrix, or Path
        Pairwise distance matrix, matrix-free provider, or PHYLIP distance file.
    batch : bool, default=False
        If ``False`` (default), performs exact steepest-descent BNNI (1 swap per
        step, mathematically equivalent to Desper & Gascuel 2002 / FastME). If
        ``True``, applies simultaneous vertex-disjoint improving swaps per round
        (Guindon & Gascuel 2003 / PhyML) with an exact ``float64`` rollback guard.
    tol : float, default=1e-7
        Minimum strict decrease in ``float64`` total tree length required to
        accept a move.
    neg_as_zero : bool, default=True
        Clamp negative branch lengths to ``0.0`` in the returned tree.
    dtype : numpy dtype, default=np.float64
        Working precision when loading a PHYLIP file from disk.
    threads : int, optional
        Maximum number of OpenMP threads.
    return_stats : bool, default=False
        If True, return ``(tree, stats)`` with swap and round counts.

    Returns
    -------
    tree : Tree
        Refined unrooted phylogenetic tree with balanced branch lengths.
    stats : dict, optional
        Returned only when ``return_stats=True``.

    Notes
    -----
    For wide sequence alignments (e.g., concatenated protein MSAs) at moderate
    taxa counts (``n <= 20,000``) when RAM permits, materializing
    ``(dm.to_dense(threads=...), dm.ids)`` once before multi-round ``nni`` /
    ``spr`` avoids repeated on-the-fly distance recomputation and yields a
    substantial speedup.

    See Also
    --------
    bme : Initial BME tree reconstruction.
    spr : Subtree Pruning and Regrafting refinement.

    Examples
    --------
    >>> import numpy as np
    >>> import bmel
    >>> dm = np.array([
    ...     [0.0, 0.2, 0.6, 0.6],
    ...     [0.2, 0.0, 0.6, 0.6],
    ...     [0.6, 0.6, 0.0, 0.2],
    ...     [0.6, 0.6, 0.2, 0.0],
    ... ])
    >>> ids = ["a", "b", "c", "d"]
    >>> tree = bmel.bme((dm, ids))
    >>> refined = bmel.nni(tree, (dm, ids))
    >>> round(refined.total_length, 4)
    0.8
    """
    dm_in, ids, out_dtype = _coerce_dm_input(dm, dtype=dtype, allow_phylip_stream=False)
    topo = _coerce_tree_input(tree, ids)
    lens = np.empty(topo.shape[0], dtype=out_dtype)

    res = _bnni_dfree(
        dm_in,
        topo,
        order=None,
        lens=lens,
        tol=tol,
        batch=batch,
        parallel=500,
        threads=threads,
        return_stats=return_stats,
    )
    if return_stats:
        topo, lens, stats = res
    else:
        topo, lens = res
        stats = None

    if neg_as_zero:
        lens = lens.copy()
        lens[lens < 0] = 0.0

    tree_obj = Tree(topo, ids, lens)
    if return_stats:
        return tree_obj, stats
    return tree_obj


def spr(
    tree,
    dm,
    *,
    max_dist: int | None = None,
    batch: bool = False,
    tol: float = 1e-7,
    neg_as_zero: bool = True,
    dtype=np.float64,
    threads: int | None = None,
    max_rounds: int | None = None,
    return_stats: bool = False,
):
    """Refine a phylogenetic tree via Heavy-Light Exact or Radius-:math:`r` Balanced SPR.

    Uses a two-pass Heavy-Light engine (Sethi-Ullman bottom-up + preorder
    top-down disjoint-pair matvec) requiring strictly :math:`O(n \\log n)`
    working RAM and :math:`O(n^2)` time per round—completely eliminating the
    :math:`O(n^2)` subtree distance matrix of FastME 2.0 and ``scikit-bio``.

    Parameters
    ----------
    tree : Tree, skbio.TreeNode, str, or Path
        Initial strictly bifurcating tree (rooted or unrooted).
    dm : ndarray, (ndarray, ids), LazyDistanceMatrix, skbio.DistanceMatrix, or Path
        Pairwise distance matrix, matrix-free provider, or PHYLIP distance file.
    max_dist : int, optional
        Maximum topological regraft distance :math:`r` from the prune site.
        When ``None`` (default), evaluates **all** :math:`O(n^2)` candidate
        SPR moves exactly (mathematically equivalent to Hordijk & Gascuel 2005
        / FastME 2.0 when ``batch=False``). Setting an integer ``r`` (e.g.,
        ``8`` or ``10``) restricts regrafts to distance :math:`\\le r` (Hordijk
        & Gascuel 2005, §6).
    batch : bool, default=False
        If ``False`` (default), exact steepest descent (1 move per round). If
        ``True``, applies all collision-free improving SPR moves per round
        (extending Guindon & Gascuel 2003) with a strict ``float64`` rollback
        guard and single-move fallback—typically converging in 10–40 rounds.
    tol : float, default=1e-7
        Minimum strict decrease in ``float64`` total tree length required to
        accept a move.
    neg_as_zero : bool, default=True
        Clamp negative branch lengths to ``0.0`` in the returned tree.
    dtype : numpy dtype, default=np.float64
        Working precision when loading a PHYLIP file from disk.
    threads : int, optional
        Maximum number of OpenMP threads.
    max_rounds : int, optional
        Optional cap on the number of SPR rounds (``None`` runs to convergence).
    return_stats : bool, default=False
        If True, return ``(tree, stats)`` with move and round counts.

    Returns
    -------
    tree : Tree
        Refined unrooted phylogenetic tree with balanced branch lengths.
    stats : dict, optional
        Returned only when ``return_stats=True``.

    Notes
    -----
    For wide sequence alignments (e.g., concatenated protein MSAs) at moderate
    taxa counts (``n <= 20,000``) when RAM permits, materializing
    ``(dm.to_dense(threads=...), dm.ids)`` once before multi-round ``nni`` /
    ``spr`` avoids repeated on-the-fly distance recomputation and yields a
    substantial speedup.

    See Also
    --------
    bme : Initial BME tree reconstruction.
    nni : Balanced NNI refinement (recommended before SPR on large trees).

    Examples
    --------
    >>> import numpy as np
    >>> import bmel
    >>> dm = np.array([
    ...     [0.0, 0.2, 0.6, 0.6],
    ...     [0.2, 0.0, 0.6, 0.6],
    ...     [0.6, 0.6, 0.0, 0.2],
    ...     [0.6, 0.6, 0.2, 0.0],
    ... ])
    >>> ids = ["a", "b", "c", "d"]
    >>> tree = bmel.bme((dm, ids))
    >>> refined = bmel.spr(tree, (dm, ids), batch=True)
    >>> round(refined.total_length, 4)
    0.8
    """
    dm_in, ids, out_dtype = _coerce_dm_input(dm, dtype=dtype, allow_phylip_stream=False)
    topo = _coerce_tree_input(tree, ids)
    lens = np.empty(topo.shape[0], dtype=out_dtype)

    res = _bspr_dfree(
        dm_in,
        topo,
        order=None,
        lens=lens,
        max_dist=max_dist,
        tol=tol,
        batch=batch,
        parallel=500,
        threads=threads,
        max_rounds=max_rounds,
        return_stats=return_stats,
    )
    if return_stats:
        topo, lens, stats = res
    else:
        topo, lens = res
        stats = None

    if neg_as_zero:
        lens = lens.copy()
        lens[lens < 0] = 0.0

    tree_obj = Tree(topo, ids, lens)
    if return_stats:
        return tree_obj, stats
    return tree_obj
