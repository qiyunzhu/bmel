"""Exact Fixed-Backbone Balanced Minimum Evolution (BME) Phylogenetic Placement.

Places any number of query taxa onto a fixed binary backbone tree under the
exact Pauplin (2000) / Desper & Gascuel (2002) BME criterion in :math:`O(Q \\cdot B)`
time and :math:`O(B)` working memory, supporting both dense matrices and
matrix-free :class:`~bmel.LazyDistanceMatrix` inputs.

Outputs a :class:`Placements` object with native zero-dependency ``.jplace``
v3 JSON serialization (Matsen et al. 2012) and direct :meth:`~Placements.graft`
tree construction.
"""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ._bme_dfree import _compute_tree_ad2
from ._c_bme_dfree import bal_place_batch, get_num_threads
from ._io import _format_newick_label, read_newick
from ._lazy_dm import LazyDistanceMatrix
from ._tree import Tree


def _extract_backbone_tree(tree) -> tuple[np.ndarray, tuple[str, ...]]:
    """Coerce ``tree`` into ``(topology, bb_ids)`` rooted at ``bb_ids[0]``."""
    if isinstance(tree, Tree):
        return tree.topology.copy(), tree.ids

    if isinstance(tree, (str, Path)):
        topo, bb_ids, _ = read_newick(tree, ids=None)
        return topo, bb_ids

    if hasattr(tree, "tips") and hasattr(tree, "preorder"):
        t_obj = Tree.from_skbio(tree)
        return t_obj.topology.copy(), t_obj.ids

    raise TypeError(
        f"Unsupported backbone tree type {type(tree).__name__!r}. "
        "Expected `bmel.Tree`, `skbio.TreeNode`, Newick string, or file path."
    )


def _write_jplace_newick(
    tree: np.ndarray,
    ids: tuple[str, ...],
    lens: np.ndarray,
    neg_as_zero: bool = True,
    precision: int = 10,
) -> str:
    """Format flattened tree as a `.jplace` v3 Newick string with `{edge_num}` tags."""
    fmt_len = f":{{:.{precision}g}}"

    def _edge_suffix(node: int) -> str:
        val = float(lens[node])
        if neg_as_zero and val < 0.0:
            val = 0.0
        return fmt_len.format(val) + f"{{{node}}}"

    out: list[str] = ["("]

    def _emit_subtree(start: int):
        stk: list[tuple[int, int]] = [(start, 0)]
        while stk:
            u, st = stk.pop()
            lft = int(tree[u, 0])
            if lft == 0:
                tax = int(tree[u, 1])
                out.append(_format_newick_label(ids[tax]) + _edge_suffix(u))
            elif st == 0:
                out.append("(")
                stk.append((u, 2))
                stk.append((int(tree[u, 1]), 0))
                stk.append((u, 1))
                stk.append((lft, 0))
            elif st == 1:
                out.append(",")
            else:
                out.append(")" + _edge_suffix(u))

    _emit_subtree(int(tree[0, 0]))
    out.append(",")
    _emit_subtree(int(tree[0, 1]))
    out.append(",")
    out.append(_format_newick_label(ids[0]) + _edge_suffix(0))
    out.append(f"){{{int(tree.shape[0])}}};")
    return "".join(out)


def _place_queries_on_backbone(
    bb_topo: np.ndarray,
    bb_ad2: np.ndarray,
    bb_order: np.ndarray,
    dm_source: np.ndarray | LazyDistanceMatrix,
    B: int,
    n_q: int,
    *,
    query_indices: np.ndarray | None = None,
    bb_indices: np.ndarray | None = None,
    col_dm: LazyDistanceMatrix | None = None,
    parallel: bool | int = 500,
    threads: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run exact fixed-backbone BME placement for ``n_q`` queries.

    When ``query_indices`` and ``bb_indices`` are omitted, ``dm_source`` must
    have backbone taxa at ``0 .. B - 1`` and query taxa at ``B .. B + n_q - 1``.
    When provided, streams query tiles directly via zero-copy ``cross_block``
    against the small pre-sliced ``col_dm`` backbone buffer.
    """
    n_bb = int(bb_topo.shape[0])
    out_edge = np.empty(n_q, dtype=np.intp)
    out_delta_L = np.empty(n_q, dtype=np.float64)
    out_pendant = np.empty(n_q, dtype=np.float64)
    out_distal = np.empty(n_q, dtype=np.float64)
    out_d_low = np.empty(n_q, dtype=np.float64)
    out_d_up = np.empty(n_q, dtype=np.float64)

    if n_q == 0:
        return out_edge, out_delta_L, out_pendant, out_distal, out_d_low, out_d_up

    is_lazy = isinstance(dm_source, LazyDistanceMatrix)
    if is_lazy and dm_source.is_dense:
        dm_source = dm_source._state["data"]
        is_lazy = False

    if threads is not None and int(threads) < 1:
        raise ValueError(f"`threads` must be a positive integer, got {threads!r}.")
    dtype = dm_source.dtype
    max_t = get_num_threads()
    avail_threads = max_t if threads is None else min(int(threads), max_t)
    if avail_threads <= 1 or not parallel:
        use_par = False
        num_threads = 1
    elif parallel is True:
        use_par = True
        num_threads = avail_threads
    else:
        use_par = (n_q * B) >= max(4096, int(parallel) * 8)
        num_threads = avail_threads if use_par else 1

    n_thr = num_threads if use_par else 1
    thr_adkl = np.empty((n_thr, n_bb), dtype=np.float64)
    thr_adku = np.empty((n_thr, n_bb), dtype=np.float64)
    thr_lens = np.empty((n_thr, n_bb), dtype=np.float64)

    max_tile_bytes = 16 * 1024 * 1024
    tile_rows = max(8, min(512, max_tile_bytes // max(1, B * dtype.itemsize)))
    tile_rows = min(tile_rows, n_q)
    tile_buf = np.empty((tile_rows, B), dtype=dtype)

    q0 = 0
    while q0 < n_q:
        q1 = min(q0 + tile_rows, n_q)
        nt = q1 - q0
        if query_indices is None or bb_indices is None:
            if not is_lazy:
                tile_view = tile_buf[:nt]
                np.copyto(tile_view, dm_source[B + q0 : B + q1, :B])
            else:
                row_idx = np.arange(B + q0, B + q1, dtype=np.intp)
                tile_view = dm_source.row_block(
                    row_idx, B, out=tile_buf[:nt], threads=num_threads
                )
        else:
            q_slice = query_indices[q0:q1]
            if not is_lazy:
                tile_view = tile_buf[:nt]
                np.copyto(tile_view, dm_source[q_slice[:, None], bb_indices[None, :]])
            else:
                tile_view = dm_source.cross_block(
                    q_slice, bb_indices, col_dm=col_dm, out=tile_buf[:nt], threads=num_threads
                )

        has_nan = bal_place_batch(
            tile_view,
            nt,
            bb_ad2,
            bb_topo,
            bb_order,
            thr_adkl,
            thr_adku,
            thr_lens,
            out_edge[q0:q1],
            out_delta_L[q0:q1],
            out_pendant[q0:q1],
            out_distal[q0:q1],
            out_d_low[q0:q1],
            out_d_up[q0:q1],
            use_par,
            num_threads,
        )
        if has_nan:
            raise ValueError(
                "Non-finite (NaN or Inf) distance encountered during phylogenetic placement. "
                "For alignments with zero-overlap or saturated pairs, pass `max_dist` "
                "(e.g., 1.0 for pdist, 5.0 for DNA JC69/K2P, 20.0 for protein JC20)."
            )
        q0 = q1

    return out_edge, out_delta_L, out_pendant, out_distal, out_d_low, out_d_up


class Placements:
    """Container for exact fixed-backbone BME phylogenetic placements.

    Attributes
    ----------
    backbone : Tree
        Reference backbone tree with exact balanced branch lengths.
    query_ids : tuple of str
        Identifiers of placed query taxa (length ``Q``).
    edges : ndarray of shape (Q,), intp
        Optimal backbone edge index (node ID in ``0 .. 2B - 4``) for each query.
    delta_L : ndarray of shape (Q,), float64
        Exact Pauplin balanced tree-length increase of inserting each query
        individually onto its optimal backbone edge.
    pendant : ndarray of shape (Q,), float64
        Exact pendant branch length of each placed query.
    distal : ndarray of shape (Q,), float64
        Exact distal branch length from the distal endpoint of ``edges[i]``
        (``backbone.ids[0]`` for edge ``0``, node ``e`` for edge ``e > 0``) to
        the attachment point. Edge indices ``e`` are the backbone's flattened
        topology node IDs (``0 .. 2B - 4``) and are also used as ``edge_num``
        in ``.jplace`` output.
    d_low : ndarray of shape (Q,), float64
        Exact balanced distance :math:`\\delta(q_i, e^L)` to the lower subtree
        of the attachment edge.
    d_up : ndarray of shape (Q,), float64
        Exact balanced distance :math:`\\delta(q_i, e^U)` to the upper subtree
        of the attachment edge.
    """

    def __init__(
        self,
        backbone: Tree,
        query_ids: tuple[str, ...],
        edges: np.ndarray,
        delta_L: np.ndarray,
        pendant: np.ndarray,
        distal: np.ndarray,
        d_low: np.ndarray,
        d_up: np.ndarray,
    ):
        self.backbone = backbone
        self.query_ids = tuple(str(x) for x in query_ids)
        q = len(self.query_ids)
        self.edges = np.ascontiguousarray(edges, dtype=np.intp)
        self.delta_L = np.ascontiguousarray(delta_L, dtype=np.float64)
        self.pendant = np.ascontiguousarray(pendant, dtype=np.float64)
        self.distal = np.ascontiguousarray(distal, dtype=np.float64)
        self.d_low = np.ascontiguousarray(d_low, dtype=np.float64)
        self.d_up = np.ascontiguousarray(d_up, dtype=np.float64)
        for name, arr in (
            ("edges", self.edges),
            ("delta_L", self.delta_L),
            ("pendant", self.pendant),
            ("distal", self.distal),
            ("d_low", self.d_low),
            ("d_up", self.d_up),
        ):
            if arr.ndim != 1 or arr.shape[0] != q:
                raise ValueError(
                    f"`{name}` must be 1D of length {q}, got shape {arr.shape}."
                )
        n_edges = int(backbone.topology.shape[0])
        if q > 0 and (int(self.edges.min()) < 0 or int(self.edges.max()) >= n_edges):
            raise IndexError(
                f"`edges` contains index out of range [0, {n_edges})."
            )

    def __len__(self) -> int:
        return len(self.query_ids)

    def __repr__(self) -> str:
        return (
            f"Placements(n_queries={len(self)}, "
            f"backbone_taxa={self.backbone.n_taxa})"
        )

    def to_jplace(
        self,
        neg_as_zero: bool = True,
        precision: int = 10,
    ) -> dict:
        """Convert placements to a `.jplace` v3 dictionary (Matsen et al. 2012).

        Parameters
        ----------
        neg_as_zero : bool, default=True
            Clamp negative branch/pendant lengths to ``0.0`` and clamp distal
            lengths to ``[0, edge_length]``.
        precision : int, default=10
            Significant digits for branch lengths in the embedded Newick string.

        Returns
        -------
        dict
            JSON-serializable ``.jplace`` v3 object.
        """
        from . import __version__

        bb = self.backbone
        tree_str = _write_jplace_newick(
            bb.topology, bb.ids, bb.lengths, neg_as_zero=neg_as_zero, precision=precision
        )
        fmt_len = f"{{:.{precision}g}}"
        placements_list = []
        for i, qid in enumerate(self.query_ids):
            e = int(self.edges[i])
            dl = float(self.delta_L[i])
            pend = float(self.pendant[i])
            dist = float(self.distal[i])
            if neg_as_zero:
                elen = max(0.0, float(bb.lengths[e]))
                elen_fmt = float(fmt_len.format(elen))
                pend = max(pend, 0.0)
                dist = min(max(dist, 0.0), elen_fmt)
            placements_list.append(
                {
                    "p": [[e, -dl, 1.0, dist, pend]],
                    "n": [qid],
                }
            )
        return {
            "tree": tree_str,
            "fields": [
                "edge_num",
                "likelihood",
                "like_weight_ratio",
                "distal_length",
                "pendant_length",
            ],
            "placements": placements_list,
            "metadata": {
                "invocation": "bmel.place",
                "version": __version__,
                "criterion": "BME",
            },
            "version": 3,
        }

    def write_jplace(
        self,
        path: str | Path,
        neg_as_zero: bool = True,
        precision: int = 10,
    ) -> str:
        """Write placements to a `.jplace` v3 JSON file (or ``"-"`` for stdout).

        Returns
        -------
        str
            The formatted JSON text.
        """
        text = json.dumps(
            self.to_jplace(neg_as_zero=neg_as_zero, precision=precision),
            indent=2,
            allow_nan=False,
        ) + "\n"
        if str(path) == "-":
            sys.stdout.write(text)
        else:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(text)
        return text

    def graft(self, neg_as_zero: bool = True) -> Tree:
        """Graft all placed queries directly onto the backbone tree in :math:`O(B + Q)` time.

        Queries landing on the same backbone edge are attached sequentially
        along that edge in ascending order of distal length, producing a
        strictly bifurcating :class:`~bmel.Tree` on ``B + Q`` taxa.

        Each query's placement edge and tree-length increase :math:`\\Delta L`
        are exact for the unmodified backbone. Grafted branch lengths are exact
        (identical to a global Pauplin pass) when at most one query lands on each
        backbone edge. When several queries share an edge, or on non-additive
        distance matrices, the untouched backbone branches keep their backbone
        lengths and the split segments use the locally computed distal/pendant
        lengths, so ``graft().total_length`` can differ slightly from the global
        balanced length of the grafted topology (see :func:`~bmel.dnc`).

        Parameters
        ----------
        neg_as_zero : bool, default=True
            Clamp negative branch lengths to ``0.0``.

        Returns
        -------
        Tree
            Grafted binary phylogenetic tree with ``backbone.ids + query_ids``.
        """
        bb = self.backbone
        B = bb.n_taxa
        Q = len(self.query_ids)
        if Q == 0:
            t_out = bb.copy()
            if neg_as_zero:
                t_out.lengths[t_out.lengths < 0.0] = 0.0
            return t_out

        n_bb = 2 * B - 3
        n_tot = 2 * (B + Q) - 3
        topo = np.empty((n_tot, 4), dtype=np.intp)
        lens = np.empty(n_tot, dtype=np.float64)
        topo[:n_bb] = bb.topology
        lens[:n_bb] = bb.lengths
        if neg_as_zero:
            lens[:n_bb] = np.maximum(lens[:n_bb], 0.0)

        # Group queries by target edge
        edge_groups: dict[int, list[int]] = {}
        for qi in range(Q):
            e = int(self.edges[qi])
            edge_groups.setdefault(e, []).append(qi)

        next_node = n_bb

        for e, q_list in edge_groups.items():
            # Sort queries ascending by distal length along edge `e`
            elen = float(lens[e])
            dists = []
            for qi in q_list:
                d_val = float(self.distal[qi])
                if neg_as_zero:
                    d_val = min(max(0.0, d_val), elen)
                dists.append((d_val, qi))
            dists.sort(key=lambda x: x[0])

            c = len(dists)

            if e == 0:
                # Edge 0 connects taxon 0 (distal) and old internal node 0 (proximal).
                # Move old internal node 0 to a fresh node slot `old0`.
                old0 = next_node
                next_node += 1
                old_l = int(topo[0, 0])
                old_r = int(topo[0, 1])
                topo[old0, 0] = old_l
                topo[old0, 1] = old_r
                topo[old_l, 2] = old0
                topo[old_r, 2] = old0

                # Build chain from taxon 0 (slot 0) down to `old0`:
                # node `0` is internal node for dists[0]; internal nodes for
                # dists[1..c-1] are freshly allocated.
                chain_nodes = [0] + [next_node + idx for idx in range(c - 1)]
                next_node += c - 1

                prev_d = 0.0
                for idx, (d_val, qi) in enumerate(dists):
                    v = chain_nodes[idx]
                    q_leaf = next_node
                    next_node += 1
                    nxt = chain_nodes[idx + 1] if idx + 1 < c else old0

                    pend = float(self.pendant[qi])
                    if neg_as_zero and pend < 0.0:
                        pend = 0.0

                    seg_len = d_val - prev_d
                    if neg_as_zero and seg_len < 0.0:
                        seg_len = 0.0
                    lens[v] = seg_len
                    prev_d = d_val

                    topo[v, 0] = nxt
                    topo[v, 1] = q_leaf
                    if idx == 0:
                        topo[v, 2] = 0
                        topo[v, 3] = 0
                    else:
                        par_v = chain_nodes[idx - 1]
                        sib_v = int(topo[par_v, 1])
                        topo[v, 2] = par_v
                        topo[v, 3] = sib_v

                    topo[q_leaf, 0] = 0
                    topo[q_leaf, 1] = B + qi
                    topo[q_leaf, 2] = v
                    topo[q_leaf, 3] = nxt
                    lens[q_leaf] = pend

                # Wire `old0` as left child of last chain node
                last_v = chain_nodes[-1]
                last_q = int(topo[last_v, 1])
                topo[old0, 2] = last_v
                topo[old0, 3] = last_q
                rem_len = elen - prev_d
                if neg_as_zero and rem_len < 0.0:
                    rem_len = 0.0
                lens[old0] = rem_len
            else:
                # Edge e > 0 connects node `e` (distal) and `par = parent(e)` (proximal).
                # From `par` down to `e`, queries appear in descending distal order.
                par = int(topo[e, 2])
                sib = int(topo[e, 3])
                side = 0 if int(topo[par, 0]) == e else 1

                # Allocate internal nodes v_0 .. v_{c-1} where v_0 attaches to `e`
                # and v_{c-1} attaches to `par`.
                chain_nodes = [next_node + idx for idx in range(c)]
                next_node += c

                top_v = chain_nodes[-1]
                topo[par, side] = top_v
                topo[sib, 3] = top_v

                for idx in range(c - 1, -1, -1):
                    d_val, qi = dists[idx]
                    v = chain_nodes[idx]
                    q_leaf = next_node
                    next_node += 1
                    child_below = chain_nodes[idx - 1] if idx > 0 else e

                    pend = float(self.pendant[qi])
                    if neg_as_zero and pend < 0.0:
                        pend = 0.0

                    if idx == c - 1:
                        par_v = par
                        sib_v = sib
                        seg_len = elen - d_val
                    else:
                        par_v = chain_nodes[idx + 1]
                        sib_v = int(topo[par_v, 1])
                        seg_len = dists[idx + 1][0] - d_val
                    if neg_as_zero and seg_len < 0.0:
                        seg_len = 0.0

                    topo[v, 0] = child_below
                    topo[v, 1] = q_leaf
                    topo[v, 2] = par_v
                    topo[v, 3] = sib_v
                    lens[v] = seg_len

                    topo[q_leaf, 0] = 0
                    topo[q_leaf, 1] = B + qi
                    topo[q_leaf, 2] = v
                    topo[q_leaf, 3] = child_below
                    lens[q_leaf] = pend

                # Wire original node `e` as left child of chain_nodes[0]
                bot_v = chain_nodes[0]
                bot_q = int(topo[bot_v, 1])
                topo[e, 2] = bot_v
                topo[e, 3] = bot_q
                bot_len = dists[0][0]
                if neg_as_zero and bot_len < 0.0:
                    bot_len = 0.0
                lens[e] = bot_len

        return Tree(topo, bb.ids + self.query_ids, lens)


def place(
    tree,
    dm,
    queries: Sequence[str] | None = None,
    *,
    neg_as_zero: bool = True,
    dtype=np.float64,
    threads: int | None = None,
) -> Placements:
    """Place query taxa onto a fixed binary backbone tree under exact BME.

    Evaluates every candidate backbone edge in :math:`O(B)` time per query
    (total :math:`O(Q \\cdot B)` time and :math:`O(B)` working RAM), computing
    exact Pauplin tree-length increases, pendant lengths, and distal lengths
    without modifying the backbone topology.

    Parameters
    ----------
    tree : Tree, skbio.TreeNode, str, or Path
        Fixed strictly bifurcating backbone tree on ``B >= 3`` taxa.
    dm : ndarray, (ndarray, ids), LazyDistanceMatrix, skbio.DistanceMatrix, or Path
        Pairwise distance matrix or matrix-free provider containing all
        backbone taxa and all query taxa.
    queries : sequence of str, optional
        Query taxon identifiers to place. If ``None`` (default), places all
        taxa present in ``dm`` that are not in ``tree`` (preserving ``dm`` order).
    neg_as_zero : bool, default=True
        Clamp negative branch lengths on the returned ``backbone`` tree to ``0.0``.
    dtype : numpy dtype, default=np.float64
        Working precision when reading a PHYLIP distance file from disk.
    threads : int, optional
        Maximum number of OpenMP threads.

    Returns
    -------
    Placements
        Exact placement results supporting :meth:`~Placements.to_jplace`,
        :meth:`~Placements.write_jplace`, and :meth:`~Placements.graft`.

    See Also
    --------
    bme : Reconstruct a tree from scratch or grow a backbone sequentially.
    dnc : Recursive Virtual-Anchor Divide-and-Conquer BME using exact placement.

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
    >>> bb = bmel.bme((dm[:3, :3], ids[:3]))
    >>> pl = bmel.place(bb, (dm, ids))
    >>> len(pl), pl.graft().n_taxa
    (1, 4)
    """
    from ._api import _coerce_dm_input

    dm_in, dm_ids, _ = _coerce_dm_input(dm, dtype=dtype, allow_phylip_stream=False)
    bb_topo, bb_ids = _extract_backbone_tree(tree)
    B = len(bb_ids)
    if B < 3:
        raise ValueError("Backbone tree must contain at least 3 taxa.")
    if len(set(bb_ids)) != B:
        raise ValueError("Backbone tree contains duplicate taxon IDs.")

    id_to_idx = {tid: idx for idx, tid in enumerate(dm_ids)}
    if len(id_to_idx) != len(dm_ids):
        raise ValueError("Distance matrix contains duplicate taxon IDs.")

    missing_bb = [tid for tid in bb_ids if tid not in id_to_idx]
    if missing_bb:
        raise ValueError(
            f"Backbone taxa not found in distance matrix (e.g. {missing_bb[0]!r})."
        )

    bb_set = set(bb_ids)
    if queries is None:
        query_ids = tuple(tid for tid in dm_ids if tid not in bb_set)
    else:
        query_ids = tuple(str(q) for q in queries)
        if len(set(query_ids)) != len(query_ids):
            raise ValueError("`queries` contains duplicate taxon IDs.")
        overlap = [q for q in query_ids if q in bb_set]
        if overlap:
            raise ValueError(
                f"Query taxon {overlap[0]!r} is already present in the backbone tree."
            )
        missing_q = [q for q in query_ids if q not in id_to_idx]
        if missing_q:
            raise ValueError(
                f"Query taxon {missing_q[0]!r} not found in distance matrix."
            )

    bb_idx = np.array([id_to_idx[tid] for tid in bb_ids], dtype=np.intp)
    q_idx = np.array([id_to_idx[qid] for qid in query_ids], dtype=np.intp)

    # Slice ONLY the B-taxon backbone (L3-resident) — zero full-N copy of queries!
    if isinstance(dm_in, LazyDistanceMatrix):
        bb_dm = dm_in.subset(bb_idx)
        col_dm = bb_dm
    else:
        bb_dm = np.ascontiguousarray(dm_in[np.ix_(bb_idx, bb_idx)])
        col_dm = None

    bb_ad2, bb_lens, bb_L, bb_order, _, _ = _compute_tree_ad2(
        bb_dm, bb_topo, parallel=500, threads=threads
    )
    if not math.isfinite(bb_L) or not np.all(np.isfinite(bb_lens)):
        raise ValueError(
            "Non-finite (NaN or Inf) distance encountered in backbone distance matrix. "
            "For alignments with zero-overlap or saturated pairs, pass `max_dist` "
            "(e.g., 1.0 for pdist, 5.0 for DNA JC69/K2P, 20.0 for protein JC20)."
        )

    edges, delta_L, pendant, distal, d_low, d_up = _place_queries_on_backbone(
        bb_topo,
        bb_ad2,
        bb_order,
        dm_in,
        B,
        len(query_ids),
        query_indices=q_idx,
        bb_indices=bb_idx,
        col_dm=col_dm,
        parallel=500,
        threads=threads,
    )

    bb_lens_out = bb_lens.copy()
    pendant_out = pendant
    distal_out = distal
    if neg_as_zero:
        bb_lens_out[bb_lens_out < 0.0] = 0.0
        if len(query_ids) > 0:
            pendant_out = np.maximum(pendant, 0.0)
            distal_out = np.clip(distal, 0.0, bb_lens_out[edges])
    backbone_tree = Tree(bb_topo, bb_ids, bb_lens_out)

    return Placements(
        backbone=backbone_tree,
        query_ids=query_ids,
        edges=edges,
        delta_L=delta_L,
        pendant=pendant_out,
        distal=distal_out,
        d_low=d_low,
        d_up=d_up,
    )
