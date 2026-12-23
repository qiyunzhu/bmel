"""Command-line interface for ``bmel`` (Balanced Minimum Evolution in Linear Space)."""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

from . import __version__
from ._api import bme, nni, spr
from ._dnc import dnc
from ._fuse import fuse
from ._io import detect_input_format, read_phylip_dm, write_phylip_dm
from ._lazy_dm import LazyDistanceMatrix
from ._place import place
from ._tree import _expand_dedup_tree


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="bmel",
        description=(
            "bmel: Linear-space Balanced Minimum Evolution (BME) phylogenetic "
            "tree reconstruction, NNI/SPR refinement, phylogenetic placement, "
            "tree fusing, and recursive divide-and-conquer from sequence "
            "alignments (FASTA/PHYLIP) or distance matrices (PHYLIP)."
        ),
        epilog=(
            "Examples:\n"
            "  bmel -i dists.phy.gz -o tree.nwk -v\n"
            "  bmel -i aln.fa.gz --metric jc69 --max-dist 5.0 --nni --spr --batch -o tree.nwk\n"
            "  bmel -i aln.fa.gz --metric k2p --max-dist 5.0 -b bb.nwk --place -o out.jplace\n"
            "  bmel -i big.fa.gz --metric k2p --max-dist 5.0 --divide 10000 --nni --batch -o tree.nwk"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    io_grp = p.add_argument_group("Input / Output")
    io_grp.add_argument(
        "-i",
        "--input",
        required=True,
        type=Path,
        help="Input MSA (FASTA or PHYLIP) or PHYLIP distance matrix (.gz/.xz/.bz2 supported).",
    )
    io_grp.add_argument(
        "-o",
        "--output",
        default="-",
        help=(
            "Output Newick tree file (or .jplace JSON with --place, or PHYLIP "
            "distance matrix with --dist-only); '-' writes to stdout."
        ),
    )
    io_grp.add_argument(
        "-t",
        "--init-tree",
        type=Path,
        default=None,
        help="Existing full-taxon Newick tree file (skips initial BME and runs --nni / --spr refinement).",
    )
    io_grp.add_argument(
        "-b",
        "--backbone",
        type=Path,
        default=None,
        help=(
            "Existing subset backbone Newick tree file. Combined with --place for "
            "exact fixed-backbone placement, with --divide as the top-level backbone, "
            "or alone to grow sequentially via exact BME."
        ),
    )
    io_grp.add_argument(
        "--fuse-trees",
        type=Path,
        nargs="+",
        default=None,
        help="Fuse two or more existing Newick tree files on the same taxa via exact BME Tree-Fusing.",
    )
    io_grp.add_argument(
        "--input-format",
        choices=("auto", "fasta", "phylip-aln", "phylip-dm"),
        default="auto",
        help="Explicit input file format ('auto' detects from file header).",
    )
    io_grp.add_argument(
        "--dist-only",
        action="store_true",
        help="Compute pairwise distances from an alignment and write a lower-triangular PHYLIP matrix.",
    )

    dist_grp = p.add_argument_group("Sequence Distance Options (for MSA inputs)")
    dist_grp.add_argument(
        "--seqtype",
        choices=("auto", "nucl", "dna", "rna", "protein", "generic"),
        default="auto",
        help="Sequence alphabet ('auto' infers from metric/filename).",
    )
    dist_grp.add_argument(
        "--metric",
        choices=("pdist", "jc69", "k2p", "f81", "jc20", "hamming"),
        default="pdist",
        help="Evolutionary distance metric.",
    )
    dist_grp.add_argument(
        "--gamma",
        type=float,
        default=None,
        help="Optional gamma shape parameter (> 0) for rate heterogeneity.",
    )
    dist_grp.add_argument(
        "--max-dist",
        type=float,
        default=None,
        help=(
            "Clamp saturated / zero-overlap / large distances to this upper bound "
            "(e.g., 1.0 for pdist, 5.0 for DNA JC69/K2P, 20.0 for protein JC20)."
        ),
    )
    dist_grp.add_argument(
        "--shared-by-all",
        action="store_true",
        help="Complete deletion (keep only sites valid across all sequences; default is pairwise deletion).",
    )
    dist_grp.add_argument(
        "--dedup",
        action="store_true",
        help=(
            "Deduplicate identical aligned sequences before tree building/refinement "
            "and re-attach duplicates as balanced zero-length binary subtrees at the end "
            "(alignment inputs only; exact under BME)."
        ),
    )

    wf_grp = p.add_argument_group("Workflows (Placement, Divide-and-Conquer & Multi-Start)")
    wf_grp.add_argument(
        "--place",
        action="store_true",
        help="Place query taxa onto --backbone under exact BME and write a .jplace v3 JSON file.",
    )
    wf_grp.add_argument(
        "--graft",
        action="store_true",
        help="With --place, graft placed queries onto the backbone and output a Newick tree instead of .jplace.",
    )
    wf_grp.add_argument(
        "--divide",
        type=int,
        default=None,
        metavar="MAX_SIZE",
        help=(
            "Run recursive Virtual-Anchor Divide-and-Conquer BME with maximum "
            "subproblem size MAX_SIZE (>= 4). Combine with --nni / --spr to "
            "refine each subproblem at every recursion level."
        ),
    )
    wf_grp.add_argument(
        "--starts",
        type=int,
        default=0,
        metavar="K",
        help="Number of randomly shuffled taxon-order starts (0 = original order; K >= 1 returns best or fused tree).",
    )
    wf_grp.add_argument(
        "--fuse",
        action="store_true",
        help="With --starts >= 2, combine candidate trees via exact BME Tree-Fusing (Goloboff 1999).",
    )
    wf_grp.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for taxon-order shuffling with --starts.",
    )

    tree_grp = p.add_argument_group("Tree Reconstruction & Refinement")
    tree_grp.add_argument(
        "--radius",
        type=int,
        default=None,
        help=(
            "Use single-pass streaming Radius-R Sparse Delta_R BME heuristic "
            "(recommended 10 or 12 for wide MSAs or large compressed PHYLIP files; "
            "omit for 100%% exact Delta-Free BME)."
        ),
    )
    tree_grp.add_argument(
        "--nni",
        action="store_true",
        help="Refine tree (or each --divide subproblem) with Delta-Free Exact Balanced NNI (O(n) RAM).",
    )
    tree_grp.add_argument(
        "--spr",
        action="store_true",
        help="Refine tree (or each --divide subproblem) with Heavy-Light Exact or Radius-r Balanced SPR (O(n log n) RAM).",
    )
    tree_grp.add_argument(
        "--spr-radius",
        type=int,
        default=None,
        help="Optional max regraft topological distance r for SPR (e.g., 8 or 10; omit for unbounded exact SPR).",
    )
    tree_grp.add_argument(
        "--batch",
        action="store_true",
        help="Apply simultaneous non-overlapping improving moves per round in NNI/SPR (Guindon & Gascuel 2003).",
    )
    tree_grp.add_argument(
        "--tol",
        type=float,
        default=1e-7,
        help="Convergence tolerance on strict float64 tree-length decrease in NNI/SPR/fuse.",
    )
    tree_grp.add_argument(
        "--max-rounds",
        type=int,
        default=None,
        help="Optional maximum number of SPR rounds.",
    )
    tree_grp.add_argument(
        "--keep-neg",
        action="store_true",
        help="Preserve negative branch lengths instead of clamping to 0.0.",
    )

    perf_grp = p.add_argument_group("Performance & Precision")
    perf_grp.add_argument(
        "--dtype",
        choices=("float64", "float32"),
        default="float64",
        help="Working floating-point precision.",
    )
    perf_grp.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Number of OpenMP threads (default: all available cores).",
    )
    perf_grp.add_argument(
        "--materialize-dm",
        action="store_true",
        help="Materialize dense O(n^2) distance matrix in RAM before NNI/SPR (faster for n <= 20k).",
    )
    perf_grp.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print progress, timing, and tree length summary to stderr.",
    )
    return p


def _log(verbose: bool, msg: str):
    if verbose:
        sys.stderr.write(f"[bmel] {msg}\n")
        sys.stderr.flush()


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.input.exists():
        parser.error(f"Input file not found: {args.input}")
    if args.init_tree is not None and not args.init_tree.exists():
        parser.error(f"Initial tree file not found: {args.init_tree}")
    if args.backbone is not None and not args.backbone.exists():
        parser.error(f"Backbone tree file not found: {args.backbone}")
    if args.fuse_trees is not None:
        for fp in args.fuse_trees:
            if not fp.exists():
                parser.error(f"Tree file for --fuse-trees not found: {fp}")
    if args.dist_only and (
        args.init_tree is not None
        or args.backbone is not None
        or args.place
        or args.divide is not None
        or args.fuse_trees is not None
    ):
        parser.error("--dist-only cannot be combined with tree reconstruction or placement flags.")
    if args.init_tree is not None and (args.backbone is not None or args.place or args.divide is not None):
        parser.error("--init-tree cannot be combined with --backbone, --place, or --divide.")
    if args.fuse_trees is not None and (
        args.init_tree is not None
        or args.backbone is not None
        or args.place
        or args.divide is not None
    ):
        parser.error(
            "--fuse-trees cannot be combined with --init-tree, --backbone, --place, or --divide."
        )
    if args.init_tree is not None and not (args.nni or args.spr):
        parser.error("--init-tree requires at least one of --nni or --spr.")
    if args.place and args.backbone is None:
        parser.error("--place requires --backbone PATH.")
    if args.graft and not args.place:
        parser.error("--graft requires --place.")
    if args.place and args.divide is not None:
        parser.error("--place and --divide are mutually exclusive.")
    if args.starts < 0:
        parser.error("--starts must be >= 0.")
    if args.fuse and args.starts < 2:
        parser.error(
            "--fuse requires --starts K with K >= 2 "
            "(or use --fuse-trees to fuse existing Newick files)."
        )
    if args.divide is not None and args.divide < 4:
        parser.error("--divide MAX_SIZE must be >= 4.")
    if args.dedup and (
        args.dist_only
        or args.init_tree is not None
        or args.backbone is not None
        or args.place
        or args.fuse_trees is not None
    ):
        parser.error(
            "--dedup is supported for raw sequence alignment tree reconstruction only "
            "(not --init-tree, --backbone, --place, --fuse-trees, or --dist-only)."
        )

    # Reject flags that a given workflow would otherwise silently ignore.
    if args.place:
        ignored = [
            flag
            for flag, active in (
                ("--nni", args.nni),
                ("--spr", args.spr),
                ("--spr-radius", args.spr_radius is not None),
                ("--starts", args.starts > 0),
                ("--fuse", args.fuse),
                ("--seed", args.seed is not None),
                ("--radius", args.radius is not None),
                ("--max-rounds", args.max_rounds is not None),
                ("--batch", args.batch),
                ("--materialize-dm", args.materialize_dm),
            )
            if active
        ]
        if ignored:
            parser.error(
                f"--place cannot be combined with {', '.join(ignored)} "
                "(placement is exact, against a fixed --backbone)."
            )
    if args.init_tree is not None:
        ignored = [
            flag
            for flag, active in (
                ("--radius", args.radius is not None),
                ("--starts", args.starts > 0),
                ("--fuse", args.fuse),
                ("--seed", args.seed is not None),
            )
            if active
        ]
        if ignored:
            parser.error(
                f"--init-tree cannot be combined with {', '.join(ignored)} "
                "(use --nni/--spr to refine the supplied tree)."
            )
    if args.fuse_trees is not None:
        ignored = [
            flag
            for flag, active in (
                ("--radius", args.radius is not None),
                ("--starts", args.starts > 0),
                ("--fuse", args.fuse),
                ("--seed", args.seed is not None),
            )
            if active
        ]
        if ignored:
            parser.error(
                f"--fuse-trees cannot be combined with {', '.join(ignored)} "
                "(fusing builds from the supplied trees; use --nni/--spr to refine)."
            )
    if args.divide is not None:
        ignored = [
            flag
            for flag, active in (
                ("--max-rounds", args.max_rounds is not None),
                ("--materialize-dm", args.materialize_dm),
            )
            if active
        ]
        if ignored:
            parser.error(f"--divide does not support {', '.join(ignored)}.")
    if args.dist_only:
        ignored = [
            flag
            for flag, active in (
                ("--nni", args.nni),
                ("--spr", args.spr),
                ("--spr-radius", args.spr_radius is not None),
                ("--starts", args.starts > 0),
                ("--fuse", args.fuse),
                ("--seed", args.seed is not None),
                ("--radius", args.radius is not None),
                ("--max-rounds", args.max_rounds is not None),
                ("--batch", args.batch),
                ("--materialize-dm", args.materialize_dm),
            )
            if active
        ]
        if ignored:
            parser.error(f"--dist-only cannot be combined with {', '.join(ignored)}.")
    if args.spr_radius is not None and not args.spr:
        parser.error("--spr-radius requires --spr.")
    if args.max_rounds is not None and not args.spr:
        parser.error("--max-rounds requires --spr.")
    if (
        args.backbone is not None
        and args.radius is not None
        and args.divide is None
    ):
        parser.error(
            "--backbone cannot be combined with --radius (sequential growth from a "
            "backbone uses exact BME; use --divide to combine a backbone with --radius)."
        )
    if args.radius is not None and args.radius < 2:
        parser.error("--radius must be >= 2.")
    if args.spr_radius is not None and args.spr_radius < 0:
        parser.error("--spr-radius must be >= 0.")
    if args.max_rounds is not None and args.max_rounds < 0:
        parser.error("--max-rounds must be >= 0.")
    if args.threads is not None and args.threads < 1:
        parser.error("--threads must be >= 1.")
    if not (math.isfinite(args.tol) and args.tol >= 0.0):
        parser.error("--tol must be a non-negative finite number.")
    if args.gamma is not None and not (math.isfinite(args.gamma) and args.gamma > 0.0):
        parser.error("--gamma must be a positive finite number.")
    if args.max_dist is not None and not (
        math.isfinite(args.max_dist) and args.max_dist > 0.0
    ):
        parser.error("--max-dist must be a positive finite number.")

    dtype = np.float32 if args.dtype == "float32" else np.float64
    neg_as_zero = not args.keep_neg
    t_start = time.perf_counter()

    fmt = args.input_format
    if fmt == "auto":
        fmt = detect_input_format(args.input)
    _log(args.verbose, f"Input: {args.input} (format={fmt}, dtype={args.dtype})")

    dedup_orig_ids: tuple[str, ...] | None = None
    dedup_groups: list[list[int]] | None = None

    if fmt == "phylip-dm":
        if args.dist_only:
            parser.error("--dist-only expects a sequence alignment, not a PHYLIP distance matrix.")
        if args.dedup:
            parser.error(
                "--dedup is supported for raw sequence alignments only, "
                "not PHYLIP distance matrices."
            )
        # Single-pass streaming PHYLIP when --radius is set without random-access workflows
        if (
            args.radius is not None
            and args.init_tree is None
            and args.backbone is None
            and args.divide is None
            and args.fuse_trees is None
            and not args.place
            and args.starts == 0
            and not (args.nni or args.spr)
        ):
            t0 = time.perf_counter()
            tree, st = bme(
                args.input,
                radius=args.radius,
                neg_as_zero=neg_as_zero,
                dtype=dtype,
                threads=args.threads,
                return_stats=True,
            )
            _log(
                args.verbose,
                f"Streaming Radius-{args.radius} BME: n={tree.n_taxa}, "
                f"L={tree.total_length:.6f}, time={time.perf_counter() - t0:.3f}s, "
                f"ht={st['ht_mb']:.1f}MB",
            )
            tree.write(args.output, neg_as_zero=neg_as_zero)
            _log(args.verbose, f"Wrote Newick to {args.output} (total {time.perf_counter() - t_start:.3f}s)")
            return 0

        t0 = time.perf_counter()
        dm_arr, ids = read_phylip_dm(args.input, dtype=dtype)
        dm_in = (dm_arr, ids)
        _log(
            args.verbose,
            f"Loaded PHYLIP distance matrix: n={len(ids)}, time={time.perf_counter() - t0:.3f}s",
        )
    else:
        # Sequence alignment (FASTA or PHYLIP alignment)
        t0 = time.perf_counter()
        seqtype = None if args.seqtype == "auto" else args.seqtype
        aln_fmt = "phylip" if fmt == "phylip-aln" else "fasta"
        lazy = LazyDistanceMatrix.from_msa(
            args.input,
            metric=args.metric,
            seqtype=seqtype,
            shared_by_all=args.shared_by_all,
            gamma=args.gamma,
            max_dist=args.max_dist,
            format=aln_fmt,
            dtype=dtype,
            threads=args.threads,
        )
        _log(
            args.verbose,
            f"Packed {aln_fmt.upper()} alignment: n={len(lazy)}, backend={lazy.backend}, "
            f"metric={args.metric}, time={time.perf_counter() - t0:.3f}s",
        )
        if args.dist_only:
            t0 = time.perf_counter()
            dm_arr = lazy.to_dense(threads=args.threads)
            write_phylip_dm(dm_arr, lazy.ids, path=args.output, layout="lower")
            _log(
                args.verbose,
                f"Wrote lower-triangular PHYLIP distance matrix to {args.output} "
                f"({time.perf_counter() - t0:.3f}s)",
            )
            return 0
        dm_in = lazy
        if args.dedup:
            t0 = time.perf_counter()
            dedup_orig_ids = lazy.ids
            unique_dm, dedup_groups = lazy.deduplicate(threads=args.threads)
            n_uniq = len(dedup_groups)
            n_dups = len(dedup_orig_ids) - n_uniq
            _log(
                args.verbose,
                f"Deduplicated alignment: {len(dedup_orig_ids)} -> {n_uniq} unique "
                f"({n_dups} duplicates, time={time.perf_counter() - t0:.3f}s)",
            )
            if n_uniq < 3:
                tree = _expand_dedup_tree(
                    None,
                    dedup_orig_ids,
                    dedup_groups,
                    unique_dm=unique_dm,
                    neg_as_zero=neg_as_zero,
                )
                tree.write(args.output, neg_as_zero=neg_as_zero)
                _log(
                    args.verbose,
                    f"Wrote Newick to {args.output} (total {time.perf_counter() - t_start:.3f}s)",
                )
                return 0
            dm_in = unique_dm

    # Workflow A: Exact fixed-backbone placement
    if args.place:
        t0 = time.perf_counter()
        pl = place(
            args.backbone,
            dm_in,
            neg_as_zero=neg_as_zero,
            dtype=dtype,
            threads=args.threads,
        )
        _log(
            args.verbose,
            f"Exact BME placement: backbone={pl.backbone.n_taxa}, "
            f"queries={len(pl)}, time={time.perf_counter() - t0:.3f}s",
        )
        if args.graft:
            tree = pl.graft(neg_as_zero=neg_as_zero)
            tree.write(args.output, neg_as_zero=neg_as_zero)
            _log(args.verbose, f"Wrote grafted Newick to {args.output} (total {time.perf_counter() - t_start:.3f}s)")
        else:
            pl.write_jplace(args.output, neg_as_zero=neg_as_zero)
            _log(args.verbose, f"Wrote .jplace to {args.output} (total {time.perf_counter() - t_start:.3f}s)")
        return 0

    # Workflow B: Standalone tree fusing across user-supplied Newick trees
    if args.fuse_trees is not None:
        t0 = time.perf_counter()
        tree, st_f = fuse(
            args.fuse_trees,
            dm_in,
            tol=args.tol,
            neg_as_zero=neg_as_zero if not (args.nni or args.spr) else False,
            dtype=dtype,
            threads=args.threads,
            return_stats=True,
        )
        _log(
            args.verbose,
            f"BME Tree-Fusing ({st_f['n_trees']} trees): swaps={st_f['n_swaps']}, "
            f"L={st_f['init_best_L']:.6f} -> {st_f['final_L']:.6f}, "
            f"time={time.perf_counter() - t0:.3f}s",
        )
    elif args.init_tree is not None:
        tree = args.init_tree
        _log(args.verbose, f"Loaded initial tree: {args.init_tree}")
    elif args.divide is not None:
        t0 = time.perf_counter()
        tree, st_d = dnc(
            dm_in,
            max_size=args.divide,
            backbone=args.backbone,
            nni=args.nni,
            spr=args.spr,
            radius=args.radius,
            batch=args.batch,
            spr_radius=args.spr_radius,
            starts=args.starts,
            fuse=args.fuse,
            seed=args.seed,
            tol=args.tol,
            neg_as_zero=neg_as_zero,
            dtype=dtype,
            threads=args.threads,
            return_stats=True,
        )
        _log(
            args.verbose,
            f"Divide-and-Conquer BME (max_size={args.divide}, nni={args.nni}, spr={args.spr}): "
            f"n={tree.n_taxa}, depth={st_d['max_depth']}, subproblems={st_d['n_subproblems']}, "
            f"L={tree.total_length:.6f}, time={time.perf_counter() - t0:.3f}s",
        )
        if dedup_groups is not None and dedup_orig_ids is not None:
            tree = _expand_dedup_tree(
                tree, dedup_orig_ids, dedup_groups, neg_as_zero=neg_as_zero
            )
        tree.write(args.output, neg_as_zero=neg_as_zero)
        _log(
            args.verbose,
            f"Wrote Newick to {args.output} (total {time.perf_counter() - t_start:.3f}s)",
        )
        return 0
    else:
        t0 = time.perf_counter()
        mode_lbl = f"Radius-{args.radius} BME" if args.radius is not None else "Exact Delta-Free BME"
        tree = bme(
            dm_in,
            radius=args.radius,
            backbone=args.backbone,
            starts=args.starts,
            fuse=args.fuse,
            seed=args.seed,
            tol=args.tol,
            neg_as_zero=neg_as_zero if not (args.nni or args.spr) else False,
            dtype=dtype,
            threads=args.threads,
        )
        _log(
            args.verbose,
            f"{mode_lbl}: n={tree.n_taxa}, L={tree.total_length:.6f}, "
            f"time={time.perf_counter() - t0:.3f}s",
        )

    # Optionally materialize dense matrix before refinement for speed when requested
    dm_ref = dm_in
    if args.materialize_dm and isinstance(dm_in, LazyDistanceMatrix) and (args.nni or args.spr):
        t0 = time.perf_counter()
        dm_ref = (dm_in.to_dense(threads=args.threads), dm_in.ids)
        _log(args.verbose, f"Materialized dense dm for refinement ({time.perf_counter() - t0:.3f}s)")

    # Optional NNI refinement
    if args.nni:
        t0 = time.perf_counter()
        tree, st_n = nni(
            tree,
            dm_ref,
            batch=args.batch,
            tol=args.tol,
            neg_as_zero=neg_as_zero if not args.spr else False,
            dtype=dtype,
            threads=args.threads,
            return_stats=True,
        )
        _log(
            args.verbose,
            f"NNI ({'batch' if args.batch else 'exact'}): swaps={st_n['n_swaps']}, "
            f"rounds={st_n['n_rounds']}, L={st_n['final_L']:.6f}, "
            f"time={time.perf_counter() - t0:.3f}s",
        )

    # Optional SPR refinement
    if args.spr:
        t0 = time.perf_counter()
        r_lbl = f"r={args.spr_radius}" if args.spr_radius is not None else "unbounded"
        tree, st_s = spr(
            tree,
            dm_ref,
            max_dist=args.spr_radius,
            batch=args.batch,
            tol=args.tol,
            neg_as_zero=neg_as_zero,
            dtype=dtype,
            threads=args.threads,
            max_rounds=args.max_rounds,
            return_stats=True,
        )
        _log(
            args.verbose,
            f"SPR ({r_lbl}, {'batch' if args.batch else 'exact'}): moves={st_s['n_moves']}, "
            f"rounds={st_s['n_rounds']}, L={st_s['final_L']:.6f}, "
            f"time={time.perf_counter() - t0:.3f}s",
        )

    if dedup_groups is not None and dedup_orig_ids is not None:
        tree = _expand_dedup_tree(
            tree, dedup_orig_ids, dedup_groups, neg_as_zero=neg_as_zero
        )
    tree.write(args.output, neg_as_zero=neg_as_zero)
    _log(
        args.verbose,
        f"Wrote Newick to {args.output} (total {time.perf_counter() - t_start:.3f}s)",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
