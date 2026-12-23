"""Zero-dependency native I/O for Newick trees, PHYLIP matrices, and PHYLIP alignments.

Supports plain text as well as `.gz`, `.xz`, and `.bz2` compressed files,
enabling `bmel` to operate as a fully standalone package and CLI without
requiring `scikit-bio`.
"""

from __future__ import annotations

import bz2
import gzip
import lzma
from pathlib import Path

import numpy as np

from ._bme_radius_r import iter_phylip_lower_rows

_NEWICK_SPECIAL = frozenset(" \t\r\n(),:;[]'")


def _open_text(path: str | Path):
    p = str(path)
    # utf-8-sig transparently strips a leading UTF-8 BOM (common on Windows exports)
    if p.endswith(".gz"):
        return gzip.open(p, "rt", encoding="utf-8-sig", errors="replace")
    if p.endswith(".xz"):
        return lzma.open(p, "rt", encoding="utf-8-sig", errors="replace")
    if p.endswith(".bz2"):
        return bz2.open(p, "rt", encoding="utf-8-sig", errors="replace")
    return open(p, "rt", encoding="utf-8-sig", errors="replace")


def detect_input_format(path: str | Path) -> str:
    """Auto-detect input file format from content header.

    Returns one of ``"fasta"``, ``"phylip-aln"``, or ``"phylip-dm"``.
    """
    with _open_text(path) as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            if s.startswith(">"):
                return "fasta"
            parts = s.split()
            if len(parts) == 1:
                try:
                    n = int(parts[0])
                    if n >= 2:
                        return "phylip-dm"
                except ValueError:
                    pass
            elif len(parts) >= 2:
                try:
                    n = int(parts[0])
                    L = int(parts[1])
                    if n >= 2 and L >= 1:
                        return "phylip-aln"
                except ValueError:
                    pass
            break
    raise ValueError(
        f"Could not auto-detect input format of {path!r}. "
        "Specify `--input-format` explicitly (`fasta`, `phylip-aln`, or `phylip-dm`)."
    )


# =============================================================================
# PHYLIP distance matrix reader (dense)
# =============================================================================


def read_phylip_dm(
    path: str | Path,
    dtype=np.float64,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Read a PHYLIP distance matrix (lower, lower+diag, or square) into a dense array.

    Parameters
    ----------
    path : str or Path
        Path to PHYLIP distance matrix (plain, ``.gz``, ``.xz``, or ``.bz2``).
    dtype : numpy dtype, default=np.float64
        Floating-point dtype for the returned symmetric matrix.

    Returns
    -------
    dm : ndarray of shape (m, m), dtype
        Symmetric C-contiguous pairwise distance matrix with zero diagonal.
    ids : tuple of str
        Taxon identifiers in matrix row order.
    """
    dtype = np.dtype(dtype)
    m, row_iter = iter_phylip_lower_rows(path, dtype=dtype)
    dm = np.zeros((m, m), dtype=dtype)
    ids: list[str] = []
    for k, tid, row in row_iter:
        ids.append(tid)
        if k > 0:
            dm[k, :k] = row
            dm[:k, k] = row
    return dm, tuple(ids)


def write_phylip_dm(
    dm: np.ndarray,
    ids: list[str] | tuple[str, ...],
    path: str | Path | None = None,
    layout: str = "lower",
    precision: int = 8,
) -> str | None:
    """Write a distance matrix in PHYLIP format (lower-triangular or square)."""
    if layout not in ("lower", "square"):
        raise ValueError(
            f"Unsupported PHYLIP layout {layout!r}; use 'lower' or 'square'."
        )
    m = dm.shape[0]
    fmt = f"{{:.{precision}g}}"

    def _iter_lines():
        yield f"{m}\n"
        for k in range(m):
            vals = dm[k, :k] if layout == "lower" else dm[k, :]
            if vals.size > 0:
                row_str = "\t".join(fmt.format(float(v)) for v in vals)
                yield f"{ids[k]}\t{row_str}\n"
            else:
                yield f"{ids[k]}\n"

    if path is None:
        return "".join(_iter_lines())
    if str(path) == "-":
        import sys

        for line in _iter_lines():
            sys.stdout.write(line)
        return None
    with open(path, "w", encoding="utf-8") as fh:
        for line in _iter_lines():
            fh.write(line)
    return None


# =============================================================================
# PHYLIP multiple sequence alignment reader (sequential & interleaved)
# =============================================================================


def _strip_seq_spaces(s: str) -> bytes:
    """Remove ASCII whitespace from sequence text and encode as ASCII bytes."""
    return "".join(s.split()).encode("ascii", errors="replace")


def read_phylip_msa(path: str | Path) -> tuple[tuple[str, ...], np.ndarray]:
    """Read a PHYLIP multiple sequence alignment (sequential or interleaved).

    Because the PHYLIP header declares ``(n_seqs, n_sites)`` upfront, the
    output ``uint8`` ASCII matrix is allocated in a single upfront allocation.
    Supports relaxed (whitespace-delimited IDs) and strict 10-character PHYLIP
    headers, blank lines between interleaved blocks, spaces inside sequence
    chunks, and plain / ``.gz`` / ``.xz`` / ``.bz2`` files.

    Parameters
    ----------
    path : str or Path
        Path to PHYLIP alignment file.

    Returns
    -------
    ids : tuple of str
        Sequence identifiers in file order.
    seqs : ndarray of shape (n_seqs, n_sites), uint8
        Contiguous 2D ASCII byte matrix of aligned sequences.
    """
    with _open_text(path) as fh:
        # Read header: `<n_seqs> <n_sites>`
        n_seqs = n_sites = None
        for line in fh:
            s = line.strip()
            if s:
                parts = s.split()
                if len(parts) < 2:
                    raise ValueError(f"Invalid PHYLIP alignment header: {s!r}")
                n_seqs = int(parts[0])
                n_sites = int(parts[1])
                break
        if n_seqs is None or n_seqs < 1 or n_sites is None or n_sites < 1:
            raise ValueError(f"Invalid PHYLIP alignment dimensions in {path!r}.")

        # Read remaining non-empty lines grouped by blank-line blocks
        nonempty: list[str] = []
        for raw in fh:
            stripped = raw.rstrip("\r\n")
            if stripped.strip():
                nonempty.append(stripped)

    if len(nonempty) < n_seqs:
        raise ValueError(
            f"PHYLIP alignment {path!r} declares {n_seqs} sequences, "
            f"but only {len(nonempty)} non-empty data lines were found."
        )

    seqs = np.empty((n_seqs, n_sites), dtype=np.uint8)
    ids: list[str] = []

    def _split_id_and_seq(line: str, max_len: int) -> tuple[str, bytes]:
        s = line.lstrip()
        parts = s.split(None, 1)
        if len(parts) == 2:
            tid, rest = parts[0], parts[1]
            chunk = _strip_seq_spaces(rest)
            if len(chunk) <= max_len:
                return tid, chunk
        # Fallback to strict 10-character PHYLIP name field
        if len(line) > 10:
            tid = line[:10].strip()
            chunk = _strip_seq_spaces(line[10:])
            if tid and len(chunk) <= max_len:
                return tid, chunk
        raise ValueError(f"Could not parse PHYLIP sequence line: {line[:60]!r}")

    # Determine sequential vs. interleaved by inspecting the first sequence line:
    # - If line 0 already contains all `n_sites` characters -> single-line (works for both)
    # - Else peek at line 1: if line 1 is a continuation of seq 0 (no ID, or total lines
    #   follow sequential wrapping), detect cleanly by testing whether the first `n_seqs`
    #   lines all carry IDs and equal chunk lengths (interleaved).
    tid0, chunk0 = _split_id_and_seq(nonempty[0], n_sites)

    if len(chunk0) == n_sites:
        # One line per sequence (relaxed single-line PHYLIP)
        if len(nonempty) < n_seqs:
            raise ValueError(f"Expected {n_seqs} sequence lines, found {len(nonempty)}.")
        ids.append(tid0)
        seqs[0, :] = np.frombuffer(chunk0, dtype=np.uint8)
        for i in range(1, n_seqs):
            tid, ch = _split_id_and_seq(nonempty[i], n_sites)
            if len(ch) != n_sites:
                raise ValueError(
                    f"Sequence {i} ({tid!r}) has length {len(ch)}, expected {n_sites}."
                )
            ids.append(tid)
            seqs[i, :] = np.frombuffer(ch, dtype=np.uint8)
        return tuple(ids), seqs

    # Multi-line PHYLIP: distinguish interleaved vs. sequential.
    # Interleaved: lines 0..n_seqs-1 each have `<id> <chunk>` with len(chunk) == len(chunk0),
    # followed by blocks of `n_seqs` lines without IDs.
    is_interleaved = False
    if len(nonempty) % n_seqs == 0:
        # Check if first n_seqs lines all parse cleanly as `<id> <chunk>` with matching chunk length
        try:
            cand_ids = [tid0]
            cand_chunks = [chunk0]
            all_match = True
            for i in range(1, n_seqs):
                ti, ci = _split_id_and_seq(nonempty[i], n_sites)
                if len(ci) != len(chunk0):
                    all_match = False
                    break
                cand_ids.append(ti)
                cand_chunks.append(ci)
            if all_match:
                # Verify remaining lines in blocks of n_seqs sum exactly to n_sites
                total_len = len(chunk0)
                n_blocks = len(nonempty) // n_seqs
                for b in range(1, n_blocks):
                    total_len += len(_strip_seq_spaces(nonempty[b * n_seqs]))
                if total_len == n_sites:
                    is_interleaved = True
        except ValueError:
            is_interleaved = False

    if is_interleaved:
        n_blocks = len(nonempty) // n_seqs
        offsets = [0] * n_seqs
        for i in range(n_seqs):
            tid, ch = _split_id_and_seq(nonempty[i], n_sites)
            ids.append(tid)
            ln = len(ch)
            seqs[i, :ln] = np.frombuffer(ch, dtype=np.uint8)
            offsets[i] = ln
        for b in range(1, n_blocks):
            base = b * n_seqs
            for i in range(n_seqs):
                ch = _strip_seq_spaces(nonempty[base + i])
                off = offsets[i]
                ln = len(ch)
                if off + ln > n_sites:
                    raise ValueError(
                        f"Interleaved PHYLIP sequence {ids[i]!r} exceeds {n_sites} sites."
                    )
                seqs[i, off : off + ln] = np.frombuffer(ch, dtype=np.uint8)
                offsets[i] = off + ln
        for i in range(n_seqs):
            if offsets[i] != n_sites:
                raise ValueError(
                    f"Interleaved PHYLIP sequence {ids[i]!r} has {offsets[i]} sites, expected {n_sites}."
                )
        return tuple(ids), seqs

    # Sequential multi-line PHYLIP
    line_idx = 0
    n_lines = len(nonempty)
    for i in range(n_seqs):
        if line_idx >= n_lines:
            raise ValueError(f"Unexpected EOF reading sequential PHYLIP sequence {i}.")
        tid, ch = _split_id_and_seq(nonempty[line_idx], n_sites)
        line_idx += 1
        ids.append(tid)
        off = len(ch)
        seqs[i, :off] = np.frombuffer(ch, dtype=np.uint8)
        while off < n_sites:
            if line_idx >= n_lines:
                raise ValueError(
                    f"Unexpected EOF completing sequence {tid!r} ({off}/{n_sites})."
                )
            more = _strip_seq_spaces(nonempty[line_idx])
            line_idx += 1
            if off + len(more) > n_sites:
                raise ValueError(
                    f"Sequential PHYLIP sequence {tid!r} exceeds {n_sites} sites."
                )
            seqs[i, off : off + len(more)] = np.frombuffer(more, dtype=np.uint8)
            off += len(more)
    return tuple(ids), seqs


# =============================================================================
# Newick writer & reader (iterative, O(n), zero recursion depth limit!)
# =============================================================================


def _format_newick_label(label: str) -> str:
    if not label:
        return ""
    if any(ch in _NEWICK_SPECIAL for ch in label):
        return "'" + label.replace("'", "''") + "'"
    return label


def write_newick(
    tree: np.ndarray,
    ids: list[str] | tuple[str, ...],
    lens: np.ndarray | None = None,
    path: str | Path | None = None,
    neg_as_zero: bool = True,
    precision: int = 10,
) -> str:
    """Serialize a flattened ``(2m - 3, 4)`` tree array into an unrooted Newick string.

    Uses an iterative stack traversal (no Python recursion limit) and places
    ``ids[0]`` as the third child of the unrooted trifurcating root, matching
    ``skbio.tree._me._to_treenode(..., unroot=True)``.

    Parameters
    ----------
    tree : ndarray of shape (2m - 3, 4), int
        Flattened tree topology array rooted at ``ids[0]``.
    ids : sequence of str
        Taxon identifiers of length ``m``.
    lens : ndarray of shape (2m - 3,), float, optional
        Branch lengths (negative values clamped to ``0.0`` when ``neg_as_zero=True``).
    path : str or Path, optional
        If provided, write the Newick string to this file path (``"-"`` writes to
        ``stdout``).
    neg_as_zero : bool, default=True
        Clamp negative branch lengths to ``0.0`` in the output.
    precision : int, default=10
        Significant digits for branch length formatting.

    Returns
    -------
    newick : str
        Unrooted Newick string ending with ``";"``.
    """
    fmt_len = f":{{:.{precision}g}}"

    def _len_str(node: int) -> str:
        if lens is None:
            return ""
        val = float(lens[node])
        if neg_as_zero and val < 0.0:
            val = 0.0
        return fmt_len.format(val)

    # Iterative serialization of a binary subtree rooted at `start`
    out: list[str] = ["("]

    def _emit_subtree(start: int):
        # Stack items: (node, state) where state=0 enter, 1 mid-comma, 2 exit
        stk: list[tuple[int, int]] = [(start, 0)]
        while stk:
            u, st = stk.pop()
            lft = int(tree[u, 0])
            if lft == 0:
                tax = int(tree[u, 1])
                out.append(_format_newick_label(ids[tax]) + _len_str(u))
            elif st == 0:
                out.append("(")
                stk.append((u, 2))
                stk.append((int(tree[u, 1]), 0))
                stk.append((u, 1))
                stk.append((lft, 0))
            elif st == 1:
                out.append(",")
            else:
                out.append(")" + _len_str(u))

    _emit_subtree(int(tree[0, 0]))
    out.append(",")
    _emit_subtree(int(tree[0, 1]))
    out.append(",")
    out.append(_format_newick_label(ids[0]) + _len_str(0))
    out.append(");")
    nwk = "".join(out)

    if path is not None:
        if str(path) == "-":
            import sys

            sys.stdout.write(nwk + "\n")
        else:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(nwk + "\n")
    return nwk


class _NwkNode:
    __slots__ = ("children", "idx", "length", "name", "parent")

    def __init__(self, name: str | None = None, length: float | None = None):
        self.name = name
        self.length = length
        self.parent: _NwkNode | None = None
        self.children: list[_NwkNode] = []
        self.idx: int = -1


def _parse_newick_nodes(text: str) -> _NwkNode:
    """Iterative Newick parser supporting quoted labels, lengths, and [...] comments."""
    n = len(text)
    i = 0

    def _skip_ws_and_comments(pos: int) -> int:
        while pos < n:
            ch = text[pos]
            if ch in " \t\r\n":
                pos += 1
            elif ch == "[":
                depth = 1
                pos += 1
                while pos < n and depth > 0:
                    if text[pos] == "[":
                        depth += 1
                    elif text[pos] == "]":
                        depth -= 1
                    pos += 1
            else:
                break
        return pos

    def _read_label(pos: int) -> tuple[str | None, int]:
        pos = _skip_ws_and_comments(pos)
        if pos >= n or text[pos] in "(),:;":
            return None, pos
        if text[pos] == "'":
            pos += 1
            buf = []
            closed = False
            while pos < n:
                if text[pos] == "'":
                    if pos + 1 < n and text[pos + 1] == "'":
                        buf.append("'")
                        pos += 2
                    else:
                        pos += 1
                        closed = True
                        break
                else:
                    buf.append(text[pos])
                    pos += 1
            if not closed:
                raise ValueError("Unterminated quoted label in Newick string.")
            return "".join(buf), pos
        start = pos
        while pos < n and text[pos] not in "(),:;[] \t\r\n":
            pos += 1
        raw = text[start:pos]
        # Newick convention: unquoted underscores map to spaces? No — preserve exact
        # literal taxon IDs (matching scikit-bio's default `unescape_name` / PHYLIP IDs).
        return raw, pos

    def _read_length(pos: int) -> tuple[float | None, int]:
        pos = _skip_ws_and_comments(pos)
        if pos >= n or text[pos] != ":":
            return None, pos
        pos = _skip_ws_and_comments(pos + 1)
        start = pos
        while pos < n and text[pos] not in "(),;[] \t\r\n":
            pos += 1
        tok = text[start:pos]
        if not tok:
            return None, pos
        return float(tok), pos

    root = _NwkNode()
    curr = root
    i = _skip_ws_and_comments(i)
    if i >= n:
        raise ValueError("Empty Newick string.")

    while i < n:
        i = _skip_ws_and_comments(i)
        if i >= n:
            break
        ch = text[i]
        if ch == "(":
            child = _NwkNode()
            child.parent = curr
            curr.children.append(child)
            curr = child
            i += 1
        elif ch == ",":
            if curr.parent is None:
                raise ValueError("Unexpected ',' at root level in Newick string.")
            sib = _NwkNode()
            sib.parent = curr.parent
            curr.parent.children.append(sib)
            curr = sib
            i += 1
        elif ch == ")":
            if curr.parent is None:
                raise ValueError("Unmatched ')' in Newick string.")
            curr = curr.parent
            i += 1
            lbl, i = _read_label(i)
            if lbl is not None:
                curr.name = lbl
            ln, i = _read_length(i)
            if ln is not None:
                curr.length = ln
        elif ch == ";":
            i += 1
            break
        else:
            lbl, i = _read_label(i)
            if lbl is not None:
                curr.name = lbl
            ln, i = _read_length(i)
            if ln is not None:
                curr.length = ln

    if curr is not root:
        raise ValueError("Unclosed '(' in Newick string.")
    i = _skip_ws_and_comments(i)
    if i < n:
        raise ValueError(
            f"Unexpected content after ';' in Newick string: {text[i : i + 30]!r}"
        )

    # Unwrap single-child outer wrapper if present
    while len(root.children) == 1 and root.name is None:
        root = root.children[0]
        root.parent = None
    return root


def _fill_sub_array(
    obj,
    taxmap: dict[str, int],
    tree: np.ndarray,
    lens: np.ndarray,
    pos: int,
    *,
    root_len_override: float | None = None,
) -> int:
    """Iteratively fill flattened `tree` and `lens` for a strictly binary clade.

    Works on any tree node object exposing `.name`, `.length`, `.parent`, and
    `.children` (both `_NwkNode` and `skbio.TreeNode`) without mutating it.
    """
    tree[pos, 2] = 0
    tree[pos, 3] = 0
    top_len = root_len_override if root_len_override is not None else obj.length
    lens[pos] = 0.0 if top_len is None else float(top_len)

    if not obj.children:
        tree[pos, 0] = 0
        if obj.name not in taxmap:
            raise ValueError(f"Taxon {obj.name!r} in tree not found in distance matrix IDs.")
        tree[pos, 1] = taxmap[obj.name]
        return 1

    # Iterative preorder assignment of indices (stored in local dict, zero node mutation)
    order_nodes: list = []
    node_idx: dict[int, int] = {}
    stk = [obj]
    cur_pos = pos
    while stk:
        nd = stk.pop()
        node_idx[id(nd)] = cur_pos
        order_nodes.append(nd)
        if nd is obj:
            lens[cur_pos] = 0.0 if top_len is None else float(top_len)
        else:
            lens[cur_pos] = 0.0 if nd.length is None else float(nd.length)
            tree[cur_pos, 2] = node_idx[id(nd.parent)]
        if not nd.children:
            tree[cur_pos, 0] = 0
            if nd.name not in taxmap:
                raise ValueError(f"Taxon {nd.name!r} in tree not found in distance matrix IDs.")
            tree[cur_pos, 1] = taxmap[nd.name]
        else:
            if len(nd.children) != 2:
                raise ValueError("Tree is not strictly bifurcating.")
            # Push right first so left is popped first (preorder)
            stk.append(nd.children[1])
            stk.append(nd.children[0])
        cur_pos += 1

    # Fill children and sibling pointers
    for nd in order_nodes:
        if nd.children:
            li = node_idx[id(nd.children[0])]
            ri = node_idx[id(nd.children[1])]
            ni = node_idx[id(nd)]
            tree[ni, 0] = tree[ri, 3] = li
            tree[ni, 1] = tree[li, 3] = ri

    return cur_pos - pos


def _flatten_tree_root(
    root,
    ids: list[str] | tuple[str, ...] | None = None,
) -> tuple[np.ndarray, tuple[str, ...], np.ndarray]:
    """Flatten any strictly bifurcating rooted/unrooted tree node hierarchy.

    Accepts any node object exposing `.name`, `.length`, `.parent`, and `.children`
    (such as `_NwkNode` or `skbio.TreeNode`) without mutating it, returning
    `(tree, out_ids, lens)` rooted at `out_ids[0]`.
    """
    # Collect all tips iteratively
    tips: list = []
    stk = [root]
    while stk:
        nd = stk.pop()
        if not nd.children:
            tips.append(nd)
        else:
            stk.extend(reversed(nd.children))

    if len(tips) < 3:
        raise ValueError(f"Tree must contain at least 3 taxa, found {len(tips)}.")

    tip_map = {}
    for t in tips:
        if t.name is None:
            raise ValueError("Tree contains an unnamed tip.")
        if t.name in tip_map:
            raise ValueError(f"Duplicate tip name {t.name!r} in tree.")
        tip_map[t.name] = t

    if ids is None:
        out_ids = tuple(t.name for t in tips)
    else:
        out_ids = tuple(ids)
        if len(out_ids) != len(tip_map) or set(out_ids) != set(tip_map):
            raise ValueError(
                "Taxon IDs in tree do not match the provided distance matrix IDs."
            )

    taxmap = {tid: i for i, tid in enumerate(out_ids)}
    m = len(out_ids)
    n = 2 * m - 3
    if len(root.children) == 1:
        raise ValueError("Tree is not strictly bifurcating.")

    tree = np.empty((n, 4), dtype=np.intp)
    lens = np.zeros(n, dtype=np.float64)

    # Walk upward from tip `out_ids[0]` to `root`, rotating onto row 0
    pos = 0
    prev_pos = 0
    sib_pos = 0

    def _add_current():
        tree[pos, 2] = prev_pos
        tree[prev_pos, 1] = pos
        tree[sib_pos, 3] = pos
        tree[pos, 3] = sib_pos

    curr = tip_map[out_ids[0]]
    root_len = 0.0 if curr.length is None else float(curr.length)
    while True:
        prev = curr
        curr = curr.parent
        if curr is None:
            raise ValueError("Tree is not strictly bifurcating.")
        at_root = curr is root
        siblings = [x for x in curr.children if x is not prev]
        if not siblings:
            raise ValueError("Tree is not strictly bifurcating.")
        n_sibs = len(siblings)
        if n_sibs == 1:
            other = siblings[0]
            if not at_root:
                _add_current()
                prev_pos = pos
                lens[pos] = 0.0 if prev.length is None else float(prev.length)
                pos += 1

                sz = _fill_sub_array(other, taxmap, tree, lens, pos)
                tree[pos - 1, 0] = pos
                tree[pos, 2] = pos - 1
                sib_pos = pos
                pos += sz
            else:
                # Root of a rooted binary tree: merge its two incident branch lengths
                other_len = (0.0 if other.length is None else float(other.length)) + (
                    0.0 if prev.length is None else float(prev.length)
                )
                _fill_sub_array(
                    other, taxmap, tree, lens, pos, root_len_override=other_len
                )
                if pos:
                    tree[pos, 2] = prev_pos
                    tree[prev_pos, 1] = pos
                    tree[sib_pos, 3] = pos
                    tree[pos, 3] = sib_pos
                break
        elif n_sibs == 2:
            if at_root:
                _add_current()
                curr_pos = pos
                lens[curr_pos] = root_len if curr_pos == 0 else (
                    0.0 if prev.length is None else float(prev.length)
                )
                pos += 1

                left, right = siblings
                sz = _fill_sub_array(left, taxmap, tree, lens, pos)
                tree[pos, 2] = curr_pos
                left_pos = pos
                tree[curr_pos, 0] = pos
                pos += sz

                _fill_sub_array(right, taxmap, tree, lens, pos)
                tree[pos, 2] = curr_pos
                tree[curr_pos, 1] = pos
                tree[left_pos, 3] = pos
                tree[pos, 3] = left_pos
                break
            else:
                raise ValueError("Tree is not strictly bifurcating.")
        else:
            raise ValueError("Tree is not strictly bifurcating.")

    tree[0, 2] = 0
    tree[0, 3] = 0
    return tree, out_ids, lens


def read_newick(
    source: str | Path,
    ids: list[str] | tuple[str, ...] | None = None,
) -> tuple[np.ndarray, tuple[str, ...], np.ndarray]:
    """Read a strictly bifurcating rooted or unrooted Newick tree into a flattened array.

    The tree is rooted at ``ids[0]`` (matching ``bmel`` and ``skbio.tree._me``
    conventions).

    Parameters
    ----------
    source : str or Path
        Newick string (containing ``";"`` or ``"("``) or path to a Newick file
        (plain, ``.gz``, ``.xz``, or ``.bz2``).
    ids : sequence of str, optional
        Target taxon ordering (e.g., from a distance matrix). If omitted, uses
        the tip order from the Newick string.

    Returns
    -------
    tree : ndarray of shape (2m - 3, 4), int
        Flattened preorder tree topology rooted at ``ids[0]``.
    ids : tuple of str
        Taxon identifiers of length ``m``.
    lens : ndarray of shape (2m - 3,), float64
        Branch lengths parsed from the Newick tree (``0.0`` where unspecified).
    """
    if isinstance(source, Path):
        with _open_text(source) as fh:
            text = fh.read()
    elif isinstance(source, str):
        if "(" not in source and ";" not in source:
            with _open_text(source) as fh:
                text = fh.read()
        else:
            # A legitimate file path may contain "(" or ";" (e.g. "tree(1).nwk");
            # prefer an existing file unless the string is multi-line/too long.
            is_path = False
            if "\n" not in source and "\r" not in source and len(source) < 4096:
                try:
                    is_path = Path(source).is_file()
                except OSError:
                    is_path = False
            if is_path:
                with _open_text(source) as fh:
                    text = fh.read()
            else:
                text = source
    else:
        text = str(source)

    root = _parse_newick_nodes(text)
    return _flatten_tree_root(root, ids=ids)
