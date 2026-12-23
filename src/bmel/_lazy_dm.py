"""On-the-fly `LazyDistanceMatrix` and fast portable `align_dists`.

Eliminates the O(n^2) distance matrix memory and I/O bottleneck for Delta-Free Exact
BME and related phylogenetic algorithms. All heavy kernels are plain Cython + OpenMP
functions on NumPy arrays (`_c_lazy_dm.pyx`), matching `skbio.tree._c_me.pyx`.
"""

from __future__ import annotations

import bz2
import gzip
import lzma
import math
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from ._c_lazy_dm import (
    FEAT_COSINE,
    FEAT_EUCLIDEAN,
    FEAT_SQEUCLIDEAN,
    METRIC_F81,
    METRIC_HAMMING,
    METRIC_JC20,
    METRIC_JC69,
    METRIC_K2P,
    METRIC_PDIST,
    compact_dna_bitplanes,
    condensed_row_block,
    condensed_row_prefix,
    condensed_to_dense,
    dna_condensed_dm,
    dna_cross_block,
    dna_pair_dist,
    dna_row_block,
    dna_row_prefix,
    feat_cross_block,
    feat_pair_dist,
    feat_row_block,
    feat_row_prefix,
    get_max_threads,
    hash_rows_bytes,
    pack_dna_2d,
    pack_dna_row,
    pack_prot_2d,
    pack_prot_row,
    prot_condensed_dm,
    prot_cross_block,
    prot_pair_dist,
    prot_row_block,
    prot_row_prefix,
)

_CANONICAL_AA = "ACDEFGHIKLMNPQRSTVWY"


def _make_dna_lut(seqtype: str, case_insensitive: bool = True) -> np.ndarray:
    """Build 256-byte ASCII -> 3-bit code table (0=invalid, 4=A, 5=G, 6=C, 7=T/U)."""
    lut = np.zeros(256, dtype=np.uint8)
    mapping = {"A": 4, "G": 5, "C": 6}
    if seqtype in ("dna", "nucl"):
        mapping["T"] = 7
    if seqtype in ("rna", "nucl"):
        mapping["U"] = 7
    for ch, code in mapping.items():
        lut[ord(ch)] = code
        if case_insensitive:
            lut[ord(ch.lower())] = code
    return lut


def _make_prot_lut(case_insensitive: bool = True) -> np.ndarray:
    """Build 256-byte ASCII -> canonical AA code table (0=invalid, 1..20=AA)."""
    lut = np.zeros(256, dtype=np.uint8)
    for idx, ch in enumerate(_CANONICAL_AA, start=1):
        lut[ord(ch)] = idx
        if case_insensitive:
            lut[ord(ch.lower())] = idx
    return lut


def _ensure_unique_ids(ids, source: str = "alignment") -> None:
    """Raise ``ValueError`` if sequence/taxon IDs are duplicated."""
    ids_t = tuple(str(x) for x in ids)
    seen: set[str] = set()
    for tid in ids_t:
        if tid in seen:
            raise ValueError(
                f"Duplicate sequence/taxon ID {tid!r} in {source}; "
                "sequence and taxon IDs must be unique."
            )
        seen.add(tid)


def _resolve_threads(threads: int | None) -> int:
    max_t = get_max_threads()
    if threads is None:
        return max_t
    t = int(threads)
    if t < 1:
        raise ValueError(f"`threads` must be a positive integer, got {threads!r}.")
    return min(t, max_t)


def _as_c_symmetric(arr: np.ndarray, dtype=None) -> np.ndarray:
    """Return a C-contiguous 2D float32/float64 view of a symmetric matrix without copying F-order."""
    if dtype is not None:
        dt = np.dtype(dtype)
        if arr.dtype == dt:
            if arr.flags["C_CONTIGUOUS"]:
                return arr
            if arr.flags["F_CONTIGUOUS"]:
                return arr.T
        return np.ascontiguousarray(arr, dtype=dt)
    if arr.dtype not in (np.float32, np.float64):
        return np.ascontiguousarray(arr, dtype=np.float64)
    if arr.flags["C_CONTIGUOUS"]:
        return arr
    if arr.flags["F_CONTIGUOUS"]:
        return arr.T
    return np.ascontiguousarray(arr)


def _open_binary(path: Path):
    name = path.name.lower()
    if name.endswith(".gz"):
        return gzip.open(path, "rb")
    if name.endswith(".xz"):
        return lzma.open(path, "rb")
    if name.endswith(".bz2"):
        return bz2.open(path, "rb")
    return open(path, "rb")


def _iter_fasta_bytes(path: Path):
    """Yield `(seq_id, seq_bytes)` pairs from a FASTA file (plain, .gz, or .xz)."""
    with _open_binary(path) as fh:
        seq_id = None
        chunks: list[bytes] = []
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            if line[0] == 62:  # '>'
                if seq_id is not None:
                    yield seq_id, b"".join(chunks)
                parts = line[1:].split(None, 1)
                if not parts:
                    raise ValueError("Empty FASTA header ('>') encountered.")
                seq_id = parts[0].decode("utf-8", errors="replace")
                chunks = []
            else:
                chunks.append(line)
        if seq_id is not None:
            yield seq_id, b"".join(chunks)


def _stream_fasta_to_dna(
    path: Path,
    lut: np.ndarray,
    shared_by_all: bool,
    threads: int,
):
    """Stream FASTA directly into compact bit-planes without materializing uint8 ASCII."""
    ids: list[str] = []
    n = 0
    cap = 1024
    L_raw = -1
    W_raw = 0
    planes = None
    col_valid = None
    base_counts = np.zeros(4, dtype=np.int64)

    for seq_id, seq_bytes in _iter_fasta_bytes(path):
        if L_raw < 0:
            L_raw = len(seq_bytes)
            W_raw = (L_raw + 63) // 64
            planes = np.zeros((cap, 3, max(1, W_raw)), dtype=np.uint64)
            col_valid = np.zeros(L_raw, dtype=np.int32)
        elif len(seq_bytes) != L_raw:
            raise ValueError(
                f"Alignment sequences must have equal length ({len(seq_bytes)} != {L_raw})."
            )
        if n == cap:
            new_cap = max(cap + 1024, cap + (cap >> 2))
            planes.resize((new_cap, 3, max(1, W_raw)))
            planes[cap:new_cap] = 0
            cap = new_cap

        ids.append(seq_id)
        if L_raw > 0:
            arr = np.frombuffer(seq_bytes, dtype=np.uint8)
            pack_dna_row(arr, lut, planes[n], col_valid, base_counts)
        n += 1

    if n == 0:
        raise ValueError(f"FASTA file {path!s} contains no sequences.")

    if L_raw == 0:
        return (
            np.zeros((n, 2 if shared_by_all else 3, 0), dtype=np.uint64),
            0,
            not shared_by_all,
            tuple(ids),
            base_counts,
        )

    planes.resize((n, 3, max(1, W_raw)))

    if shared_by_all:
        kept_cols = np.flatnonzero(col_valid == n).astype(np.intp, copy=False)
        store_valid = False
    else:
        kept_cols = np.flatnonzero(col_valid >= 2).astype(np.intp, copy=False)
        store_valid = True

    L_kept = int(kept_cols.shape[0])
    W_kept = (L_kept + 63) // 64
    n_planes = 3 if store_valid else 2

    if L_kept == 0:
        compact = np.zeros((n, n_planes, 0), dtype=np.uint64)
    elif store_valid and L_kept == L_raw:
        compact = planes
    else:
        compact = np.empty((n, n_planes, W_kept), dtype=np.uint64)
        compact_dna_bitplanes(planes, kept_cols, compact, store_valid, threads)

    return compact, L_kept, store_valid, tuple(ids), base_counts


def _stream_fasta_to_prot(
    path: Path,
    lut: np.ndarray | None,
    shared_by_all: bool,
    is_hamming: bool,
):
    """Stream FASTA directly into 1-byte canonical protein (or raw ASCII) array.

    Uses in-place ``ndarray.resize`` (1.25x growth, exact shrink) and
    bounded-chunk in-place column compaction so peak RAM stays ~1.05x the
    packed alignment size (avoiding 3x geometric/fancy-index spikes on wide
    alignments such as GTDB ``bac120``).
    """
    ids: list[str] = []
    n = 0
    cap = 1024
    L_raw = -1
    seqs = None
    col_valid = None

    for seq_id, seq_bytes in _iter_fasta_bytes(path):
        if L_raw < 0:
            L_raw = len(seq_bytes)
            seqs = np.empty((cap, L_raw), dtype=np.uint8)
            if not is_hamming:
                col_valid = np.zeros(L_raw, dtype=np.int32)
        elif len(seq_bytes) != L_raw:
            raise ValueError(
                f"Alignment sequences must have equal length ({len(seq_bytes)} != {L_raw})."
            )
        if n == cap:
            new_cap = max(cap + 1024, cap + (cap >> 2))
            seqs.resize((new_cap, L_raw))
            cap = new_cap

        ids.append(seq_id)
        if L_raw > 0:
            arr = np.frombuffer(seq_bytes, dtype=np.uint8)
            if is_hamming:
                seqs[n] = arr
            else:
                pack_prot_row(arr, lut, seqs[n], col_valid)
        n += 1

    if n == 0:
        raise ValueError(f"FASTA file {path!s} contains no sequences.")

    if L_raw == 0:
        return np.empty((n, 0), dtype=np.uint8), False, tuple(ids)

    # Trim trailing spare rows in-place before any column compaction
    seqs.resize((n, L_raw))

    if is_hamming:
        return seqs, False, tuple(ids)

    if shared_by_all:
        kept_cols = np.flatnonzero(col_valid == n)
        has_valid = False
    else:
        kept_cols = np.flatnonzero(col_valid >= 2)
        has_valid = True

    L_kept = int(kept_cols.shape[0])
    if L_kept == L_raw:
        return seqs, has_valid, tuple(ids)
    if L_kept == 0:
        return np.empty((n, 0), dtype=np.uint8), has_valid, tuple(ids)

    # In-place chunked column compaction (<= 64 MiB temporary slice):
    # since L_kept < L_raw, compacted offset i1 * L_kept < i1 * L_raw always,
    # so writing compacted rows [i0:i1] never overlaps unread rows >= i1.
    flat = seqs.ravel()
    blk = max(1, min(4096, (64 * 1024 * 1024) // max(1, L_kept)))
    for i0 in range(0, n, blk):
        i1 = min(i0 + blk, n)
        comp = seqs[i0:i1, kept_cols]
        flat[i0 * L_kept : i1 * L_kept] = comp.ravel()
    del flat
    seqs.resize((n, L_kept))
    return seqs, has_valid, tuple(ids)


def _coerce_msa_2d(source, seqtype: str | None, ids):
    """Extract `(seqs_2d_uint8, inferred_seqtype, ids_tuple)` from TabularMSA / array / iterable."""
    # Check for skbio.TabularMSA without requiring skbio at import time
    if hasattr(source, "dtype") and hasattr(source, "index") and hasattr(source, "_seqs"):
        nseq, npos = source.shape
        if nseq == 0:
            raise ValueError("Alignment contains no sequence.")
        if ids is None:
            ids = tuple(str(x) for x in source.index)
        if seqtype is None:
            dt_name = getattr(source.dtype, "__name__", "").lower()
            if "dna" in dt_name:
                seqtype = "dna"
            elif "rna" in dt_name:
                seqtype = "rna"
            elif "protein" in dt_name:
                seqtype = "protein"
            else:
                seqtype = "generic"
        if npos == 0:
            seqs = np.empty((nseq, 0), dtype=np.uint8)
        else:
            seqs = np.ascontiguousarray(np.vstack([seq._bytes for seq in source]), dtype=np.uint8)
        return seqs, seqtype, tuple(ids)

    if isinstance(source, np.ndarray):
        if source.ndim != 2 or source.dtype != np.uint8:
            raise ValueError("2D alignment array must have shape (n, L) and dtype uint8.")
        seqs = np.ascontiguousarray(source)
        if ids is None:
            ids = tuple(str(i) for i in range(seqs.shape[0]))
        return seqs, seqtype or "nucl", tuple(ids)

    # Generic iterable of str / bytes / skbio.Sequence
    raw_list = list(source)
    if not raw_list:
        raise ValueError("Alignment contains no sequence.")
    rows = []
    auto_ids = []
    for idx, item in enumerate(raw_list):
        if hasattr(item, "_bytes"):
            rows.append(item._bytes)
            md = getattr(item, "metadata", None)
            auto_ids.append(str(md["id"]) if isinstance(md, dict) and "id" in md else str(idx))
        elif isinstance(item, bytes):
            rows.append(np.frombuffer(item, dtype=np.uint8))
            auto_ids.append(str(idx))
        elif isinstance(item, str):
            rows.append(np.frombuffer(item.encode("ascii"), dtype=np.uint8))
            auto_ids.append(str(idx))
        else:
            raise TypeError(f"Unsupported sequence object type: {type(item).__name__}")
    L = rows[0].shape[0]
    if any(r.shape[0] != L for r in rows):
        raise ValueError("All aligned sequences must have equal length.")
    seqs = np.ascontiguousarray(np.vstack(rows), dtype=np.uint8) if L > 0 else np.empty((len(rows), 0), dtype=np.uint8)
    if ids is None:
        ids = tuple(auto_ids)
    return seqs, seqtype or "nucl", tuple(ids)


# Canonical amino acids that can never occur as (IUPAC) nucleotide symbols. Gaps,
# ambiguous residues, and nucleotide ambiguity codes (R, Y, S, W, K, M, B, D, H, V, N)
# are deliberately excluded, so nucleotide alignments rich in ambiguity codes are
# never mistaken for protein.
_PROTEIN_ONLY_AA = np.frombuffer(b"EFILPQ", dtype=np.uint8)
_SNIFF_MAX_BYTES = 1 << 20


def _looks_like_protein_bytes(sample) -> bool:
    """Heuristically decide whether ASCII sequence text is protein rather than DNA/RNA.

    Returns True when at least 1% of ASCII letters belong to the canonical amino
    acids ``E, F, I, L, P, Q`` (none of which is a valid nucleotide or IUPAC
    nucleotide ambiguity code). Returns False when the sample has no letters.
    """
    arr = np.frombuffer(sample, dtype=np.uint8)
    if arr.size == 0:
        return False
    lower = (arr >= 97) & (arr <= 122)
    upper = arr - np.where(lower, np.uint8(32), np.uint8(0))
    letters = upper[(upper >= 65) & (upper <= 90)]
    total = int(letters.size)
    if total == 0:
        return False
    protein_only = int(np.isin(letters, _PROTEIN_ONLY_AA).sum())
    return protein_only > 0 and protein_only * 100 >= total


def _sniff_file_seqtype(path: Path, fmt: str) -> str:
    """Infer ``'protein'`` vs ``'nucl'`` from the leading bytes of an alignment file."""
    try:
        with _open_binary(path) as fh:
            sample = fh.read(_SNIFF_MAX_BYTES)
    except OSError:
        return "nucl"
    if fmt in ("phylip", "phylip-aln"):
        lines = sample.splitlines()[1:]  # drop the "<n_seqs> <n_sites>" header
        seq_chunks = []
        for line in lines:
            stripped = line.strip()
            if not stripped:
                continue
            parts = stripped.split()
            if len(parts) >= 2:  # relaxed PHYLIP: "<id> <seq...>"
                seq_chunks.append(b"".join(parts[1:]))
            elif len(stripped) > 10:  # strict 10-character name field glued to sequence
                seq_chunks.append(stripped[10:])
            else:  # interleaved continuation block
                seq_chunks.append(stripped)
        sequence_text = b"".join(seq_chunks)
    else:  # FASTA: ignore ">header" description lines
        sequence_text = b"".join(
            line.strip()
            for line in sample.splitlines()
            if line.strip() and not line.lstrip().startswith(b">")
        )
    return "protein" if _looks_like_protein_bytes(sequence_text) else "nucl"


class LazyDistanceMatrix:
    """Read-only, matrix-free pairwise distance provider.

    Computes distance rows (``row_prefix``) and row blocks (``row_block``) on
    the fly using portable Cython + OpenMP kernels without materializing an
    :math:`O(n^2)` distance matrix.

    Supported backends:

    - ``"dense"``: zero-copy view over a 2D C-contiguous ``ndarray`` or
      ``np.memmap``.
    - ``"condensed"``: zero-densification upper- or lower-triangular 1D array.
    - ``"dna"``: compact 3-bitplane / 2-bitplane ``uint64`` DNA/RNA alignment
      (``pdist``, ``jc69``, ``k2p``, ``f81``, with optional ``gamma`` &
      ``shared_by_all``).
    - ``"protein"``: 1-byte canonical ``uint8`` protein/generic alignment
      (``pdist``, ``jc20``, ``hamming``, with optional ``gamma`` &
      ``shared_by_all``).
    - ``"features"``: feature / embedding matrix (``sqeuclidean``,
      ``euclidean``, ``cosine``, ``aitchison``).
    - ``"callable"``: generic vectorized Python callable
      ``metric(X_rows, X_cols)``.
    """

    def __init__(
        self,
        data,
        metric: str | Callable = "callable",
        *,
        ids: Sequence[str] | None = None,
        dtype=np.float64,
        _backend: str | None = None,
        _state: dict | None = None,
    ):
        self._dtype = np.dtype(dtype)
        if self._dtype not in (np.float32, np.float64):
            raise ValueError("`dtype` must be float32 or float64.")

        if _backend is not None:
            self._backend = _backend
            self._metric = str(metric)
            self._state = _state or {}
            self._n = int(self._state["n"])
        else:
            # Generic Python callable constructor: LazyDistanceMatrix(data, metric=fn)
            if not callable(metric):
                raise TypeError(
                    "For built-in backends use `from_dense`, `from_condensed`, "
                    "`from_msa`, or `from_features`; otherwise pass a callable `metric`."
                )
            self._backend = "callable"
            self._metric = getattr(metric, "__name__", "callable")
            if isinstance(data, np.ndarray):
                items = data
                n = int(data.shape[0])
            else:
                items = list(data)
                n = len(items)
            self._n = n
            self._state = {"n": n, "data": items, "func": metric}

        if ids is None:
            self._ids = tuple(str(i) for i in range(self._n))
        else:
            ids_t = tuple(str(x) for x in ids)
            if len(ids_t) != self._n:
                raise ValueError(f"Expected {self._n} IDs, got {len(ids_t)}.")
            self._ids = ids_t

    # ------------------------------------------------------------------
    # Factory constructors
    # ------------------------------------------------------------------

    @classmethod
    def from_dense(
        cls,
        data: np.ndarray,
        ids: Sequence[str] | None = None,
        dtype=None,
    ) -> LazyDistanceMatrix:
        """Wrap a 2D symmetric dense `ndarray` or `np.memmap` with zero copy."""
        arr = np.asarray(data)
        if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
            raise ValueError("Dense distance matrix must be square 2D.")
        arr = _as_c_symmetric(arr, dtype=dtype)
        dt = arr.dtype
        return cls(
            None,
            "dense",
            ids=ids,
            dtype=dt,
            _backend="dense",
            _state={"n": arr.shape[0], "data": arr},
        )

    @classmethod
    def from_condensed(
        cls,
        data: np.ndarray,
        layout: str = "upper",
        ids: Sequence[str] | None = None,
        dtype=None,
    ) -> LazyDistanceMatrix:
        """Wrap a 1D condensed upper- or lower-triangular distance array without densifying."""
        if layout not in ("upper", "lower"):
            raise ValueError("`layout` must be 'upper' or 'lower'.")
        arr = np.asarray(data)
        if arr.ndim != 1:
            raise ValueError("Condensed distance array must be 1D.")
        if dtype is not None:
            arr = np.ascontiguousarray(arr, dtype=dtype)
        elif arr.dtype not in (np.float32, np.float64):
            arr = np.ascontiguousarray(arr, dtype=np.float64)
        elif not arr.flags["C_CONTIGUOUS"]:
            arr = np.ascontiguousarray(arr)

        k = arr.shape[0]
        # Solve n * (n - 1) / 2 = k
        n = round((1.0 + math.isqrt(1 + 8 * k)) / 2)
        if n * (n - 1) // 2 != k:
            raise ValueError(f"Invalid condensed array length {k}.")
        return cls(
            None,
            f"condensed_{layout}",
            ids=ids,
            dtype=arr.dtype,
            _backend="condensed",
            _state={"n": n, "data": arr, "is_lower": layout == "lower"},
        )

    @classmethod
    def from_msa(
        cls,
        source,
        metric: str = "pdist",
        *,
        seqtype: str | None = None,
        shared_by_all: bool = False,
        gamma: float | None = None,
        freqs: Sequence[float] | None = None,
        proportion: bool = True,
        case_insensitive: bool | None = None,
        max_dist: float | None = None,
        format: str = "auto",
        ids: Sequence[str] | None = None,
        dtype=np.float64,
        threads: int | None = None,
    ) -> LazyDistanceMatrix:
        """Build a matrix-free distance provider directly from an MSA, FASTA, or PHYLIP file.

        Parameters
        ----------
        source : Path, str, skbio.TabularMSA, 2D uint8 ndarray, or sequence iterable
            Input multiple sequence alignment. Accepts FASTA or PHYLIP alignment
            files (plain, ``.gz``, ``.xz``, ``.bz2``), ``skbio.TabularMSA``, a
            2D ``uint8`` ASCII array, or an iterable of sequences.
        metric : {'pdist', 'jc69', 'k2p', 'f81', 'jc20', 'hamming'}, default='pdist'
            Evolutionary distance metric (exact parity with ``skbio.sequence.distance``).
        seqtype : {'nucl', 'dna', 'rna', 'protein', 'generic'}, optional
            Sequence alphabet. Auto-inferred from ``TabularMSA`` or metric (``jc69``/``k2p``/
            ``f81`` -> ``'nucl'``, ``jc20`` -> ``'protein'``, ``hamming`` -> ``'generic'``).
            For the alphabet-agnostic ``pdist`` metric, files use the ``.faa`` suffix or
            content sniffing (canonical amino acids E/F/I/L/P/Q, which cannot be nucleotide
            symbols), and in-memory arrays are sniffed the same way when ``seqtype`` is omitted.
        shared_by_all : bool, default=False
            If True, retain only columns valid across all sequences (complete deletion).
            If False (default), perform pairwise deletion of gaps/N/degenerate codes.
        gamma : float, optional
            Gamma shape parameter (> 0) for rate heterogeneity in ``jc69``/``k2p``/``f81``/``jc20``.
        freqs : array-like of 4 floats, optional
            Base frequencies (A, C, G, T/U) for ``f81``. If None, sampled from all canonical
            sites in the alignment prior to filtering.
        proportion : bool, default=True
            For ``hamming``: normalize by sequence length (True) or return raw counts (False).
        case_insensitive : bool, optional
            Accept lowercase letters as canonical (defaults to True for files,
            False for ``TabularMSA`` / ASCII arrays to match ``skbio`` strictly).
        max_dist : float, optional
            Optional positive upper bound clamping distances exceeding ``max_dist``
            as well as undefined (zero-overlap or over-saturated) pairs. When None
            (default), undefined pairs return NaN. Common literature values: ``1.0``
            for ``pdist``; ``5.0`` (DNA) / ``20.0`` (protein) per FastME 2.0; ``3.0``
            per FastTree 2. Avoid arbitrarily huge caps (Lacey & Chang, 2006).
        format : {'auto', 'fasta', 'phylip'}, default='auto'
            Alignment file format when ``source`` is a file path.
        ids : sequence of str, optional
            Override taxon identifiers.
        dtype : float32 or float64, default=float64
            Output floating-point precision.
        threads : int, optional
            OpenMP threads used during packing.
        """
        metric_l = metric.lower()
        if metric_l not in ("pdist", "jc69", "k2p", "f81", "jc20", "hamming"):
            raise ValueError(
                f"Unsupported MSA metric {metric!r}. Choose from "
                "'pdist', 'jc69', 'k2p', 'f81', 'jc20', 'hamming'."
            )
        if seqtype is not None:
            st_check = str(seqtype).lower()
            if st_check not in ("nucl", "dna", "rna", "protein", "generic"):
                raise ValueError(
                    f"Unsupported seqtype {seqtype!r}. Choose from "
                    "'nucl', 'dna', 'rna', 'protein', 'generic'."
                )
            seqtype = st_check
        if gamma is not None and not (math.isfinite(gamma) and gamma > 0.0):
            raise ValueError("Parameter 'gamma' must be a positive finite number.")
        if max_dist is not None and not (math.isfinite(max_dist) and max_dist > 0.0):
            raise ValueError("Parameter 'max_dist' must be a positive finite number.")
        gamma_val = 0.0 if gamma is None else float(gamma)
        nan_fill_val = float("nan") if max_dist is None else float(max_dist)

        # Infer default seqtype from metric/content when not provided
        is_path = isinstance(source, (str, Path))
        path = Path(source) if is_path else None
        fmt = format.lower() if is_path else None
        if is_path and fmt == "auto":
            from ._io import detect_input_format

            det = detect_input_format(path)
            fmt = "phylip" if det == "phylip-aln" else "fasta"
        if seqtype is None and is_path:
            if metric_l in ("jc69", "k2p", "f81"):
                seqtype = "nucl"
            elif metric_l == "jc20":
                seqtype = "protein"
            elif metric_l == "hamming":
                seqtype = "generic"
            else:
                # For alphabet-agnostic `pdist`, sniff the content instead of
                # silently packing protein alignments as DNA (e.g. `proteins.fasta`).
                suffix = path.name.lower()
                seqtype = (
                    "protein"
                    if ".faa" in suffix
                    else _sniff_file_seqtype(path, fmt or "fasta")
                )

        n_threads = _resolve_threads(threads)

        if is_path:
            ci = True if case_insensitive is None else bool(case_insensitive)
            st = (seqtype or "nucl").lower()
            if metric_l in ("jc69", "k2p", "f81") and st not in ("dna", "rna", "nucl"):
                raise TypeError(f"Metric {metric_l!r} requires nucleotide sequences, not {st!r}.")
            if metric_l == "jc20" and st != "protein":
                raise TypeError(f"Metric 'jc20' requires protein sequences, not {st!r}.")

            if fmt in ("phylip", "phylip-aln"):
                from ._io import read_phylip_msa

                file_ids, seqs_raw = read_phylip_msa(path)
                src_ids = ids if ids is not None else file_ids
                _ensure_unique_ids(src_ids, str(path))
                # Fall through into the in-memory packer below
                nseq, L_raw = seqs_raw.shape
            elif fmt == "fasta":
                if metric_l == "hamming" or st in ("protein", "generic"):
                    is_ham = metric_l == "hamming"
                    lut = None if is_ham else _make_prot_lut(ci)
                    seqs, has_valid, file_ids = _stream_fasta_to_prot(
                        path, lut, shared_by_all, is_ham
                    )
                    sel_ids = ids if ids is not None else file_ids
                    _ensure_unique_ids(sel_ids, str(path))
                    return cls._build_prot_instance(
                        seqs, has_valid, metric_l, gamma_val, proportion, nan_fill_val,
                        sel_ids, dtype,
                    )
                else:
                    lut = _make_dna_lut(st, ci)
                    planes, n_sites, has_valid, file_ids, base_counts = _stream_fasta_to_dna(
                        path, lut, shared_by_all, n_threads
                    )
                    sel_ids = ids if ids is not None else file_ids
                    _ensure_unique_ids(sel_ids, str(path))
                    return cls._build_dna_instance(
                        planes, n_sites, has_valid, metric_l, gamma_val, freqs, base_counts,
                        nan_fill_val, sel_ids, dtype,
                    )
            else:
                raise ValueError(
                    f"Unsupported alignment format {format!r}; choose 'auto', 'fasta', or 'phylip'."
                )
        else:
            # In-memory source (TabularMSA, 2D uint8 array, or sequence iterable)
            seqs_raw, inferred_st, src_ids = _coerce_msa_2d(source, seqtype, ids)
            _ensure_unique_ids(src_ids, "alignment")
            st = inferred_st.lower()
            if seqtype is None and metric_l == "pdist" and st in ("nucl", "dna", "rna"):
                flat = np.ascontiguousarray(seqs_raw).ravel()
                if flat.size and _looks_like_protein_bytes(flat[:65536].tobytes()):
                    st = "protein"
            ci = False if case_insensitive is None else bool(case_insensitive)
            nseq, L_raw = seqs_raw.shape

        if metric_l in ("jc69", "k2p", "f81") and st not in ("dna", "rna", "nucl"):
            raise TypeError(f"Metric {metric_l!r} requires nucleotide sequences, not {st!r}.")
        if metric_l == "jc20" and st != "protein":
            raise TypeError(f"Metric 'jc20' requires protein sequences, not {st!r}.")

        if metric_l == "hamming":
            return cls._build_prot_instance(
                seqs_raw, False, "hamming", 0.0, proportion, nan_fill_val, src_ids, dtype
            )

        if st in ("dna", "rna", "nucl"):
            lut = _make_dna_lut(st, ci)
            if L_raw == 0:
                planes = np.zeros((nseq, 2 if shared_by_all else 3, 0), dtype=np.uint64)
                base_counts = np.zeros(4, dtype=np.int64)
                return cls._build_dna_instance(
                    planes, 0, not shared_by_all, metric_l, gamma_val, freqs, base_counts,
                    nan_fill_val, src_ids, dtype,
                )
            codes = lut[seqs_raw]
            base_counts = np.array(
                [
                    np.count_nonzero(codes == 4),
                    np.count_nonzero(codes == 6),
                    np.count_nonzero(codes == 5),
                    np.count_nonzero(codes == 7),
                ],
                dtype=np.int64,
            )
            valid_counts = np.count_nonzero(codes, axis=0)
            if shared_by_all:
                kept_cols = np.flatnonzero(valid_counts == nseq).astype(np.intp, copy=False)
                store_valid = False
            else:
                kept_cols = np.flatnonzero(valid_counts >= 2).astype(np.intp, copy=False)
                store_valid = True
            L_kept = int(kept_cols.shape[0])
            W_kept = (L_kept + 63) // 64
            planes = np.empty((nseq, 3 if store_valid else 2, W_kept), dtype=np.uint64)
            pack_dna_2d(seqs_raw, lut, kept_cols, planes, store_valid, n_threads)
            return cls._build_dna_instance(
                planes, L_kept, store_valid, metric_l, gamma_val, freqs, base_counts,
                nan_fill_val, src_ids, dtype,
            )

        # Protein (or generic canonical)
        lut = _make_prot_lut(ci)
        if L_raw == 0:
            return cls._build_prot_instance(
                np.empty((nseq, 0), dtype=np.uint8), False, metric_l, gamma_val,
                proportion, nan_fill_val, src_ids, dtype,
            )
        codes = lut[seqs_raw]
        valid_counts = np.count_nonzero(codes, axis=0)
        if shared_by_all:
            kept_cols = np.flatnonzero(valid_counts == nseq).astype(np.intp, copy=False)
            has_valid = False
        else:
            kept_cols = np.flatnonzero(valid_counts >= 2).astype(np.intp, copy=False)
            has_valid = True
        L_kept = int(kept_cols.shape[0])
        packed = np.empty((nseq, L_kept), dtype=np.uint8)
        pack_prot_2d(seqs_raw, lut, kept_cols, packed, n_threads)
        return cls._build_prot_instance(
            packed, has_valid, metric_l, gamma_val, proportion, nan_fill_val, src_ids, dtype
        )

    @classmethod
    def _build_dna_instance(
        cls, planes, n_sites, has_valid, metric_l, gamma_val, freqs, base_counts,
        nan_fill_val, ids, dtype
    ):
        if metric_l == "pdist":
            mcode, coef = METRIC_PDIST, 1.0
        elif metric_l == "jc69":
            mcode, coef = METRIC_JC69, 0.75
        elif metric_l == "k2p":
            mcode, coef = METRIC_K2P, 1.0
        elif metric_l == "f81":
            mcode = METRIC_F81
            if freqs is None:
                total = float(np.sum(base_counts))
                if total > 0.0:
                    f = np.asarray(base_counts, dtype=np.float64) / total
                    coef = float(1.0 - np.sum(f * f))
                else:
                    coef = float("nan")
            else:
                f = np.asarray(freqs, dtype=np.float64)
                if (
                    f.shape != (4,)
                    or not np.all(np.isfinite(f))
                    or np.any(f < 0.0)
                    or not np.isclose(f.sum(), 1.0)
                ):
                    raise ValueError("`freqs` must be 4 non-negative floats summing to 1.0.")
                coef = max(0.0, float(1.0 - np.sum(f * f)))
        else:
            raise ValueError(f"Unsupported DNA/RNA metric {metric_l!r}.")

        return cls(
            None,
            metric_l,
            ids=ids,
            dtype=dtype,
            _backend="dna",
            _state={
                "n": int(planes.shape[0]),
                "planes": planes,
                "n_sites": int(n_sites),
                "has_valid": bool(has_valid),
                "metric_code": mcode,
                "coef": float(coef),
                "gamma": float(gamma_val),
                "nan_fill": float(nan_fill_val),
            },
        )

    @classmethod
    def _build_prot_instance(
        cls, seqs, has_valid, metric_l, gamma_val, proportion, nan_fill_val, ids, dtype
    ):
        if metric_l == "pdist":
            mcode, coef = METRIC_PDIST, 1.0
        elif metric_l == "jc20":
            mcode, coef = METRIC_JC20, 19.0 / 20.0
        elif metric_l == "hamming":
            mcode, coef = METRIC_HAMMING, 1.0 if proportion else 0.0
        else:
            raise ValueError(f"Unsupported protein/generic metric {metric_l!r}.")

        return cls(
            None,
            metric_l,
            ids=ids,
            dtype=dtype,
            _backend="protein",
            _state={
                "n": int(seqs.shape[0]),
                "seqs": seqs,
                "has_valid": bool(has_valid),
                "metric_code": mcode,
                "coef": float(coef),
                "gamma": float(gamma_val),
                "nan_fill": float(nan_fill_val),
            },
        )

    @classmethod
    def from_features(
        cls,
        X: np.ndarray,
        metric: str = "sqeuclidean",
        ids: Sequence[str] | None = None,
        dtype=None,
    ) -> LazyDistanceMatrix:
        """Build a matrix-free distance provider from an `(n, d)` feature/embedding matrix."""
        arr = np.asarray(X)
        if arr.ndim != 2:
            raise ValueError("Feature matrix `X` must be 2D of shape (n, d).")
        dt = np.dtype(dtype) if dtype is not None else (
            arr.dtype if arr.dtype in (np.float32, np.float64) else np.dtype(np.float64)
        )
        m = metric.lower()
        if m == "aitchison":
            if not np.all(np.isfinite(arr)) or np.any(arr <= 0):
                raise ValueError(
                    "Aitchison distance requires strictly positive finite compositions."
                )
            if arr.shape[1] == 0:
                arr_c = np.empty(arr.shape, dtype=dt)
            else:
                log_x = np.log(arr.astype(np.float64, copy=False))
                clr = log_x - log_x.mean(axis=1, keepdims=True)
                arr_c = np.ascontiguousarray(clr, dtype=dt)
            mcode = FEAT_EUCLIDEAN
            norms = np.empty(0, dtype=dt)
        elif m in ("sqeuclidean", "euclidean", "cosine"):
            if m == "sqeuclidean":
                arr_c = np.ascontiguousarray(arr, dtype=dt)
                mcode = FEAT_SQEUCLIDEAN
                norms = np.empty(0, dtype=dt)
            elif m == "euclidean":
                arr_c = np.ascontiguousarray(arr, dtype=dt)
                mcode = FEAT_EUCLIDEAN
                norms = np.empty(0, dtype=dt)
            else:
                mcode = FEAT_COSINE
                # Normalize in float64 before casting to prevent float32 overflow/underflow
                arr64 = np.asarray(arr, dtype=np.float64)
                raw_norms = np.linalg.norm(arr64, axis=1)
                nonzero = np.isfinite(raw_norms) & (raw_norms > 0.0)
                arr_norm64 = np.zeros_like(arr64)
                if np.any(nonzero):
                    arr_norm64[nonzero] = arr64[nonzero] / raw_norms[nonzero, None]
                arr_c = np.ascontiguousarray(arr_norm64, dtype=dt)
                norms = np.ascontiguousarray(nonzero.astype(dt), dtype=dt)
        else:
            raise ValueError(
                f"Unsupported feature metric {metric!r}. Choose from "
                "'sqeuclidean', 'euclidean', 'cosine', 'aitchison'."
            )

        return cls(
            None,
            m,
            ids=ids,
            dtype=dt,
            _backend="features",
            _state={
                "n": int(arr_c.shape[0]),
                "X": arr_c,
                "norms": norms,
                "metric_code": mcode,
            },
        )

    @classmethod
    def from_virtual_anchors(
        cls,
        inner_dm: LazyDistanceMatrix,
        d_uv: float,
        d_v_to_q: np.ndarray,
        d_u_to_q: np.ndarray,
        *,
        anchor_ids: tuple[str, str] = ("__virtual_V__", "__virtual_U__"),
    ) -> LazyDistanceMatrix:
        """Prepend two virtual anchor taxa ``(V, U)`` to ``inner_dm`` in :math:`O(c)` RAM.

        Index ``0`` is virtual taxon ``V`` (proximal / upper backbone side),
        index ``1`` is virtual taxon ``U`` (distal / lower backbone side), and
        indices ``2 .. c + 1`` correspond to ``inner_dm[0 .. c - 1]``.
        """
        c = len(inner_dm)
        dt = inner_dm.dtype
        dv = np.ascontiguousarray(d_v_to_q, dtype=dt).reshape(-1)
        du = np.ascontiguousarray(d_u_to_q, dtype=dt).reshape(-1)
        if dv.shape[0] != c or du.shape[0] != c:
            raise ValueError(
                f"Anchor distance vectors must have length {c}, got {dv.shape[0]} and {du.shape[0]}."
            )
        ids = (str(anchor_ids[0]), str(anchor_ids[1])) + inner_dm.ids
        return cls(
            None,
            f"virtual_anchor({inner_dm.metric})",
            ids=ids,
            dtype=dt,
            _backend="virtual_anchor",
            _state={
                "n": c + 2,
                "inner": inner_dm,
                "d_uv": dt.type(d_uv),
                "d_v": dv,
                "d_u": du,
            },
        )

    # ------------------------------------------------------------------
    # Properties & metadata
    # ------------------------------------------------------------------

    @property
    def shape(self) -> tuple[int, int]:
        return (self._n, self._n)

    @property
    def ids(self) -> tuple[str, ...]:
        return self._ids

    @property
    def dtype(self) -> np.dtype:
        return self._dtype

    @property
    def metric(self) -> str:
        return self._metric

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def is_dense(self) -> bool:
        return self._backend == "dense"

    def __len__(self) -> int:
        return self._n

    def __repr__(self) -> str:
        return (
            f"LazyDistanceMatrix(shape={self.shape}, backend={self._backend!r}, "
            f"metric={self._metric!r}, dtype={self._dtype})"
        )

    # ------------------------------------------------------------------
    # Hot-path row & block accessors (used directly by `_bme_dfree`)
    # ------------------------------------------------------------------

    def _normalize_indices(
        self, indices: Sequence[int] | np.ndarray, name: str
    ) -> np.ndarray:
        """Validate 1D indices, normalizing negative values and checking bounds."""
        arr = np.ascontiguousarray(indices, dtype=np.intp)
        if arr.ndim != 1:
            raise ValueError(f"`{name}` must be 1D.")
        if arr.shape[0] > 0:
            mn = int(arr.min())
            if mn < 0:
                arr = np.ascontiguousarray(
                    np.where(arr < 0, arr + self._n, arr), dtype=np.intp
                )
                mn = int(arr.min())
            if mn < 0 or int(arr.max()) >= self._n:
                raise IndexError(
                    f"`{name}` contains index out of range [0, {self._n})."
                )
        return arr

    def row_prefix(
        self,
        row: int,
        stop: int | None = None,
        out: np.ndarray | None = None,
        threads: int | None = None,
    ) -> np.ndarray:
        """Return 1D C-contiguous array `d(row, 0 .. stop - 1)`.

        For dense arrays (and lower-triangular condensed arrays when `stop <= row`),
        returns a zero-copy read-only view when `out is None`.
        """
        n = self._n
        row = int(row)
        if row < 0:
            row += n
        if row < 0 or row >= n:
            raise IndexError(f"Row index {row} out of range [0, {n}).")
        stop_i = n if stop is None else int(stop)
        if stop_i < 0:
            stop_i += n
        stop_i = max(0, min(stop_i, n))

        st = self._state
        b = self._backend

        if b == "dense":
            view = st["data"][row, :stop_i]
            if out is None:
                ro = view.view()
                ro.setflags(write=False)
                return ro
            if out.ndim != 1 or out.shape[0] < stop_i:
                raise ValueError(
                    f"`out` must be 1D with length >= {stop_i}, got shape {out.shape}."
                )
            if out.dtype != self._dtype:
                raise ValueError(
                    f"`out` dtype {out.dtype} does not match matrix dtype {self._dtype}."
                )
            if not out.flags["WRITEABLE"]:
                raise ValueError("`out` buffer is not writeable.")
            buf = out[:stop_i]
            buf[:] = view
            return buf

        if b == "condensed" and st["is_lower"] and stop_i <= row and out is None:
            off = (row * (row - 1)) >> 1
            ro = st["data"][off : off + stop_i].view()
            ro.setflags(write=False)
            return ro

        out_view = None
        if out is None:
            buf = np.empty(stop_i, dtype=self._dtype)
        else:
            if out.ndim != 1 or out.shape[0] < stop_i:
                raise ValueError(
                    f"`out` must be 1D with length >= {stop_i}, got shape {out.shape}."
                )
            if out.dtype != self._dtype:
                raise ValueError(
                    f"`out` dtype {out.dtype} does not match matrix dtype {self._dtype}."
                )
            if not out.flags["WRITEABLE"]:
                raise ValueError("`out` buffer is not writeable.")
            out_view = out[:stop_i]
            if out_view.flags["C_CONTIGUOUS"]:
                buf = out_view
                out_view = None
            else:
                buf = np.empty(stop_i, dtype=self._dtype)

        if stop_i == 0:
            return out_view if out_view is not None else buf

        nt = _resolve_threads(threads)
        if b == "dna":
            dna_row_prefix(
                st["planes"], st["has_valid"], st["n_sites"], row, stop_i, buf,
                st["metric_code"], st["coef"], st["gamma"], nt, st["nan_fill"],
            )
        elif b == "protein":
            prot_row_prefix(
                st["seqs"], st["has_valid"], row, stop_i, buf,
                st["metric_code"], st["coef"], st["gamma"], nt, st["nan_fill"],
            )
        elif b == "condensed":
            condensed_row_prefix(st["data"], n, st["is_lower"], row, stop_i, buf, nt)
        elif b == "features":
            feat_row_prefix(st["X"], st["norms"], row, stop_i, buf, st["metric_code"], nt)
        elif b == "indexed_dense":
            idx_map = st["idx"]
            buf[:] = st["data"][idx_map[row], idx_map[:stop_i]]
        elif b == "indexed_condensed":
            if st["data"].size == 0:
                buf[:] = 0.0
            else:
                idx_map = st["idx"]
                orig_n = st["orig_n"]
                r0 = int(idx_map[row])
                cols = idx_map[:stop_i].astype(np.int64, copy=False)
                lo = np.minimum(r0, cols)
                hi = np.maximum(r0, cols)
                eq = lo == hi
                if st["is_lower"]:
                    pos = (hi * (hi - 1)) // 2 + lo
                else:
                    pos = (lo * (2 * orig_n - 3 - lo)) // 2 - 1 + hi
                pos = np.where(eq, 0, pos)
                vals = st["data"][pos]
                buf[:] = np.where(eq, 0.0, vals)
        elif b == "virtual_anchor":
            if row == 0:
                buf[0] = 0.0
                if stop_i > 1:
                    buf[1] = st["d_uv"]
                if stop_i > 2:
                    buf[2:stop_i] = st["d_v"][: stop_i - 2]
            elif row == 1:
                buf[0] = st["d_uv"]
                if stop_i > 1:
                    buf[1] = 0.0
                if stop_i > 2:
                    buf[2:stop_i] = st["d_u"][: stop_i - 2]
            else:
                q_idx = row - 2
                buf[0] = st["d_v"][q_idx]
                if stop_i > 1:
                    buf[1] = st["d_u"][q_idx]
                if stop_i > 2:
                    st["inner"].row_prefix(q_idx, stop_i - 2, out=buf[2:stop_i], threads=nt)
        elif b == "indexed_lazy":
            idx_map = st["idx"]
            base_dm = st["base"]
            if stop_i < (len(base_dm) >> 1):
                buf[:] = base_dm.cross_block(
                    idx_map[row : row + 1], idx_map[:stop_i], threads=nt
                )[0]
            else:
                full_row = base_dm.row_prefix(int(idx_map[row]), len(base_dm), threads=nt)
                buf[:] = full_row[idx_map[:stop_i]]
        else:
            # Generic Python callable fallback
            data = st["data"]
            func = st["func"]
            row_item = data[row : row + 1] if isinstance(data, np.ndarray) else [data[row]]
            col_items = data[:stop_i]
            res = np.asarray(func(row_item, col_items), dtype=self._dtype).reshape(-1)
            buf[:] = res
            if row < stop_i:
                buf[row] = 0.0
        if out_view is not None:
            out_view[:] = buf
            return out_view
        return buf

    def row_block(
        self,
        rows: Sequence[int] | np.ndarray,
        stop: int | None = None,
        out: np.ndarray | None = None,
        threads: int | None = None,
    ) -> np.ndarray:
        """Return 2D C-contiguous array of shape `(len(rows), stop)` with `d(rows[a], j)`."""
        n = self._n
        rows_arr = self._normalize_indices(rows, "rows")
        n_rows = int(rows_arr.shape[0])
        stop_i = n if stop is None else int(stop)
        if stop_i < 0:
            stop_i += n
        stop_i = max(0, min(stop_i, n))

        out_view = None
        if out is None:
            buf = np.empty((n_rows, stop_i), dtype=self._dtype)
        else:
            if out.ndim != 2 or out.shape[0] < n_rows or out.shape[1] < stop_i:
                raise ValueError(
                    f"`out` must be 2D with shape >= ({n_rows}, {stop_i}), got {out.shape}."
                )
            if out.dtype != self._dtype:
                raise ValueError(
                    f"`out` dtype {out.dtype} does not match matrix dtype {self._dtype}."
                )
            if not out.flags["WRITEABLE"]:
                raise ValueError("`out` buffer is not writeable.")
            out_view = out[:n_rows, :stop_i]
            if out_view.flags["C_CONTIGUOUS"]:
                buf = out_view
                out_view = None
            else:
                buf = np.empty((n_rows, stop_i), dtype=self._dtype)

        if n_rows == 0 or stop_i == 0:
            return out_view if out_view is not None else buf

        st = self._state
        b = self._backend
        nt = _resolve_threads(threads)

        if b == "dense":
            buf[:] = st["data"][rows_arr, :stop_i]
        elif b == "dna":
            dna_row_block(
                st["planes"], st["has_valid"], st["n_sites"], rows_arr, n_rows, stop_i,
                buf, st["metric_code"], st["coef"], st["gamma"], nt, st["nan_fill"],
            )
        elif b == "protein":
            prot_row_block(
                st["seqs"], st["has_valid"], rows_arr, n_rows, stop_i,
                buf, st["metric_code"], st["coef"], st["gamma"], nt, st["nan_fill"],
            )
        elif b == "condensed":
            condensed_row_block(
                st["data"], n, st["is_lower"], rows_arr, n_rows, stop_i, buf, nt
            )
        elif b == "features":
            feat_row_block(
                st["X"], st["norms"], rows_arr, n_rows, stop_i, buf, st["metric_code"], nt
            )
        elif b == "indexed_dense":
            idx_map = st["idx"]
            orig_r = idx_map[rows_arr]
            orig_c = idx_map[:stop_i]
            buf[:] = st["data"][orig_r[:, None], orig_c[None, :]]
        elif b == "indexed_condensed":
            if st["data"].size == 0:
                buf[:] = 0.0
            else:
                idx_map = st["idx"]
                orig_n = st["orig_n"]
                orig_r = idx_map[rows_arr].astype(np.int64, copy=False)[:, None]
                orig_c = idx_map[:stop_i].astype(np.int64, copy=False)[None, :]
                lo = np.minimum(orig_r, orig_c)
                hi = np.maximum(orig_r, orig_c)
                eq = lo == hi
                if st["is_lower"]:
                    pos = (hi * (hi - 1)) // 2 + lo
                else:
                    pos = (lo * (2 * orig_n - 3 - lo)) // 2 - 1 + hi
                pos = np.where(eq, 0, pos)
                vals = st["data"][pos]
                buf[:] = np.where(eq, 0.0, vals)
        elif b == "virtual_anchor":
            q_mask = rows_arr >= 2
            if not np.all(q_mask):
                for a_i, r_i in enumerate(rows_arr):
                    if r_i < 2:
                        self.row_prefix(int(r_i), stop_i, out=buf[a_i], threads=nt)
            if np.any(q_mask):
                q_pos = np.flatnonzero(q_mask)
                q_rows = rows_arr[q_pos] - 2
                buf[q_pos, 0] = st["d_v"][q_rows]
                if stop_i > 1:
                    buf[q_pos, 1] = st["d_u"][q_rows]
                if stop_i > 2:
                    sub_blk = st["inner"].row_block(q_rows, stop_i - 2, threads=nt)
                    buf[q_pos, 2:stop_i] = sub_blk
        elif b == "indexed_lazy":
            idx_map = st["idx"]
            base_dm = st["base"]
            orig_r = idx_map[rows_arr]
            orig_c = idx_map[:stop_i]
            buf[:] = base_dm.cross_block(orig_r, orig_c, threads=nt)
        else:
            data = st["data"]
            func = st["func"]
            row_items = data[rows_arr] if isinstance(data, np.ndarray) else [data[int(r)] for r in rows_arr]
            col_items = data[:stop_i]
            res = np.asarray(func(row_items, col_items), dtype=self._dtype)
            buf[:] = res.reshape(n_rows, stop_i)
            for a_i, r_i in enumerate(rows_arr):
                if 0 <= r_i < stop_i:
                    buf[a_i, r_i] = 0.0
        if out_view is not None:
            out_view[:] = buf
            return out_view
        return buf

    def cross_block(
        self,
        rows: Sequence[int] | np.ndarray,
        cols: Sequence[int] | np.ndarray,
        *,
        col_dm: LazyDistanceMatrix | None = None,
        out: np.ndarray | None = None,
        threads: int | None = None,
    ) -> np.ndarray:
        """Return 2D C-contiguous array ``(len(rows), len(cols))`` with ``d(rows[a], cols[b])``.

        Computes cross-distances between arbitrary row and column index subsets
        without copying the full dataset. Pass ``col_dm=self.subset(cols)`` to
        keep the small column subset contiguous in L3 cache across repeated
        query tiles (e.g., placing millions of queries onto a backbone).
        """
        rows_arr = self._normalize_indices(rows, "rows")
        cols_arr = self._normalize_indices(cols, "cols")
        n_rows = int(rows_arr.shape[0])
        n_cols = int(cols_arr.shape[0])

        out_view = None
        if out is None:
            buf = np.empty((n_rows, n_cols), dtype=self._dtype)
        else:
            if out.ndim != 2 or out.shape[0] < n_rows or out.shape[1] < n_cols:
                raise ValueError(
                    f"`out` must be 2D with shape >= ({n_rows}, {n_cols}), got {out.shape}."
                )
            if out.dtype != self._dtype:
                raise ValueError(
                    f"`out` dtype {out.dtype} does not match matrix dtype {self._dtype}."
                )
            if not out.flags["WRITEABLE"]:
                raise ValueError("`out` buffer is not writeable.")
            out_view = out[:n_rows, :n_cols]
            if out_view.flags["C_CONTIGUOUS"]:
                buf = out_view
                out_view = None
            else:
                buf = np.empty((n_rows, n_cols), dtype=self._dtype)

        if col_dm is not None:
            if not isinstance(col_dm, LazyDistanceMatrix):
                raise TypeError("`col_dm` must be a LazyDistanceMatrix instance.")
            if len(col_dm) != n_cols:
                raise ValueError(
                    f"`col_dm` length ({len(col_dm)}) does not match len(cols) ({n_cols})."
                )

        if n_rows == 0 or n_cols == 0:
            return out_view if out_view is not None else buf

        st = self._state
        b = self._backend
        nt = _resolve_threads(threads)

        if b == "dense":
            buf[:] = st["data"][rows_arr[:, None], cols_arr[None, :]]
        elif b == "indexed_dense":
            idx_map = st["idx"]
            orig_r = idx_map[rows_arr]
            orig_c = idx_map[cols_arr]
            buf[:] = st["data"][orig_r[:, None], orig_c[None, :]]
        elif b in ("condensed", "indexed_condensed"):
            if st["data"].size == 0:
                buf[:] = 0.0
            else:
                if b == "indexed_condensed":
                    idx_map = st["idx"]
                    orig_n = st["orig_n"]
                    orig_r = idx_map[rows_arr].astype(np.int64, copy=False)[:, None]
                    orig_c = idx_map[cols_arr].astype(np.int64, copy=False)[None, :]
                else:
                    orig_n = self._n
                    orig_r = rows_arr.astype(np.int64, copy=False)[:, None]
                    orig_c = cols_arr.astype(np.int64, copy=False)[None, :]
                lo = np.minimum(orig_r, orig_c)
                hi = np.maximum(orig_r, orig_c)
                eq = lo == hi
                if st["is_lower"]:
                    pos = (hi * (hi - 1)) // 2 + lo
                else:
                    pos = (lo * (2 * orig_n - 3 - lo)) // 2 - 1 + hi
                pos = np.where(eq, 0, pos)
                vals = st["data"][pos]
                buf[:] = np.where(eq, 0.0, vals)
        elif b == "dna":
            if col_dm is not None:
                if (
                    col_dm._backend != "dna"
                    or col_dm._state["n_sites"] != st["n_sites"]
                    or col_dm._state["has_valid"] != st["has_valid"]
                    or col_dm._state["planes"].shape[1:] != st["planes"].shape[1:]
                ):
                    raise ValueError(
                        "`col_dm` is incompatible with this DNA LazyDistanceMatrix."
                    )
                col_planes = col_dm._state["planes"]
            else:
                col_planes = np.ascontiguousarray(st["planes"][cols_arr])
            dna_cross_block(
                st["planes"], col_planes, st["has_valid"], st["n_sites"],
                rows_arr, cols_arr, n_rows, n_cols, buf,
                st["metric_code"], st["coef"], st["gamma"], nt, st["nan_fill"],
            )
        elif b == "protein":
            if col_dm is not None:
                if (
                    col_dm._backend != "protein"
                    or col_dm._state["has_valid"] != st["has_valid"]
                    or col_dm._state["seqs"].shape[1] != st["seqs"].shape[1]
                ):
                    raise ValueError(
                        "`col_dm` is incompatible with this protein LazyDistanceMatrix."
                    )
                col_seqs = col_dm._state["seqs"]
            else:
                col_seqs = np.ascontiguousarray(st["seqs"][cols_arr])
            prot_cross_block(
                st["seqs"], col_seqs, st["has_valid"],
                rows_arr, cols_arr, n_rows, n_cols, buf,
                st["metric_code"], st["coef"], st["gamma"], nt, st["nan_fill"],
            )
        elif b == "features":
            if col_dm is not None:
                if (
                    col_dm._backend != "features"
                    or col_dm._state["X"].shape[1] != st["X"].shape[1]
                    or col_dm._state["X"].dtype != st["X"].dtype
                    or (col_dm._state["norms"].size == 0) != (st["norms"].size == 0)
                ):
                    raise ValueError(
                        "`col_dm` is incompatible with this feature LazyDistanceMatrix."
                    )
                col_X = col_dm._state["X"]
                col_norms = col_dm._state["norms"]
            else:
                col_X = np.ascontiguousarray(st["X"][cols_arr])
                col_norms = (
                    np.ascontiguousarray(st["norms"][cols_arr])
                    if st["norms"].size
                    else st["norms"]
                )
            feat_cross_block(
                st["X"], st["norms"], col_X, col_norms,
                rows_arr, cols_arr, n_rows, n_cols, buf,
                st["metric_code"], nt,
            )
        elif b == "virtual_anchor":
            # Fast zero-copy path for virtual anchors + inner queries
            r_inner_mask = rows_arr >= 2
            c_inner_mask = cols_arr >= 2
            # Fill any anchor rows (r < 2) directly
            if not np.all(r_inner_mask):
                for a_i, r_i in enumerate(rows_arr):
                    if r_i == 0:
                        for b_j, c_j in enumerate(cols_arr):
                            if c_j == 0:
                                buf[a_i, b_j] = 0.0
                            elif c_j == 1:
                                buf[a_i, b_j] = st["d_uv"]
                            else:
                                buf[a_i, b_j] = st["d_v"][c_j - 2]
                    elif r_i == 1:
                        for b_j, c_j in enumerate(cols_arr):
                            if c_j == 0:
                                buf[a_i, b_j] = st["d_uv"]
                            elif c_j == 1:
                                buf[a_i, b_j] = 0.0
                            else:
                                buf[a_i, b_j] = st["d_u"][c_j - 2]
            if np.any(r_inner_mask):
                r_pos = np.flatnonzero(r_inner_mask)
                q_rows = rows_arr[r_pos] - 2
                if not np.all(c_inner_mask):
                    for b_j, c_j in enumerate(cols_arr):
                        if c_j == 0:
                            buf[r_pos, b_j] = st["d_v"][q_rows]
                        elif c_j == 1:
                            buf[r_pos, b_j] = st["d_u"][q_rows]
                if np.any(c_inner_mask):
                    c_pos = np.flatnonzero(c_inner_mask)
                    q_cols = cols_arr[c_pos] - 2
                    inner_col_dm = (
                        col_dm._state["inner"]
                        if col_dm is not None
                        and col_dm._backend == "virtual_anchor"
                        and len(q_cols) == len(col_dm._state["inner"])
                        else None
                    )
                    sub_blk = st["inner"].cross_block(
                        q_rows, q_cols, col_dm=inner_col_dm, threads=nt
                    )
                    buf[np.ix_(r_pos, c_pos)] = sub_blk
        elif b == "indexed_lazy":
            idx_map = st["idx"]
            buf[:] = st["base"].cross_block(
                idx_map[rows_arr], idx_map[cols_arr], threads=nt
            )
        else:
            data = st["data"]
            func = st["func"]
            row_items = (
                data[rows_arr]
                if isinstance(data, np.ndarray)
                else [data[int(r)] for r in rows_arr]
            )
            col_items = (
                data[cols_arr]
                if isinstance(data, np.ndarray)
                else [data[int(c)] for c in cols_arr]
            )
            res = np.asarray(func(row_items, col_items), dtype=self._dtype)
            buf[:] = res.reshape(n_rows, n_cols)
            # Zero any identical (row, col) index pairs
            eq_mask = rows_arr[:, None] == cols_arr[None, :]
            if np.any(eq_mask):
                buf[eq_mask] = 0.0
        if out_view is not None:
            out_view[:] = buf
            return out_view
        return buf

    # ------------------------------------------------------------------
    # Indexing & materialization utilities
    # ------------------------------------------------------------------

    def __getitem__(self, key):
        n = self._n
        if isinstance(key, (int, np.integer)) and not isinstance(key, (bool, np.bool_)):
            return self.row_prefix(int(key), n)

        if isinstance(key, tuple) and len(key) == 2:
            rkey, ckey = key
            r_is_int = isinstance(rkey, (int, np.integer)) and not isinstance(
                rkey, (bool, np.bool_)
            )
            c_is_int = isinstance(ckey, (int, np.integer)) and not isinstance(
                ckey, (bool, np.bool_)
            )
            if r_is_int and c_is_int:
                ri = int(rkey)
                ci = int(ckey)
                if ri < 0:
                    ri += n
                if ci < 0:
                    ci += n
                if ri < 0 or ri >= n or ci < 0 or ci >= n:
                    raise IndexError(f"Index ({rkey}, {ckey}) out of range for size {n}.")
                if ri == ci:
                    return self._dtype.type(0.0).item()
                st = self._state
                b = self._backend
                if b == "dense":
                    return st["data"][ri, ci].item()
                if b == "dna":
                    return self._dtype.type(
                        dna_pair_dist(
                            st["planes"], st["has_valid"], st["n_sites"],
                            ri, ci, st["metric_code"], st["coef"], st["gamma"], st["nan_fill"],
                        )
                    ).item()
                if b == "protein":
                    return self._dtype.type(
                        prot_pair_dist(
                            st["seqs"], st["has_valid"],
                            ri, ci, st["metric_code"], st["coef"], st["gamma"], st["nan_fill"],
                        )
                    ).item()
                if b == "condensed":
                    lo, hi = (ri, ci) if ri < ci else (ci, ri)
                    if st["is_lower"]:
                        idx = (hi * (hi - 1)) // 2 + lo
                    else:
                        idx = ((lo * (2 * n - 3 - lo)) >> 1) - 1 + hi
                    return st["data"][idx].item()
                if b == "features":
                    return self._dtype.type(
                        feat_pair_dist(st["X"], st["norms"], ri, ci, st["metric_code"])
                    ).item()
                if b == "indexed_dense":
                    idx_map = st["idx"]
                    return st["data"][int(idx_map[ri]), int(idx_map[ci])].item()
                if b == "indexed_condensed":
                    idx_map = st["idx"]
                    r0 = int(idx_map[ri])
                    c0 = int(idx_map[ci])
                    if r0 == c0:
                        return self._dtype.type(0.0).item()
                    lo, hi = (r0, c0) if r0 < c0 else (c0, r0)
                    orig_n = st["orig_n"]
                    if st["is_lower"]:
                        pos = (hi * (hi - 1)) // 2 + lo
                    else:
                        pos = (lo * (2 * orig_n - 3 - lo)) // 2 - 1 + hi
                    return st["data"][pos].item()
                if b == "virtual_anchor":
                    if ri > ci:
                        ri, ci = ci, ri
                    if ri == 0 and ci == 1:
                        return self._dtype.type(st["d_uv"]).item()
                    if ri == 0:
                        return st["d_v"][ci - 2].item()
                    if ri == 1:
                        return st["d_u"][ci - 2].item()
                    return st["inner"][ri - 2, ci - 2]
                if b == "indexed_lazy":
                    idx_map = st["idx"]
                    return st["base"][int(idx_map[ri]), int(idx_map[ci])]
                # Generic callable fallback
                data = st["data"]
                func = st["func"]
                r_item = data[ri : ri + 1] if isinstance(data, np.ndarray) else [data[ri]]
                c_item = data[ci : ci + 1] if isinstance(data, np.ndarray) else [data[ci]]
                return self._dtype.type(np.asarray(func(r_item, c_item)).reshape(-1)[0]).item()

            if r_is_int:
                if isinstance(ckey, slice) and ckey.start in (None, 0) and ckey.step in (None, 1):
                    return self.row_prefix(int(rkey), n if ckey.stop is None else ckey.stop)
                full = self.row_prefix(int(rkey), n)
                return full[ckey]

            if isinstance(rkey, slice):
                r_idx = np.arange(*rkey.indices(n), dtype=np.intp)
            else:
                r_raw = np.asarray(rkey)
                if r_raw.dtype == np.bool_:
                    if r_raw.ndim != 1 or r_raw.shape[0] != n:
                        raise IndexError(
                            f"Boolean row mask must be 1D of length {n}, got shape {r_raw.shape}."
                        )
                    r_idx = np.flatnonzero(r_raw).astype(np.intp, copy=False)
                else:
                    r_idx = self._normalize_indices(r_raw, "rows")

            if isinstance(ckey, slice) and ckey.start in (None, 0) and ckey.step in (None, 1):
                return self.row_block(r_idx, n if ckey.stop is None else ckey.stop)
            full_blk = self.row_block(r_idx, n)
            return full_blk[:, ckey]

        raise IndexError(f"Unsupported index: {key!r}")

    def reorder(
        self,
        indices: Sequence[int] | np.ndarray,
        *,
        materialize_limit: int = 4096,
    ) -> LazyDistanceMatrix:
        """Return a new ``LazyDistanceMatrix`` with taxa permuted or subsetted by ``indices``.

        Zero-copy when ``indices`` is the identity permutation, or when wrapping
        large dense/condensed matrices (``len(indices) > materialize_limit``).
        """
        idx = np.ascontiguousarray(indices, dtype=np.intp)
        if idx.ndim != 1:
            raise ValueError("`indices` must be 1D.")
        m_new = int(idx.shape[0])
        if m_new > 0 and (int(idx.min()) < 0 or int(idx.max()) >= self._n):
            raise IndexError("Subset/reorder indices out of bounds.")
        if m_new == self._n and np.array_equal(idx, np.arange(self._n, dtype=np.intp)):
            return self

        new_ids = tuple(self._ids[int(i)] for i in idx)
        st = self._state
        b = self._backend
        if b == "dna":
            new_st = dict(st)
            new_st["planes"] = np.ascontiguousarray(st["planes"][idx])
            new_st["n"] = m_new
            return LazyDistanceMatrix(None, self._metric, ids=new_ids, dtype=self._dtype, _backend=b, _state=new_st)
        if b == "protein":
            new_st = dict(st)
            new_st["seqs"] = np.ascontiguousarray(st["seqs"][idx])
            new_st["n"] = m_new
            return LazyDistanceMatrix(None, self._metric, ids=new_ids, dtype=self._dtype, _backend=b, _state=new_st)
        if b == "features":
            new_st = dict(st)
            new_st["X"] = np.ascontiguousarray(st["X"][idx])
            new_st["norms"] = np.ascontiguousarray(st["norms"][idx]) if st["norms"].size else st["norms"]
            new_st["n"] = m_new
            return LazyDistanceMatrix(None, self._metric, ids=new_ids, dtype=self._dtype, _backend=b, _state=new_st)
        if b == "dense":
            if m_new <= materialize_limit:
                sub = np.ascontiguousarray(st["data"][np.ix_(idx, idx)])
                return LazyDistanceMatrix.from_dense(sub, ids=new_ids, dtype=self._dtype)
            return LazyDistanceMatrix(
                None,
                self._metric,
                ids=new_ids,
                dtype=self._dtype,
                _backend="indexed_dense",
                _state={"n": m_new, "data": st["data"], "idx": idx},
            )
        if b == "indexed_dense":
            comp = np.ascontiguousarray(st["idx"][idx], dtype=np.intp)
            if m_new <= materialize_limit:
                sub = np.ascontiguousarray(st["data"][np.ix_(comp, comp)])
                return LazyDistanceMatrix.from_dense(sub, ids=new_ids, dtype=self._dtype)
            return LazyDistanceMatrix(
                None,
                self._metric,
                ids=new_ids,
                dtype=self._dtype,
                _backend="indexed_dense",
                _state={"n": m_new, "data": st["data"], "idx": comp},
            )
        if b == "condensed":
            return LazyDistanceMatrix(
                None,
                self._metric,
                ids=new_ids,
                dtype=self._dtype,
                _backend="indexed_condensed",
                _state={
                    "n": m_new,
                    "orig_n": self._n,
                    "data": st["data"],
                    "is_lower": st["is_lower"],
                    "idx": idx,
                },
            )
        if b == "indexed_condensed":
            comp = np.ascontiguousarray(st["idx"][idx], dtype=np.intp)
            return LazyDistanceMatrix(
                None,
                self._metric,
                ids=new_ids,
                dtype=self._dtype,
                _backend="indexed_condensed",
                _state={
                    "n": m_new,
                    "orig_n": st["orig_n"],
                    "data": st["data"],
                    "is_lower": st["is_lower"],
                    "idx": comp,
                },
            )
        if b == "virtual_anchor":
            if m_new >= 2 and idx[0] == 0 and idx[1] == 1 and np.all(idx[2:] >= 2):
                sub_q = idx[2:] - 2
                sub_inner = st["inner"].reorder(sub_q, materialize_limit=materialize_limit)
                return LazyDistanceMatrix.from_virtual_anchors(
                    sub_inner,
                    float(st["d_uv"]),
                    st["d_v"][sub_q],
                    st["d_u"][sub_q],
                    anchor_ids=(self._ids[0], self._ids[1]),
                )
            if m_new > 0 and np.all(idx >= 2):
                return st["inner"].reorder(idx - 2, materialize_limit=materialize_limit)
            return LazyDistanceMatrix(
                None,
                self._metric,
                ids=new_ids,
                dtype=self._dtype,
                _backend="indexed_lazy",
                _state={"n": m_new, "base": self, "idx": idx},
            )
        if b == "indexed_lazy":
            comp = np.ascontiguousarray(st["idx"][idx], dtype=np.intp)
            return LazyDistanceMatrix(
                None,
                self._metric,
                ids=new_ids,
                dtype=self._dtype,
                _backend="indexed_lazy",
                _state={"n": m_new, "base": st["base"], "idx": comp},
            )
        if b == "callable":
            data = st["data"]
            new_data = data[idx] if isinstance(data, np.ndarray) else [data[int(i)] for i in idx]
            return LazyDistanceMatrix(new_data, st["func"], ids=new_ids, dtype=self._dtype)
        raise NotImplementedError(f"`reorder` is not implemented for backend {b!r}.")

    def subset(
        self,
        indices: Sequence[int] | np.ndarray,
        *,
        materialize_limit: int = 4096,
    ) -> LazyDistanceMatrix:
        """Alias for :meth:`reorder` — subset and/or permute taxa by ``indices``."""
        return self.reorder(indices, materialize_limit=materialize_limit)

    def deduplicate(
        self,
        threads: int | None = None,
    ) -> tuple[LazyDistanceMatrix, list[list[int]]]:
        """Deduplicate identical raw-data taxa in :math:`O(N \\cdot L)` time.

        Supported for raw-data backends (``"dna"``, ``"protein"``, and
        ``"features"``). Uses parallel 64-bit row hashing followed by exact
        byte-equality verification so there is zero hash-collision risk.
        Preserves first-occurrence order and exact ``f81`` empirical base
        frequencies computed from the full alignment.

        Returns
        -------
        unique_dm : LazyDistanceMatrix
            Provider containing only the ``U`` unique representative taxa
            (returns ``self`` with zero copy when all taxa are already unique).
        groups : list of list of int
            Length-``U`` list where ``groups[u]`` contains all original taxon
            indices identical to unique representative ``u`` (with
            ``groups[u][0]`` being the first occurrence).
        """
        b = self._backend
        st = self._state
        n = self._n

        if b == "dna":
            planes = st["planes"]
            raw = (
                planes.view(np.uint8).reshape(n, -1)
                if planes.shape[2] > 0
                else np.empty((n, 0), dtype=np.uint8)
            )
            if st["n_sites"] == 0:
                mergeable = np.zeros(n, dtype=bool)
            elif st["has_valid"]:
                mergeable = np.any(planes[:, 2, :] != 0, axis=1)
            else:
                mergeable = np.ones(n, dtype=bool)
        elif b == "protein":
            raw = np.ascontiguousarray(st["seqs"], dtype=np.uint8)
            if raw.shape[1] == 0:
                mergeable = np.zeros(n, dtype=bool)
            elif st["has_valid"]:
                mergeable = np.any(raw != 0, axis=1)
            else:
                mergeable = np.ones(n, dtype=bool)
        elif b == "features":
            X = st["X"]
            # Normalize IEEE-754 -0.0 -> +0.0 without mutating st["X"]
            X_norm = np.ascontiguousarray(X + X.dtype.type(0.0))
            raw = (
                X_norm.view(np.uint8).reshape(n, -1)
                if X_norm.shape[1] > 0
                else np.empty((n, 0), dtype=np.uint8)
            )
            mergeable = np.all(np.isfinite(X), axis=1)
            if st["metric_code"] == FEAT_COSINE:
                if X.shape[1] == 0:
                    mergeable[:] = False
                else:
                    mergeable &= st["norms"] != 0
        else:
            raise ValueError(
                f"`deduplicate()` is supported for raw-data backends "
                f"('dna', 'protein', 'features'), not {b!r}."
            )

        hashes = np.empty(n, dtype=np.uint64)
        hash_rows_bytes(raw, hashes, _resolve_threads(threads))

        buckets: dict[int, list[int]] = {}
        rep_idx: list[int] = []
        groups: list[list[int]] = []

        for i in range(n):
            if not mergeable[i]:
                rep_idx.append(i)
                groups.append([i])
                continue
            h = int(hashes[i])
            cand = buckets.get(h)
            matched = -1
            if cand is not None:
                row_i = raw[i]
                for g_idx in cand:
                    if np.array_equal(row_i, raw[rep_idx[g_idx]]):
                        matched = g_idx
                        break
            if matched >= 0:
                groups[matched].append(i)
            else:
                g_idx = len(rep_idx)
                rep_idx.append(i)
                groups.append([i])
                if cand is None:
                    buckets[h] = [g_idx]
                else:
                    cand.append(g_idx)

        if len(rep_idx) == n:
            return self, groups
        return self.subset(np.asarray(rep_idx, dtype=np.intp)), groups

    def to_condensed(self, threads: int | None = None) -> np.ndarray:
        """Materialize the condensed upper-triangular distance array (SciPy `squareform`)."""
        n = self._n
        out = np.empty(n * (n - 1) // 2, dtype=self._dtype)
        nt = _resolve_threads(threads)
        st = self._state
        b = self._backend
        if b == "dna":
            dna_condensed_dm(
                st["planes"], st["has_valid"], st["n_sites"], out,
                st["metric_code"], st["coef"], st["gamma"], nt, st["nan_fill"],
            )
            return out
        if b == "protein":
            prot_condensed_dm(
                st["seqs"], st["has_valid"], out,
                st["metric_code"], st["coef"], st["gamma"], nt, st["nan_fill"],
            )
            return out
        if b == "condensed" and not st["is_lower"]:
            out[:] = st["data"]
            return out
        # Fallback for dense / lower-condensed / features / callable / indexed
        row_buf = np.empty(n, dtype=self._dtype)
        pos = 0
        for i in range(n - 1):
            r = self.row_prefix(i, n, out=row_buf, threads=nt)
            cnt = n - 1 - i
            out[pos : pos + cnt] = r[i + 1 :]
            pos += cnt
        return out

    def to_dense(self, threads: int | None = None) -> np.ndarray:
        """Materialize a full `(n, n)` symmetric C-contiguous `ndarray`."""
        n = self._n
        if self._backend == "dense":
            return self._state["data"].copy()
        nt = _resolve_threads(threads)
        if self._backend in ("dna", "protein"):
            cond = self.to_condensed(threads=nt)
            out = np.empty((n, n), dtype=self._dtype)
            condensed_to_dense(cond, n, False, out, nt)
            return out
        if self._backend == "condensed":
            out = np.empty((n, n), dtype=self._dtype)
            condensed_to_dense(self._state["data"], n, self._state["is_lower"], out, nt)
            return out
        if self._backend == "virtual_anchor":
            st = self._state
            out = np.empty((n, n), dtype=self._dtype)
            out[0, 0] = out[1, 1] = self._dtype.type(0.0)
            out[0, 1] = out[1, 0] = self._dtype.type(st["d_uv"])
            out[0, 2:] = out[2:, 0] = st["d_v"].astype(self._dtype, copy=False)
            out[1, 2:] = out[2:, 1] = st["d_u"].astype(self._dtype, copy=False)
            out[2:, 2:] = st["inner"].to_dense(threads=nt)
            return out
        if self._backend == "indexed_lazy":
            st = self._state
            sub = st["base"].subset(st["idx"], materialize_limit=0)
            return sub.to_dense(threads=nt)
        out = np.empty((n, n), dtype=self._dtype)
        for i in range(n):
            self.row_prefix(i, n, out=out[i], threads=nt)
        return out


def align_dists(
    alignment,
    metric: str = "pdist",
    shared_by_all: bool = True,
    *,
    seqtype: str | None = None,
    gamma: float | None = None,
    freqs: Sequence[float] | None = None,
    proportion: bool = True,
    case_insensitive: bool | None = None,
    max_dist: float | None = None,
    format: str = "auto",
    dtype=np.float64,
    threads: int | None = None,
    as_dm: bool = True,
):
    """Fast portable Cython + OpenMP ``align_dists`` matching ``skbio.alignment.align_dists``.

    Parameters
    ----------
    alignment : Path, str, skbio.TabularMSA, 2D uint8 ndarray, or sequence iterable
        Multiple sequence alignment (FASTA or PHYLIP file, ``TabularMSA``,
        2D ``uint8`` array, or iterable of sequences).
    metric : {'pdist', 'jc69', 'k2p', 'f81', 'jc20', 'hamming'}, default='pdist'
        Sequence distance metric.
    shared_by_all : bool, default=True
        Complete deletion (True, matching ``skbio.alignment.align_dists`` default) or
        pairwise deletion (False).
    seqtype : {'nucl', 'dna', 'rna', 'protein', 'generic'}, optional
        Sequence alphabet (auto-inferred when omitted).
    gamma : float, optional
        Gamma shape parameter (> 0) for rate heterogeneity.
    freqs : sequence of float, optional
        Base frequencies (A, C, G, T/U) for ``f81``.
    proportion : bool, default=True
        Normalize Hamming distance by sequence length.
    case_insensitive : bool, optional
        Treat lowercase residues as canonical.
    max_dist : float, optional
        Optional positive upper bound clamping distances exceeding ``max_dist`` as well
        as undefined (zero-overlap / saturated) pairs (None returns NaN).
    format : {'auto', 'fasta', 'phylip'}, default='auto'
        Alignment file format when ``alignment`` is a file path.
    dtype : float32 or float64, default=float64
        Output floating-point precision.
    threads : int, optional
        OpenMP thread count cap.
    as_dm : bool, default=True
        If True, return a ``skbio.DistanceMatrix`` (requires ``scikit-bio``);
        if False, return ``(condensed_ndarray, ids)`` with zero ``scikit-bio`` dependency.

    Returns
    -------
    skbio.DistanceMatrix or tuple of (ndarray, tuple of str)
        Pairwise evolutionary distances.
    """
    lazy = LazyDistanceMatrix.from_msa(
        alignment,
        metric=metric,
        seqtype=seqtype,
        shared_by_all=shared_by_all,
        gamma=gamma,
        freqs=freqs,
        proportion=proportion,
        case_insensitive=case_insensitive,
        max_dist=max_dist,
        format=format,
        dtype=dtype,
        threads=threads,
    )
    cond = lazy.to_condensed(threads=threads)
    if as_dm:
        try:
            from skbio.stats.distance import DistanceMatrix
        except ImportError as exc:
            raise ImportError(
                "`align_dists(..., as_dm=True)` requires `scikit-bio`. "
                "Pass `as_dm=False` to return `(condensed_ndarray, ids)` standalone."
            ) from exc

        return DistanceMatrix(cond, ids=lazy.ids, condensed=True)
    return cond, lazy.ids
