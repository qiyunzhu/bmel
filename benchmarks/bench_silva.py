"""Benchmark Delta-Free Exact BME (`bmel`) vs. scikit-bio (`skbio.tree.bme`) on SILVA.

Intended to run on `bird` (Xeon Platinum 8358) with:
    OMP_PLACES=cores OMP_PROC_BIND=close OMP_NUM_THREADS=1 \
        python benchmarks/bench_silva.py --sizes 1000 2000 5000 10000 20000 --shuffle
"""

from __future__ import annotations

import argparse
import gc
import os
import resource
import time
from pathlib import Path

import numpy as np

from bmel._bme_dfree import _bme_dfree


def load_silva_dm(parame_dir: Path, size: int, seed: int, dtype=np.float64):
    """Load SILVA distance matrix from binary HDF5 if available, else gzipped PHYLIP."""
    from skbio import DistanceMatrix

    bin_path = parame_dir / "silva" / "hdf5" / f"{size}.{seed}.bin"
    if bin_path.exists():
        dm = DistanceMatrix.read(str(bin_path), format="binary_dm")
        data = np.ascontiguousarray(dm.data, dtype=dtype)
        return data, dm.ids

    phy_path = parame_dir / "silva" / "pdist" / f"{size}.{seed}.phy.gz"
    dm = DistanceMatrix.read(
        str(phy_path), format="phylip_dm", verify=False, layout="lower", strict=False
    )
    data = np.ascontiguousarray(dm.data, dtype=dtype)
    return data, dm.ids


def bench_one(
    dm: np.ndarray,
    label: str,
    runs: int = 3,
    mode: str = "both",
    parallel: int = 500,
):
    df_med = float("nan")
    sk_med = float("nan")
    topo_str = "-"
    max_dl = float("nan")
    rel_loss_diff = float("nan")
    L_df = float("nan")
    s_mean = kw_s = f_s1 = float("nan")
    s_max = 0

    t_df = l_df = None
    if mode in ("both", "dfree"):
        gc.collect()
        t0 = time.perf_counter()
        t_df, l_df, stats = _bme_dfree(dm, parallel=parallel, return_stats=True)
        dt_first = time.perf_counter() - t0
        s_hist = stats["s_history"]
        ks = np.arange(3, dm.shape[0], dtype=np.float64)
        s_mean = float(s_hist.mean())
        kw_s = float(np.dot(ks, s_hist) / ks.sum())
        f_s1 = float(np.mean(s_hist == 1))
        s_max = int(s_hist.max())
        L_df = float(l_df.sum())

        if runs <= 1:
            df_med = dt_first
        else:
            df_times = []
            for _ in range(runs):
                gc.collect()
                t0 = time.perf_counter()
                _bme_dfree(dm, parallel=parallel)
                df_times.append(time.perf_counter() - t0)
            df_med = float(np.median(df_times))
    rss_df_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)

    if mode in ("both", "skbio"):
        from skbio.tree._me import _bme as skbio_bme

        gc.collect()
        t0 = time.perf_counter()
        t_sk, l_sk = skbio_bme(dm, parallel=parallel)
        dt_first_sk = time.perf_counter() - t0
        if t_df is not None:
            topo_eq = bool(np.array_equal(t_df, t_sk))
            topo_str = "EXACT" if topo_eq else "DIFF"
            max_dl = float(np.max(np.abs(l_df - l_sk))) if topo_eq else float("nan")
            rel_loss_diff = float((l_df.sum() - l_sk.sum()) / l_sk.sum())
        else:
            L_df = float(l_sk.sum())

        if runs <= 1:
            sk_med = dt_first_sk
        else:
            sk_times = []
            for _ in range(runs):
                gc.collect()
                t0 = time.perf_counter()
                skbio_bme(dm, parallel=parallel)
                sk_times.append(time.perf_counter() - t0)
            sk_med = float(np.median(sk_times))

    rss_sk_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    speedup = sk_med / df_med if (mode == "both" and df_med > 0) else float("nan")
    print(
        f"{label:18s} | dfree={df_med:8.4f}s | skbio={sk_med:8.4f}s | "
        f"spd={speedup:5.2f}x | topo={topo_str:5s} | dLmax={max_dl:.2e} | dL/L={rel_loss_diff:+.2e} | "
        f"L={L_df:10.4f} | mean(s)={s_mean:5.2f} | kw_s={kw_s:5.2f} | "
        f"f1={f_s1:.3f} | max(s)={s_max:5d} | RSS_df={rss_df_gb:.2f}GB | RSS_sk={rss_sk_gb:.2f}GB",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--parame-dir", type=Path, default=Path("/mnt/store3/qiyun/parame"))
    p.add_argument("--sizes", type=int, nargs="+", default=[1000, 2000, 5000, 10000])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--dtype", choices=["float64", "float32"], default="float64")
    p.add_argument("--mode", choices=["both", "dfree", "skbio"], default="both")
    p.add_argument("--parallel", type=int, default=500)
    p.add_argument("--shuffle", action="store_true", help="Also benchmark randomly shuffled taxon order")
    args = p.parse_args()

    dtype = np.float64 if args.dtype == "float64" else np.float32
    omp = os.environ.get("OMP_NUM_THREADS", "default")
    print(
        f"=== bmel Delta-Free Exact BME Benchmark "
        f"(OMP_NUM_THREADS={omp}, dtype={args.dtype}, mode={args.mode}) ===",
        flush=True,
    )
    for size in args.sizes:
        t_load = time.perf_counter()
        dm, _ = load_silva_dm(args.parame_dir, size, args.seed, dtype=dtype)
        dt_load = time.perf_counter() - t_load
        print(f"# loaded silva {size}.{args.seed} ({dm.nbytes / 1e9:.2f} GB) in {dt_load:.2f}s", flush=True)
        bench_one(dm, f"silva {size:5d} orig", runs=args.runs, mode=args.mode, parallel=args.parallel)
        if args.shuffle:
            rng = np.random.default_rng(42 + size)
            perm = rng.permutation(size)
            dm_shuf = np.ascontiguousarray(dm[np.ix_(perm, perm)])
            bench_one(dm_shuf, f"silva {size:5d} shuf", runs=args.runs, mode=args.mode, parallel=args.parallel)
            del dm_shuf
        del dm
        gc.collect()


if __name__ == "__main__":
    main()
