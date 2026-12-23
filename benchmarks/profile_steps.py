"""Profile per-step wall time of Delta-Free Exact BME v0.2 on SILVA."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from bmel._c_bme_dfree import (
    bal_ad2_insert_dfree,
    bal_lengths_d2,
    bal_step12_fused,
    get_num_threads,
    insert_taxon,
)

from benchmarks.bench_silva import load_silva_dm


def profile_dfree(dm: np.ndarray, parallel: int = 500, factor: int = 4):
    dm = np.ascontiguousarray(dm)
    dtype = dm.dtype
    m = dm.shape[0]
    N = 2 * m - 3
    threads = get_num_threads()
    if threads <= 1 or not parallel:
        num_threads = 1
        tree_par_th = N + 1
        matvec_par_th = 1 << 60
    else:
        num_threads = threads
        tree_par_th = max(256, max(3, int(parallel)) * 4)
        matvec_par_th = 32768

    tree = np.empty((N, 4), dtype=np.intp)
    tree[:3] = [[1, 2, 0, 0], [0, 1, 0, 2], [0, 2, 0, 1]]
    order = np.empty(N, dtype=np.intp)
    order[:3] = [0, 1, 2]
    sizes = np.empty(N, dtype=np.intp)
    sizes[:3] = [3, 1, 1]
    deeps = np.empty(N, dtype=np.intp)
    deeps[:3] = [0, 1, 1]
    ad2 = np.empty((2, N), dtype=dtype)
    ad2[0, 0] = ad2[1, 0] = 0.0
    ad2[0, 1] = ad2[0, 2] = dm[1, 2]
    ad2[1, 1] = dm[0, 1]
    ad2[1, 2] = dm[0, 2]
    adk = np.empty((2, N), dtype=dtype)
    lens = np.empty(N, dtype=dtype)
    lens[0] = 0.0
    npots = np.ldexp(dtype.type(1.0), -np.arange(m + 2, dtype=np.int32))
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
    clade_starts = np.empty(N, dtype=np.intp)
    clade_ends = np.empty(N, dtype=np.intp)
    clade_voff = np.empty(N, dtype=np.intp)
    chunk_bounds = np.empty(N + 1, dtype=np.intp)
    trunk_idx = np.empty(N, dtype=np.intp)
    trunk_voff = np.empty(N, dtype=np.intp)
    chunk_min_i = np.empty(N, dtype=np.intp)
    chunk_min_len = np.empty(N, dtype=dtype)
    partial_dots = np.empty(max(1, num_threads) * 64, dtype=dtype)

    t12 = t3_ext = t3_int = t4 = 0.0
    n_ext = n_int = 0
    n = 3
    for k in range(3, m):
        ta = time.perf_counter()
        itag = bal_step12_fused(
            n, k, dm, ad2, adk, lens, tree, order, sizes,
            tree_par_th, num_threads, factor,
            clade_starts, clade_ends, clade_voff, chunk_bounds,
            trunk_idx, trunk_voff, chunk_min_i, chunk_min_len,
        )
        tb = time.perf_counter()
        size_tag = sizes[order[itag]]
        s_k = bal_ad2_insert_dfree(
            n, k, itag, dm, ad2, adk, tree, order, sizes, deeps, npots,
            ancs, cuz_starts, cuz_ends, tax_a, w_a, w_b_tax, d_to_a_tax,
            d_a_to_b, d_node, d_anc_u,
            clade_starts, clade_ends, clade_voff, chunk_bounds,
            trunk_idx, trunk_voff, partial_dots,
            tree_par_th, matvec_par_th, num_threads, factor, 0,
        )
        tc = time.perf_counter()
        insert_taxon(k, itag, size_tag, tree, order)
        td = time.perf_counter()
        t12 += tb - ta
        if s_k == 1:
            t3_ext += tc - tb
            n_ext += 1
        else:
            t3_int += tc - tb
            n_int += 1
        t4 += td - tc
        n += 2
    bal_lengths_d2(lens, ad2, tree)
    tot = t12 + t3_ext + t3_int + t4
    print(
        f"n={m} (threads={num_threads}, par_th={tree_par_th}, factor={factor}) total={tot:.4f}s | "
        f"Step1+2={t12:.4f}s ({100*t12/tot:4.1f}%) | "
        f"Step3_ext({n_ext})={t3_ext:.4f}s ({100*t3_ext/tot:4.1f}%) | "
        f"Step3_int({n_int})={t3_int:.4f}s ({100*t3_int/tot:4.1f}%) | "
        f"Step4(ins)={t4:.4f}s ({100*t4/tot:4.1f}%)",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--size", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--parallel", type=int, default=500)
    p.add_argument("--factor", type=int, default=4)
    p.add_argument("--parame-dir", type=Path, default=Path("/mnt/store3/qiyun/parame"))
    args = p.parse_args()
    dm, _ = load_silva_dm(args.parame_dir, args.size, args.seed)
    profile_dfree(dm, parallel=args.parallel, factor=args.factor)


if __name__ == "__main__":
    main()
