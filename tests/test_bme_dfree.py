import numpy as np
import pytest

from bmel._bme_dfree import _bme_dfree


def pauplin_length_from_tree(tree: np.ndarray, dm: np.ndarray) -> float:
    """Compute exact Pauplin balanced tree length L(T) = sum_{i<j} 2^{1-p_{ij}} d_{ij}."""
    N = tree.shape[0]
    m = (N + 3) // 2
    # Build unrooted adjacency list (add taxon 0 as leaf node N attached to root 0)
    adj = {u: [] for u in range(N + 1)}
    adj[0].append(N)
    adj[N].append(0)
    leaf_to_tax = {N: 0}
    for u in range(N):
        left, right = int(tree[u, 0]), int(tree[u, 1])
        if left == 0:
            leaf_to_tax[u] = right
        else:
            adj[u].append(left)
            adj[left].append(u)
            adj[u].append(right)
            adj[right].append(u)

    leaves = list(leaf_to_tax.keys())
    assert len(leaves) == m
    total = 0.0
    for idx_i, src in enumerate(leaves):
        ti = leaf_to_tax[src]
        dist = {src: 0}
        q = [src]
        for u in q:
            du = dist[u]
            for v in adj[u]:
                if v not in dist:
                    dist[v] = du + 1
                    q.append(v)
        for dst in leaves[idx_i + 1 :]:
            tj = leaf_to_tax[dst]
            total += (2.0 ** (1 - dist[dst])) * float(dm[ti, tj])
    return total


def reference_bme_adm(dm: np.ndarray):
    """Exact Desper & Gascuel (2002) BME using full O(n^2) `adm` matrix (reference)."""
    dm = np.ascontiguousarray(dm, dtype=np.float64)
    m = dm.shape[0]
    N = 2 * m - 3
    tree = np.empty((N, 4), dtype=np.intp)
    tree[:3] = [[1, 2, 0, 0], [0, 1, 0, 2], [0, 2, 0, 1]]
    order = np.empty(N, dtype=np.intp)
    order[:3] = [0, 1, 2]
    sizes = np.empty(N, dtype=np.intp)
    sizes[:3] = [3, 1, 1]
    deeps = np.empty(N, dtype=np.intp)
    deeps[:3] = [0, 1, 1]
    adm = np.zeros((N, N), dtype=np.float64)
    adm[0, 1] = adm[1, 0] = dm[0, 1]
    adm[0, 2] = adm[2, 0] = dm[0, 2]
    adm[1, 2] = adm[2, 1] = dm[1, 2]
    adk = np.zeros((2, N), dtype=np.float64)
    lens = np.zeros(N, dtype=np.float64)
    npots = np.ldexp(1.0, -np.arange(m + 2))

    n = 3
    for k in range(3, m):
        # Step 1
        for i in range(n - 1, -1, -1):
            u = order[i]
            lft, rgt = tree[u, 0], tree[u, 1]
            adk[0, u] = dm[k, rgt] if lft == 0 else 0.5 * (adk[0, lft] + adk[0, rgt])
        adk[1, 0] = dm[k, 0]
        for i in range(1, n):
            u = order[i]
            adk[1, u] = 0.5 * (adk[1, tree[u, 2]] + adk[0, tree[u, 3]])

        # Step 2
        lens[0] = 0.0
        min_len, min_i = 0.0, 0
        for i in range(1, n):
            u = order[i]
            p = tree[u, 2]
            s = tree[u, 3]
            l_p, r_p = tree[p, 0], tree[p, 1]
            L = lens[p] + (adm[p, s] + adk[0, u] - adm[l_p, r_p] - adk[1, p])
            lens[u] = L
            if L < min_len:
                min_len, min_i = L, i

        # Step 3 (exact full adm update)
        itag = min_i
        tag = order[itag]
        lnk, kay = n, n + 1
        size = sizes[tag]
        deep = deeps[tag]
        sizes[kay] = 1
        diffs = np.zeros(n, dtype=np.float64)

        if itag == 0:
            sizes[0] = n + 2
            sizes[lnk] = n
            deeps[lnk] = deeps[kay] = 1
            adm[0, kay] = adm[kay, 0] = adk[1, 0]
            adm[lnk, kay] = adm[kay, lnk] = adk[0, 0]
            adm[0, lnk] = adm[lnk, 0] = 0.5 * (adm[0, tree[0, 0]] + adm[0, tree[0, 1]])
            for i in range(n - 1, 0, -1):
                a = order[i]
                diff = adk[0, a]
                cell = adm[0, a]
                adm[a, kay] = adm[kay, a] = diff
                adm[lnk, a] = adm[a, lnk] = 0.5 * (diff + cell)
                diffs[i] = diff - cell
                deeps[a] += 1
                npot = npots[deeps[a]]
                for j in range(i + 1, i + sizes[a]):
                    b = order[j]
                    adm[a, b] = adm[b, a] = adm[a, b] + npot * diffs[j]
        else:
            par, sib = tree[tag, 2], tree[tag, 3]
            sizes[lnk] = size + 2
            deeps[lnk] = deep
            deeps[tag] = deeps[kay] = deep + 1
            adm[lnk, kay] = adm[kay, lnk] = adk[1, tag]
            adm[lnk, tag] = adm[tag, lnk] = 0.5 * (adm[tag, sib] + adm[par, tag])
            adm[tag, kay] = adm[kay, tag] = adk[0, tag]
            for i in range(itag + size - 1, itag, -1):
                a = order[i]
                diff = adk[0, a]
                cell = adm[tag, a]
                adm[a, kay] = adm[kay, a] = diff
                adm[lnk, a] = adm[a, lnk] = cell
                adm[tag, a] = adm[a, tag] = 0.5 * (diff + cell)
                diffs[i] = diff - cell
                deeps[a] += 1
                npot = npots[deeps[a] - deep]
                for j in range(i + 1, i + sizes[a]):
                    b = order[j]
                    adm[a, b] = adm[b, a] = adm[a, b] + npot * diffs[j]

            ancs = []
            lvl = 0
            deg = 2 - deep
            icur = itag
            s_cur = size
            while icur:
                cur = order[icur]
                anc = tree[cur, 2]
                ancs.append(anc)
                diff = adk[1, anc]
                cell = adm[anc, tag]
                adm[anc, kay] = adm[kay, anc] = diff
                adm[anc, lnk] = adm[lnk, anc] = 0.5 * (diff + cell)
                d_anc = diff - cell
                for j in range(lvl):
                    adm[anc, ancs[j]] = adm[ancs[j], anc] = adm[anc, ancs[j]] + npots[j + 2] * d_anc
                if tree[anc, 0] == cur:
                    ianc = icur - 1
                    icuz = icur + s_cur
                    s_cuz = sizes[order[icuz]]
                else:
                    s_cuz = sizes[tree[anc, 0]]
                    ianc = icur - s_cuz - 1
                    icuz = ianc + 1
                for i in range(icuz + s_cuz - 1, icuz - 1, -1):
                    a = order[i]
                    diff = adk[0, a]
                    cell = adm[a, tag]
                    adm[a, kay] = adm[kay, a] = diff
                    adm[a, lnk] = adm[lnk, a] = 0.5 * (diff + cell)
                    diffs[i] = d_a = diff - cell
                    for j in range(lvl):
                        adm[a, ancs[j]] = adm[ancs[j], a] = adm[a, ancs[j]] + npots[j + 2] * d_a
                    npot = npots[deeps[a] + deg]
                    for j in range(i + 1, i + sizes[a]):
                        b = order[j]
                        adm[a, b] = adm[b, a] = adm[a, b] + npot * diffs[j]
                icur = ianc
                s_cur = sizes[anc]
                sizes[anc] += 2
                lvl += 1
                deg += 2

        # Step 4
        iaft = itag + size
        if tag == 0:
            lft, rgt = tree[0, 0], tree[0, 1]
            tree[lft, 2] = tree[rgt, 2] = lnk
            tree[0, 0], tree[0, 1] = lnk, kay
            tree[lnk] = [lft, rgt, 0, kay]
            tree[kay] = [0, k, 0, lnk]
            order[2 : n + 1] = order[1:n]
            order[1] = lnk
            order[n + 1] = kay
        else:
            par, sib = tree[tag, 2], tree[tag, 3]
            side = 1 if tree[par, 0] != tag else 0
            tree[par, side] = lnk
            tree[sib, 3] = lnk
            tree[tag, 2], tree[tag, 3] = lnk, kay
            tree[lnk] = [tag, kay, par, sib]
            tree[kay] = [0, k, lnk, tag]
            order[iaft + 2 : n + 2] = order[iaft:n]
            order[iaft + 1] = kay
            order[itag + 1 : iaft + 1] = order[itag:iaft]
            order[itag] = lnk
        n += 2

    # Balanced branch lengths from adm
    for node in range(1, N):
        lft, p, s = tree[node, 0], tree[node, 2], tree[node, 3]
        if lft == 0:
            lens[node] = 0.5 * (adm[p, node] + adm[s, node] - adm[p, s])
        else:
            rgt = tree[node, 1]
            lens[node] = 0.25 * (
                adm[p, lft] + adm[s, rgt] + adm[p, rgt] + adm[s, lft]
            ) - 0.5 * (adm[p, s] + adm[lft, rgt])
    lft, rgt = tree[0, 0], tree[0, 1]
    lens[0] = 0.5 * (adm[0, lft] + adm[0, rgt] - adm[lft, rgt])
    return tree, lens


def sim_yule_dm(m: int, seed: int, noise_sd: float = 0.01) -> np.ndarray:
    rng = np.random.default_rng(seed)
    adj = {0: [1], 1: [0]}
    leaves = [0, 1]
    nxt = 2
    elen = {(0, 1): float(rng.exponential(0.05))}
    for _ in range(m - 2):
        idx = int(rng.integers(0, len(leaves)))
        u = leaves[idx]
        p = adj[u][0]
        w, v = nxt, nxt + 1
        nxt += 2
        old = elen.pop((min(u, p), max(u, p)))
        adj[p].remove(u)
        adj[p].append(w)
        adj[u] = [w]
        adj[v] = [w]
        adj[w] = [p, u, v]
        elen[(min(p, w), max(p, w))] = old * float(rng.uniform(0.2, 0.8))
        elen[(min(w, u), max(w, u))] = float(rng.exponential(0.05))
        elen[(min(w, v), max(w, v))] = float(rng.exponential(0.05))
        leaves.append(v)

    dm = np.zeros((m, m), dtype=np.float64)
    for i, src in enumerate(leaves):
        dist = {src: 0.0}
        q = [src]
        for u in q:
            for v in adj[u]:
                if v not in dist:
                    dist[v] = dist[u] + elen[(min(u, v), max(u, v))]
                    q.append(v)
        for j, dst in enumerate(leaves):
            dm[i, j] = dist[dst]

    if noise_sd > 0:
        noise = rng.normal(0.0, noise_sd, size=(m, m))
        noise = 0.5 * (noise + noise.T)
        dm = np.maximum(1e-4, dm + noise)
        np.fill_diagonal(dm, 0.0)
    perm = rng.permutation(m)
    return np.ascontiguousarray(dm[np.ix_(perm, perm)])


def sim_comb_dm(m: int, seed: int = 0) -> np.ndarray:
    """Create a skewed comb-like additive tree distance matrix."""
    rng = np.random.default_rng(seed)
    # Spine of m-2 internal nodes; leaf i attached at spine position i
    pos = np.cumsum(rng.uniform(0.05, 0.15, size=m))
    pendant = rng.uniform(0.01, 0.05, size=m)
    dm = np.abs(pos[:, None] - pos[None, :]) + pendant[:, None] + pendant[None, :]
    np.fill_diagonal(dm, 0.0)
    return np.ascontiguousarray(dm)


@pytest.mark.parametrize("m", [3, 4, 5, 6, 12, 30, 80])
def test_exact_match_random_nonmetric(m):
    rng = np.random.default_rng(1000 + m)
    for trial in range(5):
        X = rng.uniform(0.05, 1.0, size=(m, m))
        dm = np.ascontiguousarray(0.5 * (X + X.T))
        np.fill_diagonal(dm, 0.0)

        t_ref, l_ref = reference_bme_adm(dm)
        t_new, l_new = _bme_dfree(dm, parallel=False)

        np.testing.assert_array_equal(t_new, t_ref)
        np.testing.assert_allclose(l_new, l_ref, rtol=1e-12, atol=1e-12)
        assert abs(float(l_new.sum()) - pauplin_length_from_tree(t_new, dm)) < 1e-11


@pytest.mark.parametrize("m", [20, 60, 150])
def test_exact_match_noisy_yule_and_stats(m):
    dm = sim_yule_dm(m, seed=m)
    t_ref, l_ref = reference_bme_adm(dm)
    t_new, l_new, stats = _bme_dfree(dm, parallel=False, return_stats=True)

    np.testing.assert_array_equal(t_new, t_ref)
    np.testing.assert_allclose(l_new, l_ref, rtol=1e-12, atol=1e-12)
    assert abs(float(l_new.sum()) - pauplin_length_from_tree(t_new, dm)) < 1e-10
    assert np.mean(stats["s_history"]) < 3.5


def test_exact_match_comb_tree():
    """Stress-test extreme worst-case unbalanced (comb) trees, including m_low > m_up."""
    dm = sim_comb_dm(60, seed=123)
    t_ref, l_ref = reference_bme_adm(dm)
    t_new, l_new = _bme_dfree(dm, parallel=False)

    np.testing.assert_array_equal(t_new, t_ref)
    np.testing.assert_allclose(l_new, l_ref, rtol=1e-12, atol=1e-12)
    assert abs(float(l_new.sum()) - pauplin_length_from_tree(t_new, dm)) < 1e-10


def test_exact_match_comb_tree_shuffled():
    dm = sim_comb_dm(60, seed=456)
    rng = np.random.default_rng(7)
    perm = rng.permutation(60)
    dm = np.ascontiguousarray(dm[np.ix_(perm, perm)])
    t_ref, l_ref = reference_bme_adm(dm)
    t_new, l_new = _bme_dfree(dm, parallel=False)

    np.testing.assert_array_equal(t_new, t_ref)
    np.testing.assert_allclose(l_new, l_ref, rtol=1e-12, atol=1e-12)


def test_parallel_matches_serial():
    dm = sim_yule_dm(250, seed=99)
    t_ser, l_ser = _bme_dfree(dm, parallel=False)
    # Force parallel Step 1+2 and Step 3 on small tree
    t_par, l_par = _bme_dfree(dm, parallel=True)

    np.testing.assert_array_equal(t_par, t_ser)
    np.testing.assert_allclose(l_par, l_ser, rtol=1e-12, atol=1e-12)


def test_parallel_matches_serial_large_yule():
    dm = sim_yule_dm(600, seed=101)
    t_ser, l_ser = _bme_dfree(dm, parallel=False)
    t_par, l_par = _bme_dfree(dm, parallel=True)

    np.testing.assert_array_equal(t_par, t_ser)
    np.testing.assert_allclose(l_par, l_ser, rtol=1e-12, atol=1e-12)


def test_parallel_matches_serial_comb():
    """Stress-test parallel chunking on extreme comb trees (ordered & shuffled)."""
    dm = sim_comb_dm(180, seed=321)
    t_ser, l_ser = _bme_dfree(dm, parallel=False)
    t_par, l_par = _bme_dfree(dm, parallel=True)
    np.testing.assert_array_equal(t_par, t_ser)
    np.testing.assert_allclose(l_par, l_ser, rtol=1e-12, atol=1e-12)

    rng = np.random.default_rng(19)
    perm = rng.permutation(180)
    dm_s = np.ascontiguousarray(dm[np.ix_(perm, perm)])
    t_ser_s, l_ser_s = _bme_dfree(dm_s, parallel=False)
    t_par_s, l_par_s = _bme_dfree(dm_s, parallel=True)
    np.testing.assert_array_equal(t_par_s, t_ser_s)
    np.testing.assert_allclose(l_par_s, l_ser_s, rtol=1e-12, atol=1e-12)


def test_float32_support():
    dm64 = sim_yule_dm(80, seed=55)
    dm32 = dm64.astype(np.float32)
    t32, l32 = _bme_dfree(dm32, parallel=False)
    t32p, l32p = _bme_dfree(dm32, parallel=True)
    assert l32.dtype == np.float32
    np.testing.assert_array_equal(t32p, t32)
    np.testing.assert_allclose(l32p, l32, rtol=1e-5, atol=1e-5)
    L_pauplin = pauplin_length_from_tree(t32, dm64)
    assert abs(float(l32.sum()) - L_pauplin) / L_pauplin < 1e-5
