Algorithms & Design
===================

``bmel`` implements the **Balanced Minimum Evolution (BME)** framework of
Pauplin (2000), Desper & Gascuel (2002), and Hordijk & Gascuel (2005) without
allocating the quadratic :math:`O(n^2)` average subtree-distance matrix
:math:`\Delta` (``adm``).

1. Balanced Minimum Evolution Objective
---------------------------------------

For an unrooted strictly bifurcating tree :math:`T` on :math:`n` taxa and
pairwise distance matrix :math:`D`, Pauplin's formula gives the exact balanced
tree length:

.. math::

   L(T) = \sum_{i < j} 2^{1 - \tau_{ij}}\, D_{ij}

where :math:`\tau_{ij}` is the topological path length (number of edges)
between leaves :math:`i` and :math:`j`. Under BME, the average distance between
any two disjoint subtrees :math:`A` and :math:`B` obeys the dyadic recurrence:

.. math::

   \delta(A, B_1 \cup B_2) = \tfrac{1}{2}\bigl(\delta(A, B_1) + \delta(A, B_2)\bigr).

2. Exact :math:`\Delta`-Free BME (``bme``)
------------------------------------------

During stepwise taxon addition, inserting taxon :math:`k` on edge :math:`e`
only requires the vector of average distances from the new taxon :math:`k` to
every existing subtree :math:`u`, denoted :math:`\mathbf{a}_k[u]`, plus the
distant-2 subtree distances ``ad2`` (2 floats per node).

Instead of storing all :math:`O(n^2)` pairwise subtree distances :math:`\Delta`
to update :math:`\mathbf{a}_k` incrementally across insertions, ``bmel``
computes :math:`\mathbf{a}_k` directly from row :math:`k` of :math:`D` via:

1. A bottom-up pass for downward subtrees :math:`\mathbf{a}^{\downarrow}_k[u]`.
2. A top-down pass for upward complement subtrees
   :math:`\mathbf{a}^{\uparrow}_k[u]`.

Because every node update is exact, the resulting tree and balanced branch
lengths are **mathematically identical** to Desper & Gascuel (2002) and FastME
while reducing working RAM from :math:`O(n^2)` to strictly :math:`O(n)` and
achieving :math:`O(n^2)` average-case runtime on balanced/Yule trees. Passing
``backbone`` initializes ``ad2`` on an existing :math:`B`-taxon tree and grows
the remaining taxa sequentially with the same exact engine.

3. Single-Pass Radius-:math:`R` Sparse :math:`\Delta_R` BME (``bme(..., radius=R)``)
------------------------------------------------------------------------------------

When pairwise distances are expensive to recompute (e.g., wide alignments with
thousands of sites) or arrive sequentially from a compressed PHYLIP file,
exact :math:`\Delta`-free BME evaluates each distance multiple times or needs
random row access.

Radius-:math:`R` BME caches only subtree pairs within topological distance
:math:`\le R` in a compact flat open-addressing hash table
(:math:`O(C_R n)` memory), evaluating every pairwise distance **strictly once**
in a single streaming pass over rows :math:`k = 0, \dots, n - 1`. Distant
contributions beyond radius :math:`R` decay exponentially as :math:`2^{-R}`
(at :math:`R = 10`, :math:`2^{-10} < 10^{-3}`). On real datasets, following
Radius-10 BME with NNI and SPR recovers trees within ~0.002–0.004 nRF of the
fully exact pipeline—often with equal or shorter total tree length.

4. Exact :math:`\Delta`-Free Balanced NNI (``nni``)
---------------------------------------------------

Every NNI swap across an internal edge :math:`(u, v)` depends strictly on
distances among the four incident subtrees :math:`(A, B, C, D)`—which are at
topological distance 2 or 3 from each other. ``bmel`` maintains only:

- ``ad2`` (distant-2 subtree pairs, :math:`2N` floats), and
- ``ad3`` (distant-3 subtree pairs, :math:`4N` floats),

requiring strictly :math:`O(n)` working memory (~50 MB at :math:`n = 20{,}000`)
instead of an :math:`O(n^2)` ``adm`` matrix.

5. Heavy-Light Exact & Radius-:math:`r` Balanced SPR (``spr``)
--------------------------------------------------------------

FastME 2.0 and ``scikit-bio`` store the full :math:`(2n - 3) \times (2n - 3)`
subtree average-distance matrix ``adm`` to evaluate all :math:`O(n^2)`
candidate SPR moves. ``bmel`` replaces ``adm`` with a two-pass **Heavy-Light**
algorithm requiring strictly :math:`O(n \log n)` working RAM and :math:`O(n^2)`
time per round:

1. **Pass 1 (Sethi-Ullman Bottom-Up):** Traverses the heavy child first so only
   :math:`\le \lceil \log_2 n \rceil` subtree distance vectors are live on the
   stack at any instant.
2. **Pass 2 (Preorder Top-Down + Exact Disjoint-Pair Matvec):** Streams upward
   complement distances ``row_up`` using a bounded-clade partition capped at
   :math:`O(T)` clades, guaranteeing :math:`O((T + \log n)\,n)` memory even on
   adversarial comb trees.

Setting ``max_dist=r`` (e.g., ``8`` or ``10``) restricts regraft evaluation to
topological distance :math:`\le r` (Hordijk & Gascuel 2005, §6).

6. Exact Steepest Descent vs. Simultaneous Batch Mode (``batch``)
-----------------------------------------------------------------

- ``batch=False`` **(default, exact):** Applies the single globally best
  improving NNI/SPR move per round, matching FastME 2.0 and Desper & Gascuel
  (2002) / Hordijk & Gascuel (2005) mathematically.
- ``batch=True`` **(accelerated):** Greedily selects and applies all mutually
  non-overlapping improving moves in a single round (extending Guindon &
  Gascuel 2003), protected by a strict ``float64`` total tree-length rollback
  guard with single-move fallback. This guarantees monotonic decrease in
  :math:`L(T)` while reducing large-tree SPR convergence from thousands of
  rounds to ~10–40 rounds.

7. Exact Fixed-Backbone BME Placement (``place``)
-------------------------------------------------

Under BME, phylogenetic placement onto a fixed :math:`B`-taxon backbone tree is
identical to Step 1 + Step 2 of :math:`\Delta`-free taxon addition—without
modifying the backbone. Given exact backbone ``ad2`` (computed once in
:math:`O(B^2)` time and :math:`O(B)` memory), each query :math:`q` evaluates
all :math:`2B - 3` candidate edges in :math:`O(B)` time via one bottom-up
``adkl`` pass and one fused top-down ``adku`` + length-change pass, yielding:

- optimal attachment edge :math:`e^*`,
- exact Pauplin tree-length increase :math:`\Delta L(q, e^*)`,
- exact pendant length :math:`p = \tfrac{1}{2}\bigl(\delta(q, e^L) + \delta(q, e^U) - \delta(e^L, e^U)\bigr)`, and
- exact distal length along edge :math:`e^*`.

Results export natively to ``.jplace`` v3 JSON (Matsen et al. 2012) or graft
directly into a binary :class:`~bmel.Tree` in :math:`O(B + Q)` time.

.. note::

   **Grafted branch lengths:** every query's optimal edge and tree-length increase
   :math:`\Delta L` are exact for the fixed backbone. Grafted branch lengths match
   a global Pauplin pass exactly when at most one query lands on each backbone
   edge; when several queries share an edge on non-additive data, backbone edges
   keep their backbone lengths and each split edge uses the locally computed
   distal/pendant segments (the same convention as :func:`bmel.dnc`).

8. Exact BME Tree-Fusing (``fuse`` & ``starts``)
------------------------------------------------

Because greedy stepwise BME depends on taxon addition order, ``bmel`` adapts
Goloboff (1999) **Tree-Fusing** to BME. For any shared clade :math:`A` rooted
at node :math:`a` (with left child :math:`L`) inside a binary tree
:math:`T = A \cup R`, all outgroup ``ad2u`` terms telescope out of the sum of
internal branch lengths, giving the exact :math:`O(n)` internal Pauplin length:

.. math::

   L_{\text{int}}(A) \equiv \sum_{i < j \in A} 2^{1 - \tau_{ij}(A)}\, D_{ij}
   = \sum_{v \in A \setminus \{a\}} l_T(v) - \tfrac{1}{2}\,\text{ad2l}_T[L].

``bmel.fuse`` indexes clades across all candidate trees via deterministic
128-bit XOR split hashing, screens donor clades with strictly lower
:math:`L_{\text{int}}`, splices maximal disjoint improving sets into the best
tree, and validates every round with an exact ``float64`` total tree-length
evaluation so that :math:`L(T_{\text{fused}}) \le \min_k L(T_k)` is strictly
guaranteed.

9. Virtual-Anchor Divide-and-Conquer BME (``dnc``)
--------------------------------------------------

To scale beyond :math:`O(n^2)` to millions of taxa (compare APPLES-2 / uDance,
Balaban et al. 2022, 2024; DIPPER, Walia et al. 2026), :func:`bmel.dnc`
recursively partitions the dataset using exact BME placement:

1. Build (or accept) a backbone tree on :math:`B \le \text{max\_size}` taxa
   (optionally refined with ``nni`` or ``spr``). When no backbone is supplied
   and ``starts=0``, ``dnc`` selects the :math:`B` backbone taxa at every
   recursion level using deterministic evenly-spaced integer striding
   ``(i * (m - 1)) // (B - 1)`` (pinning virtual anchors ``V, U`` at deeper
   levels)—requiring zero RNG while remaining phylum-stratified even on
   taxonomically sorted alignments.
2. Place all remaining :math:`Q = N - B` taxa onto backbone edges in
   :math:`O(Q \cdot B)` time, clustering queries by attachment edge :math:`e`.
3. For each non-empty cluster :math:`C_e`, augment :math:`C_e` with two
   **virtual anchor taxa** :math:`V = e^U` (index ``0``) and :math:`U = e^L`
   (index ``1``), whose exact balanced distances
   :math:`\delta(U, V)`, :math:`\delta(q, V)`, and :math:`\delta(q, U)` are
   already known from Step 2 at zero extra cost.
4. Recursively reconstruct the local tree :math:`T_{\text{loc}}` on
   :math:`\{V, U\} \cup C_e` (natively rooted at :math:`V`), subtract the exact
   backbone subtree radii :math:`r_U = \tfrac{1}{2}\text{ad2l}_B[\text{left}(e)]`
   and :math:`r_V = \tfrac{1}{2}\text{ad2u}_B[\text{sib}(e)]` from the two
   anchor edges, and splice :math:`T_{\text{loc}}` onto edge :math:`e`.

This eliminates general unrooted tree merging, runs in :math:`O(N \log N)` time
and strictly :math:`O(N)` memory, and recovers **both topology and branch
lengths 100% exactly on additive trees** across arbitrary recursion depths.

.. note::

   **Branch lengths on non-additive data:** To preserve strict
   :math:`O(N \log N)` scaling, single-start ``dnc`` returns the spliced,
   radial-corrected local branch lengths rather than running a post-hoc
   :math:`O(N^2)` global balanced-length pass over all :math:`N` taxa. On
   noisy (non-additive) matrices these lengths are fast local approximations
   (exact global Pauplin lengths are computed when ``fuse=True`` is enabled,
   which incurs :math:`O(N^2)` global scoring, or via an optional future
   global length-recomputation pass).

10. Bit-Packed Matrix-Free Sequence Distances
---------------------------------------------

:class:`bmel.LazyDistanceMatrix` encodes sequence alignments into compact
arrays once upon loading:

- **DNA / RNA (3-bit bit-planes):** Stores 64 sites per ``uint64`` word across
  3 bit-planes (``valid``, ``purine/pyrimidine``, ``A/G vs C/T``). Transitions,
  transversions, and valid overlaps reduce to branchless bitwise operations and
  hardware ``popcount`` across 64 sites simultaneously.
- **Proteins (1-byte canonical encoding):** Maps the 20 canonical amino acids
  to ``1..20`` and gaps/ambiguous residues to ``0``, running OpenMP-parallel
  row kernels for ``pdist``, ``jc20``, and ``hamming``.

Undefined or saturated evolutionary distances return ``NaN`` by default,
matching ``scikit-bio``. Pass ``max_dist`` to clamp saturated values (common
literature defaults: ``1.0`` for ``pdist``, ``5.0`` for DNA models and ``20.0``
for protein models as in FastME 2.0, or ``3.0`` as in FastTree 2; see Lacey &
Chang 2006).

.. tip::

   **Wide alignments at moderate :math:`n`:** For wide alignments (such as
   concatenated protein MSAs with :math:`> 5{,}000` sites) at moderate taxa
   counts (:math:`n \le 20{,}000`, where :math:`8n^2 \le 3.2\,\text{GiB}`),
   calling ``dm = (ldm.to_dense(threads=...), ldm.ids)`` once before
   multi-round :func:`bmel.nni` and :func:`bmel.spr` avoids recomputing
   sequence distances across dozens of refinement rounds and typically speeds
   up refinement by 50–100×. At larger :math:`n`, keep ``ldm`` matrix-free to
   stay in :math:`O(n)` working RAM.

11. Future Extensions: Alternating & Virtual-Anchor TBR
-------------------------------------------------------

Classical Tree Bisection and Reconnection (TBR) bisects an edge :math:`e` into
two unrooted trees :math:`T_1, T_2` and reconnects an edge :math:`e_1 \in T_1`
to an edge :math:`e_2 \in T_2`. Naively searching all :math:`O(n^3)` triples
:math:`(e, e_1, e_2)` is computationally prohibitive, and prior empirical
studies on small-to-medium datasets reported diminishing returns of TBR over
NNI + SPR on smooth likelihood landscapes (Whelan & Money 2010; Money & Whelan
2012). Consequently, ``bmel`` focuses on NNI and SPR for its core tree-search
pipeline.

However, the :math:`\Delta`-free BME algebra developed in ``bmel`` reveals two
asymptotically faster TBR formulations documented here for future investigation
at ultra-large scale (:math:`n \ge 10^5` taxa):

- **Alternating Coordinate-Descent TBR (:math:`O(n^2)` per round, :math:`O(n)` RAM):**
  When bisecting edge :math:`e` into :math:`(T_1, T_2)`, temporarily fixing a
  reconnection edge :math:`e_2 \in T_2` collapses :math:`T_2` into a single
  virtual taxon :math:`v(e_2)`, reducing the optimal choice of
  :math:`e_1^* \in T_1` to an exact :math:`O(|T_1|)` single-pass BME placement
  (identical to :func:`bmel.place`). Next, fixing :math:`e_1^* \in T_1`
  collapses :math:`T_1` into a single virtual taxon :math:`v(e_1^*)`, finding
  the optimal :math:`e_2^* \in T_2` in :math:`O(|T_2|)` time—and repeating
  until fixed point (typically 2–3 passes). Because each half-step strictly
  minimizes the exact Pauplin objective :math:`L(T_1 \oplus_{e_1, e_2} T_2)`,
  this reduces TBR from :math:`O(n^3)` to :math:`O(n^2)` per round (matching
  SPR!) while strictly dominating SPR (every SPR move is reached on the very
  first half-step).
- **Virtual-Anchor Exact TBR Merging:** The same virtual-taxon collapse
  generalizes directly to merging two arbitrary unrooted subtrees
  :math:`(T_1, T_2)` in :math:`O(|T_1| \cdot |T_2|)` exact time (or
  :math:`O(|T_1| + |T_2|)` per alternating pass once cross-tree distances are
  evaluated), offering a clean foundation for future large-scale TBR and
  supertree-merging studies.
