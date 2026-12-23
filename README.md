# bmel

**Linear-space Balanced Minimum Evolution (BME) phylogenetics.**

`bmel` is a standalone, high-performance Python/Cython library and Linux
command-line tool for large-scale distance-based phylogenetic tree
reconstruction, refinement, phylogenetic placement, tree fusing, and recursive
divide-and-conquer under the **Balanced Minimum Evolution (BME)** criterion
(Pauplin 2000; Desper & Gascuel 2002).

Classical BME implementations (FastME 2.0, `scikit-bio`) materialize an
$O(n^2)$ average subtree-distance matrix ($\Delta$ / `adm`), requiring
**~38 GB** of extra RAM at $n = 20{,}000$ taxa (FastME) or **~9.2 GB**
(`scikit-bio`), and cannot operate directly on sequence alignments without first
materializing a full $n \times n$ pairwise distance matrix. `bmel` eliminates
both bottlenecks and unifies six core phylogenetic operations:

- **$\Delta$-Free Exact & Radius-$R$ BME** (`bme`) — $O(n)$ working memory,
  100% exact equivalence to Desper & Gascuel (2002); optional single-pass
  streaming Radius-$R$ heuristic (`radius=R`), sequential growth from a
  `backbone` tree, and multi-start random taxon orderings (`starts=k, fuse=True`).
- **$\Delta$-Free Exact Balanced NNI** (`nni`) — $O(n)$ working memory
  (~50 MB above `dm` at $n = 20{,}000$), supporting exact steepest descent
  (`batch=False`) and simultaneous disjoint rounds (`batch=True`).
- **Heavy-Light Exact & Radius-$r$ Balanced SPR** (`spr`) — $O(n \log n)$
  working memory (~160 MB above `dm` at $n = 20{,}000$) and $O(n^2)$ time per
  round, matching FastME 2.0 / Hordijk & Gascuel (2005) exactly in `batch=False`
  mode, with optional regraft radius cap (`max_dist=r`) and `batch=True`.
- **Exact Fixed-Backbone BME Placement** (`place`) — $O(Q \cdot B)$ time and
  $O(B)$ RAM exact placement onto a reference backbone tree, exporting standard
  `.jplace` v3 JSON (Matsen et al. 2012) or directly grafting (`pl.graft()`).
  Each query is placed exactly (optimal edge, exact $\Delta L$); grafted branch
  lengths are exact for a single query per edge and locally spliced (so not
  globally re-balanced) when several queries share an edge on non-additive data.
- **Exact BME Tree-Fusing** (`fuse`) — adapts Goloboff (1999) tree fusing to
  BME via 128-bit XOR clade hashing, exact $O(n)$ Pauplin internal-clade
  scoring, and strict `float64` verification ($L_{\text{fused}} \le \min_k L_k$).
- **Virtual-Anchor Divide-and-Conquer BME** (`dnc`) — $O(N \log N)$ time and
  $O(N)$ memory recursive divide-and-conquer using exact placement and virtual
  anchor pairs $(e^U, e^L)$ with exact radial-corrected branch lengths (100%
  exact topology and branch-length recovery on additive trees).
- **Matrix-Free Sequence Distances** (`LazyDistanceMatrix`, `align_dists`) —
  bit-packed 3-bit DNA/RNA bit-planes and byte-packed protein arrays with
  OpenMP-parallel row computation directly from FASTA or PHYLIP alignments
  (plain, `.gz`, `.xz`, `.bz2`), plus feature/embedding matrices.
- **Zero hard dependencies beyond NumPy** — native Newick, `.jplace`, PHYLIP
  distance matrix, FASTA, and PHYLIP alignment I/O, with seamless optional
  interoperability with `scikit-bio`.

---

## Which Tool Should I Use?

| Your Goal | Python Function | CLI Flag |
|---|---|---|
| Build an exact BME tree (up to ~100k taxa) | `bmel.bme(dm)` | `bmel -i FILE -o out.nwk` |
| Fast single-pass tree from a wide MSA or huge `.phy.gz` | `bmel.bme(dm, radius=10)` | `--radius 10` |
| Polish a tree with NNI or SPR search | `bmel.nni(tree, dm)` / `bmel.spr(tree, dm)` | `--nni` / `--spr --batch` |
| Reduce taxon-order sensitivity across multiple starts | `bmel.bme(dm, starts=5, fuse=True)` / `bmel.fuse(trees, dm)` | `--starts 5 --fuse` / `--fuse-trees` |
| Place new taxa onto a fixed backbone tree | `bmel.place(backbone, dm)` | `-b bb.nwk --place` (`--graft` for Newick) |
| Scale to 100k–millions of taxa in $O(N \log N)$ time | `bmel.dnc(dm, max_size=10000, nni=True)` | `--divide 10000 --nni --batch` |

## Algorithms at a Glance

| Algorithm | Entry Point / CLI Flag | Working RAM (above input) | Exactness / Complexity |
|---|---|---|---|
| **Exact $\Delta$-Free BME** | `bme(dm)` | $O(n)$ | **Exact** (Desper & Gascuel 2002); $O(n^2)$ avg. time |
| **Radius-$R$ Sparse $\Delta_R$ BME** | `bme(dm, radius=10)` / `--radius 10` | $O(C_R n)$ | Single-pass heuristic (1 dist eval/pair) |
| **Exact $\Delta$-Free BNNI** | `nni(tree, dm)` / `--nni` | $O(n)$ | **Exact** steepest descent (`batch=False`) or disjoint rounds (`batch=True`) |
| **Heavy-Light BSPR** | `spr(tree, dm)` / `--spr` | $O(n \log n)$ | **Exact** unbounded (`max_dist=None`) or Radius-$r$ (`max_dist=8`); $O(n^2)$/round |
| **Exact BME Placement** | `place(tree, dm)` / `--backbone ... --place` | $O(B)$ | **Exact** fixed-backbone BME; `.jplace` v3 + `.graft()`; $O(QB)$ time |
| **Exact BME Tree-Fusing** | `fuse(trees, dm)` / `--starts K --fuse` | $O(n)$ | Strict $L_{\text{fused}} \le \min_k L_k$ guarantee |
| **Virtual-Anchor DnC BME** | `dnc(dm, max_size=10000)` / `--divide 10000` | $O(N)$ | $O(N \log N)$ time; exact topology & branch lengths on additive trees |

---

## Installation

### Requirements

- Python $\ge 3.11$
- NumPy $\ge 2.0$
- Cython $\ge 3.1$ and a C compiler with OpenMP support (GCC / Clang) to build
  the compiled extensions

> **OpenMP note:** if the compiler probe fails (notably Apple Clang without
> `libomp`, or MSVC without `/openmp`), the build still succeeds but all kernels
> run single-threaded. Verify with
> `python -c "from bmel._c_bme_dfree import get_num_threads; print(get_num_threads())"`.
> On macOS, install a GCC with OpenMP (e.g. Homebrew `gcc`) and build with
> `CC=$(brew --prefix gcc)/bin/gcc-16 pip install --no-build-isolation -e .`.

### Install from source

```bash
git clone git@github.com:qiyunzhu/bmel.git
cd bmel
pip install --no-build-isolation -e .
```

To enable native CPU SIMD auto-vectorization (AVX2 / AVX-512) on the target
machine:

```bash
BMEL_NATIVE=1 pip install --no-build-isolation -e .
```

Optional extras:

```bash
pip install -e ".[skbio]"   # optional scikit-bio DistanceMatrix / TreeNode interop
pip install -e ".[docs]"    # Sphinx documentation build
pip install -e ".[dev]"     # pytest + ruff
```

---

## Command-Line Interface (`bmel`)

Installing `bmel` registers the `bmel` console command (also runnable via
`python -m bmel`). Input formats (FASTA alignment, PHYLIP alignment, or PHYLIP
distance matrix; plain or `.gz`/`.xz`/`.bz2`) are auto-detected from the file
header.

### Common Workflows

**1. Exact BME tree from a PHYLIP distance matrix:**

```bash
bmel -i distances.phy.gz -o tree.nwk -v
```

**2. Fast end-to-end alignment-to-tree pipeline (DNA/RNA FASTA or PHYLIP alignment):**

```bash
# Exact Delta-Free BME + NNI + batch SPR (JC69, clamp saturated pairs at 5.0)
bmel -i alignment.fa.gz --metric jc69 --max-dist 5.0 --nni --spr --batch -o tree.nwk -v
```

**3. Multi-start BME with exact BME Tree-Fusing:**

```bash
bmel -i distances.phy.gz --starts 5 --fuse --seed 42 --nni --spr --batch -o tree.nwk -v
```

**4. Exact fixed-backbone phylogenetic placement (`.jplace` or grafted Newick):**

```bash
# Output standard .jplace v3 JSON
bmel -i alignment.fa.gz --metric k2p --max-dist 5.0 -b backbone.nwk --place -o placed.jplace -v

# Or graft queries directly onto the backbone as a Newick tree
bmel -i alignment.fa.gz --metric k2p --max-dist 5.0 -b backbone.nwk --place --graft -o grafted.nwk -v
```

**5. Ultra-large Virtual-Anchor Divide-and-Conquer BME ($O(N \log N)$ time, $O(N)$ RAM):**

```bash
bmel -i silva_1m.fa.gz --metric k2p --max-dist 5.0 \
     --divide 10000 --nni --batch --threads 32 -o tree.nwk -v
```

**6. Refine an existing Newick tree or fuse multiple candidate trees:**

```bash
bmel -i distances.phy -t initial.nwk --nni --spr -o refined.nwk -v
bmel -i distances.phy --fuse-trees tree1.nwk tree2.nwk tree3.nwk -o fused.nwk -v
```

**7. Single-pass streaming Radius-10 BME from a large compressed PHYLIP matrix:**

```bash
bmel -i silva_50k.phy.gz --radius 10 --threads 16 -o tree.nwk -v
```

Run `bmel --help` for the complete list of options.

---

## Python API

### Standalone Usage (NumPy only — no `scikit-bio` required)

```python
import bmel

# 1. Reconstruct directly from a FASTA or PHYLIP alignment (matrix-free!)
dm = bmel.LazyDistanceMatrix.from_msa(
    "alignment.fa.gz",
    metric="jc69",
    max_dist=5.0,
    threads=8,
)
tree = bmel.bme(dm, starts=3, fuse=True, seed=42, threads=8)
tree = bmel.nni(tree, dm, batch=True, threads=8)
tree = bmel.spr(tree, dm, max_dist=8, batch=True, threads=8)

print(tree)                    # Tree(n_taxa=..., total_length=...)
tree.write("output.nwk")       # Newick output
```

```python
# 2. Exact fixed-backbone phylogenetic placement (.jplace + grafting)
pl = bmel.place("backbone.nwk", dm, threads=8)
pl.write_jplace("placements.jplace")
grafted_tree = pl.graft()
```

```python
# 3. Recursive Virtual-Anchor Divide-and-Conquer for ultra-large datasets
big_tree = bmel.dnc(
    dm,
    max_size=10000,
    nni=True,
    batch=True,
    threads=16,
)
```

```python
# 4. Standalone BME Tree-Fusing across candidate trees
fused = bmel.fuse(["tree1.nwk", "tree2.nwk", "tree3.nwk"], dm, threads=8)
```

### Optional `scikit-bio` Interoperability

When `scikit-bio` is installed, all six public functions accept
`skbio.DistanceMatrix` (dense or condensed) and `skbio.TreeNode` directly, and
`bmel.Tree` converts seamlessly via `tree.to_skbio()` and `Tree.from_skbio(...)`:

```python
from skbio import DistanceMatrix
import bmel

dm = DistanceMatrix.read("distances.phy", format="phylip_dm")
tree = bmel.bme(dm)
skbio_tree = tree.to_skbio()
```

---

## Performance Highlights

Measured on 2× Intel Xeon Platinum 8358 (16 OpenMP threads, `float64`):

- **SILVA 16S ($n = 20{,}000$, dense `dm` = 3.15 GB):**
  - Extra working RAM above `dm`: **`+50 MB`** (`nni`) / **`+160 MB`** (`spr`)
    vs. **`+6.0 GB`** in `scikit-bio` (`9.16 GB` total) and **`+38 GB`** in FastME 2.0.
  - Batch refinement convergence: **`30.3 s`** (Radius-8 SPR, ~160× faster than
    serial exact `scikit-bio`) and **`141.7 s`** (unbounded Heavy-Light SPR,
    ~35× faster, shorter tree length $L = 621.86$).
- **GTDB R232 `ar53` protein alignment ($10{,}122 \times 13{,}532$ AA):**
  - End-to-end matrix-free `Radius-10 BME -> NNI -> SPR(r=8)` in **`12.1 s`**
    (`pdist`, `nRF = 0.0025` vs. exact pipeline) / **`12.9 s`** (`jc20`,
    `nRF = 0.0035`) with zero distance matrix written to disk.

---

## Documentation

Full Sphinx documentation (installation, quickstart, CLI reference, Python API,
algorithms, and references) lives under `docs/`:

```bash
cd docs
make html
# Open docs/_build/html/index.html in any browser
```

---

## License

`bmel` is distributed under the **BSD-3-Clause License**. See [LICENSE](LICENSE).

---

## References

- Balaban, M., Jiang, Y., Roush, D., Zhu, Q., & Mirarab, S. (2022). Fast and
  accurate distance-based phylogenetic placement using divide and conquer.
  *Molecular Ecology Resources*, 22(3), 1213–1227.
- Balaban, M., Jiang, Y., Zhu, Q., McDonald, D., Knight, R., & Mirarab, S.
  (2024). Generation of multi-scale bundled phylogenies via divide-and-conquer
  (uDance). *Nature Biotechnology*, 42, 767–777.
- Desper, R. & Gascuel, O. (2002). Fast and accurate phylogeny reconstruction
  algorithms based on the minimum-evolution principle. *Journal of Computational
  Biology*, 9(5), 687–705.
- Goloboff, P. A. (1999). Analyzing large data sets in reasonable times:
  Solutions for composite optima. *Cladistics*, 15(4), 415–428.
- Guindon, S. & Gascuel, O. (2003). A simple, fast, and accurate algorithm to
  estimate large phylogenies by maximum likelihood. *Systematic Biology*, 52(5),
  696–704.
- Hordijk, W. & Gascuel, O. (2005). Improving the efficiency of SPR moves in
  phylogenetic tree search methods based on maximum likelihood. *Bioinformatics*,
  21(24), 4338–4347.
- Lacey, M. R. & Chang, J. T. (2006). A signal-to-noise analysis of phylogeny
  estimation by neighbor-joining: Insufficiency of polynomial length sequences.
  *Mathematical Biosciences*, 199(2), 188–215.
- Lefort, V., Desper, R., & Gascuel, O. (2015). FastME 2.0: A comprehensive,
  accurate, and fast distance-based phylogeny inference program. *Molecular
  Biology and Evolution*, 32(10), 2798–2800.
- Matsen, F. A., Hoffman, N. G., Gallagher, A., & Stamatakis, A. (2012). A
  format for phylogenetic placements. *PLoS ONE*, 7(2), e31009.
- Pauplin, Y. (2000). Direct calculation of a tree length using a distance
  matrix. *Journal of Molecular Evolution*, 51(1), 41–47.
- Walia, S., et al. (2026). DIPPER: Ultra-fast divide-and-conquer distance-based
  phylogenetics at 10-million-taxon scale.
