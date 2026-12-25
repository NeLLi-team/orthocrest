# OrthoCrest notes

OrthoCrest assigns each protein to one orthogroup. An orthogroup contains descendants of one gene in the common ancestor of the input species. A duplication before that ancestor separates groups. A duplication after it can leave several copies in one group.

The original team split the C++23 implementation between `gpt-6.3-astra:max` (input, alignment and search) and `claude-opus-5-6:max` (calibration, graph, trees, rescue and command line). The stages share the types in `common.hpp`.

## Algorithm

### Stage 1. Protein search

Within each species, identical sequences share a representative. The reader masks windows of 12 residues with entropy below 2.2 bits for seeding. It calculates a composition correction from up to 20 neighbors on each side of each residue.

For at most 10^12 pairwise matrix cells, the search considers every pair of representatives. On AVX2 processors a 32-lane score screen sends passing and saturated pairs to full local alignment. The exact kernel stripes columns across 16 lanes and falls back to wider arithmetic on score saturation.

Larger inputs use two spaced seeds on a 12-letter alphabet. The first samples positions 0, 2, 3, 6, 9 and 11. Proteins with fewer than three strong proposals (merit at least 75) get a second pass against each other at positions 0, 1, 5, 8 and 11. Flanking matches and ungapped extensions rank candidates. Each endpoint can propose up to 18 partners per other species and 56 in its own. The union is scored once per pair. Separate anchors can widen the alignment band across an insertion. A traceback near the edge triggers a wider band, up to 192 residues on either side.

A final pass follows hits with E at most 1e-5 for two hops. When a species is missing, it also tries three hops through the top three neighbors on each of the first two steps. Each query proposes at most 16 extra pairs, with missing species first.

The local score uses BLOSUM62, composition correction and a gap cost of `11 + length`. For score S, query length m and target species size N in residues, `E = 0.041 m N exp(-0.267 S)`. The larger directional E must be at most 10 and S at least 22. Distance is the negative logarithm of `(raw score + 0.52 L) / (mean self score + 0.52 L)`, clipped to the ratio range [0.0001, 1]. L counts aligned residue pairs.

### Stage 2. Species distances and rooting

Mutual best hits with E at most 0.001 and coverage of at least 45 of 64 bins on both proteins anchor a robust fit of log score against log length. Each species pair borrows weight `50 / (n + 50)` from a pooled fit. Normalized scores are capped at 1.5.

Median polish separates family rates from species distances in cliques of mutual best hits. Sparse pairs use the median direct distance, then a shortest path or a common fallback for disconnected species. A protein's relative rate is the 40th percentile of its best-hit distances divided by the corresponding species distances, bounded to [0.25, 4].

A gamma model of variation among sites straightens species distances by `1.2 expm1(d / 1.2)` before variance-weighted neighbor joining. Two paralogs with distinct mutual best hits in another species can serve as outgroups for each other. The four sequences estimate the position of the species split along their path. A midpoint prior carries the weight of four observations. Each possible root edge gets a score from the weighted deviations of those positions and a prior on tree shape. Root-to-tip lengths return to the observed distance scale through the inverse gamma transform.

For graph construction, pair age is distance divided by the sum of the two root-to-tip lengths and by the faster protein's relative rate. Log odds of a pre-root split account for rate variation and sampling noise. A positive value favors separation.

### Stage 3. Orthology graph

Each protein has 64 bins. Bins hit more often than the median occupied bin get less weight. Significant alignments need more than 20% weighted coverage on both proteins. Their coverage factor rises linearly to one at 50%.

A near-best hit is within `1.3 sqrt(8 L)` score units of the best in that species. Reciprocal near-best hits with log odds at most 2 form ortholog edges. Young paralogs can supply co-ortholog edges. Within a species, edges require at least 35% weighted coverage, nonpositive log odds and either a shared ortholog or log odds at most -0.3. Edge weight combines normalized score, coverage factor and estimated probability of divergence after the root.

The bridge test groups hits by overlapping regions. It keeps the bundle with the most support from graph edges and accepts other bundles with sufficient overlap or a significant link between their partners. It records the exclusive bins of rejected regions for later use.

### Stage 4. Tree units and posterior decisions

1. Sparse flow clustering starts at inflation 1.8 and keeps up to 96 entries per column. Within each draft, same-species copies of mean relative age at most 0.5 form one leaf by average linkage. Drafts above 1,500 leaves split again.
2. Draft pairs use up to ten cross hits with the highest post-root probabilities. A hit mostly in rejected bins at either end cannot link drafts. Average linkage requires a mean of at least 0.65 and caps newly merged units at 50 leaves. Sharing a unit lets the tree compare the drafts. It does not commit them to one group.
3. For units of at least four leaves, members align to a central sequence and then to a profile of columns occupied by at least half the members. Shared-column distances are scaled to match direct hits. Direct distances fill gaps. Pairs lacking both kinds of evidence receive the widest distance in the unit, at least twice the mean distance across the species root. Variance-weighted neighbor joining builds the gene tree.
4. Up to three species roots within 1.5 score units of the best get separate models. Clean root splits estimate typical age and rate spread. Repeated cuts and expectation maximization estimate branch loss, duplication and the frequency of older paralogs. Copy counts saturate at seven.
5. A dynamic program tries every distinct gene-tree root edge. For each directed subtree it keeps a closed solution and one candidate group that can continue across the edge. This pruning approximates the posterior search. Costs combine split age, unequal evolutionary rates, species overlap, edge support and copy-number likelihood. The latter carries weight 0.35. Joining groups of sizes l and r adds `ln(max(1, (l+r-1)(t(l)+t(r))))`, where `t(1)=0` and `t(n)=1/(n-1)` otherwise.
6. Units of 4 to 200 leaves get 32 additional trees from half-samples of columns. Every fourth replicate favors noisy direct distances where available. Replicates use roots in proportion to `exp(-score gap)`. The full tree under the best root counts twice. Average linkage joins leaves at mean co-assignment of at least 0.45. Other units use only the full tree under the best root.

### Stage 5. Profile rescue

Each group spanning multiple species supplies a profile of up to 24 evenly spaced representatives. A single-species group of up to eight representatives or a two-species pair can move to a strictly larger target. Five-position words seed ungapped extensions. Up to ten eligible profiles per query receive banded, composition-adjusted local alignments.

The search retains profiles with E at most 0.1. The winner needs a lead of at least 52 score units (about 20 bits). A match mostly in bins rejected by the bridge test cannot move the query. It must cover at least 50% of the weighted query and 15% of the profile. Below 50% profile coverage, it must explain at least 80% of the query to qualify as a fragment. A match covering less than 80% of either partner also needs E at most 1e-5 and a lead of at least 5% of its score.

If the target already contains the query species, a tree that separated the copies blocks the move. Across trees, at least one significant hit to a member of that species must have nonpositive pre-root log odds at that member's rate. In the absence of any significant hit to that species, only a match covering at least 80% of both partners can qualify. Each source group must agree on one destination. Decisions use the frozen Stage 4 groups, and a destination that moves cannot receive another group.

## Workflow

Run from the repository root with a C++23 compiler and OpenMP. The build targets the host processor.

```bash
bash orthologs/build.sh
bash orthologs/run.sh proteomes.tar groups.tsv 16
```

The uncompressed tar archive contains one `.faa` file per species. Use a globally unique first word after each `>`. Output has one tab-separated group ID and protein name per line. Groups start at `OG000001` in order of their smallest protein name. Names sort within each group. Copies return to their representative's group and empty sequences stay separate. Timings and root estimates go to standard error.

The tests use the production alignment code. The second executable accepts part of a test name to select a subset. Running it without arguments includes a large simulated speed test.

```bash
flags=(-std=c++23 -O3 -march=native -fopenmp -fno-fast-math -Wall -Wextra -Iorthologs/src)
search=(orthologs/src/{io,align,search}.cpp)
g++ "${flags[@]}" tests/test_stage1.cpp "${search[@]}" -o tests/test_stage1
g++ "${flags[@]}" tests/test_stage2_5.cpp "${search[@]}" orthologs/src/{calibrate,graph,tree_dp,rescue}.cpp -o tests/test_stage2_5
tests/test_stage1
tests/test_stage2_5
```

## References

1. Smith TF, Waterman MS (1981) Identification of common molecular subsequences. J Mol Biol 147:195-197.
2. Gotoh O (1982) An improved algorithm for matching biological sequences. J Mol Biol 162:705-708.
3. Karlin S, Altschul SF (1990) Methods for assessing the statistical significance of molecular sequence features by using general scoring schemes. Proc Natl Acad Sci USA 87:2264-2268.
4. Henikoff S, Henikoff JG (1992) Amino acid substitution matrices from protein blocks. Proc Natl Acad Sci USA 89:10915-10919.
5. Henikoff S, Henikoff JG (1994) Position-based sequence weights. J Mol Biol 243:574-578.
6. Burkhardt S, Kärkkäinen J (2001) Better filtering with gapped q-grams. Lect Notes Comput Sci 2089:73-85.
7. Huber PJ (1964) Robust estimation of a location parameter. Ann Math Stat 35:73-101.
8. Tukey JW (1977) Exploratory Data Analysis. Addison-Wesley. (median polish)
9. Saitou N, Nei M (1987) The neighbor-joining method: a new method for reconstructing phylogenetic trees. Mol Biol Evol 4:406-425.
10. Studier JA, Keppler KJ (1988) A note on the neighbor-joining algorithm of Saitou and Nei. Mol Biol Evol 5:729-731.
11. Gascuel O (1997) Mol Biol Evol 14:685-695. (neighbor joining with variance weights)
12. Mai U, Sayyari E, Mirarab S (2017) Minimum variance rooting of phylogenetic trees and implications for species tree reconstruction. PLoS ONE 12:e0182238.
13. Fitch WM (1970) Distinguishing homologous from analogous proteins. Syst Zool 19:99-113.
14. Fitch WM (1971) Toward defining the course of evolution: minimum change for a specific tree topology. Syst Zool 20:406-416.
15. Huerta-Cepas J, Dopazo H, Dopazo J, Gabaldón T (2007) The human phylome. Genome Biol 8:R109. (duplications from species overlap)
16. van Dongen S (2008) Graph clustering via a discrete uncoupling process. SIAM J Matrix Anal Appl 30:121-141.
17. Murtagh F (1983) A survey of recent advances in hierarchical clustering algorithms. Comput J 26:354-359.
18. Künsch HR (1989) The jackknife and the bootstrap for general stationary observations. Ann Stat 17:1217-1241.

## Development results

The recorded v2 self-test at commit `ffd4124` reports quality 85.0 across six datasets in 77.1 seconds. Weighted pair F1 ranged from 0.705 to 0.994. These measurements apply to that build. The repository tests use simulated families with known membership to isolate the effects of tree cuts, rescue and thread count.

On the 15,251 simulated animal proteins in `tests/test_stage2_5.cpp` (800 families, seed 1), rescue recovered pairs and introduced false joins. The revised checks recovered some of the lost precision at a cost in recall. These are weighted pair scores on one simulation.

| Partition | Precision | Recall | F1 |
| --- | --- | --- | --- |
| v2 before rescue | 0.893 | 0.805 | 0.8468 |
| v2 after rescue | 0.855 | 0.835 | 0.8451 |
| Revised rescue | 0.869 | 0.825 | 0.8469 |

For the two simulated yeast sets with older paralog probabilities of 0.1 and 0.4, F1 changed from 0.9835 to 0.9831 and from 0.8945 to 0.8945, respectively. The revised build has no new benchmark score.

## Limits

- Missing genes and uneven rates can obscure the species root. Only three root models can contribute to a vote. Very small and very large units use one model.
- A short match can represent a fragment or a shared domain. One protein can join only one group. The bridge test cannot separate domains that overlap extensively.
- Seed quotas can miss distant relatives. Profile passes skip bands estimated above 16 million cells. A saturated profile score gets an exact retry only if the full matrix fits that budget. The 1,500-leaf draft limit can separate members of an expanded family.
- The join cost assumes family pair counts weighted by the reciprocal of family size minus one. Vote shares measure agreement among sampled trees and are not calibrated probabilities of orthology.
