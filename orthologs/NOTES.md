# OrthoCrest notes

OrthoCrest reads one proteome per species and assigns every protein to one orthogroup. An orthogroup holds the proteins that descend from a single gene in the common ancestor of all input species. The program is C++23 with OpenMP and uses no external libraries.

Two agents built it as a team. `gpt-6.3-astra:max` wrote the input, alignment and search code (`io.cpp`, `align.cpp`, `search.cpp`). `claude-opus-5-6:max` wrote the calibration, graph, tree and rescue stages, the command line and these notes (`stages25.hpp`, `calibrate.cpp`, `graph.cpp`, `tree_dp.cpp`, `rescue.cpp`, `main.cpp`). Both sides share the interface in `common.hpp`.

## Algorithm

The central idea is to place every duplication relative to the common ancestor of all species, called the root below. Two copies that split before the root belong to different orthogroups. Two copies that split after it belong together. OrthoCrest estimates this order from protein distances, gene trees and the species that each branch contains, and then chooses the cuts that maximize the expected weighted pair F1.

### Stage 1: search

1. Identical sequences within a species share one representative. All later stages work on representatives, and the copies return in the output.
2. Residues in windows of 12 with less than 2.2 bits of entropy are marked as low complexity. A local composition correction compares each residue with the 20 residues on either side.
3. If the all-against-all comparison needs at most 10^12 matrix cells, every pair is aligned. Otherwise two spaced seed patterns over a 12-letter reduced alphabet propose pairs. An ungapped extension ranks them, and each protein keeps its best 12 candidates in every other species and its best 40 in its own species.
4. Candidates get a local alignment with the BLOSUM62 matrix and affine gaps, where a gap of length k costs 11 + k. In seeded mode, one extra round also aligns the neighbors of strong neighbors.
5. The E-value of score S is `0.041 * m * N * exp(-0.267 * S)` for a protein of length m and a target species with N residues. The larger value of both directions counts. The distance is `d = -ln((S_raw + 0.52 L) / (S_self + 0.52 L))`, where `S_raw` is the score without composition correction, L is the number of aligned pairs and `S_self` is the mean self score of the two aligned regions.

### Stage 2: calibration (`calibrate.cpp`)

- **Length model.** For every species pair, a robust regression fits ln score against ln length on mutual best hits with at least 70% coverage. Pairs with few hits shrink toward the pooled fit with weight 50 / (n + 50). Dividing a score by the fitted value gives a normalized score, capped at 1.5.
- **Species distances.** Cliques of mutual best hits give one distance per species pair after a median polish, which removes the rate of each clique. With fewer than 10 cliques, the median distance of mutual best hits is used. A species pair without such hits gets the length of the shortest path through other species.
- **Species tree.** Neighbor joining builds the tree. The first root is the position with the smallest variance of root-to-tip distances. `D_root` is the mean distance between species on opposite sides of the root.
- **Relative rate.** The rate `rho` of a protein is the 0.40 quantile of its best-hit distances divided by the matching species distances, limited to 0.25 to 4.
- **Relative age.** The age of a pair is `a = d / (D_root * max(rho_x, rho_y))`. An age of 1 means that the pair split at the root. The log-odds that the split predates the root is `Lam = (max(0, ln a)^2 - max(0, ln 1.5 - ln a)^2) / (2 * sigma^2)`. The variance `sigma^2` adds the sampling noise of the alignment to the rate variance `sigma_rate^2`.

### Stage 3: orthology graph (`graph.cpp`)

- Each protein is divided into 64 bins. Bins that many alignments cover count less, so a common domain contributes little to coverage. The graph and the merging of drafts use only **covered** hits, which have `E <= 1e-3` and a weighted coverage above 0.20 on both proteins.
- A hit is **near-best** if its score is within `1.3 * sqrt(8 L)` of the best hit in that species. An **ortholog** edge links two proteins that are near-best hits of each other, with `Lam <= 2`. A **co-ortholog** edge links a protein to a near-best hit that is the ortholog of its young paralog (`Lam <= 0`). A **paralog** edge links two proteins of one species with a weighted coverage of at least 0.35 and `Lam <= 0` that share an ortholog or have `Lam <= -0.3`.
- The weight of an edge is the product of its normalized score, a coverage factor and the probability `1 / (1 + exp(Lam))` that the pair split after the root. The coverage factor rises from 0 at a weighted coverage of 0.20 to 1 at 0.50.
- The **bridge test** sorts all covered hits of a protein by the region that they align to. Two regions belong together if they overlap by at least 30% or if any of their partners align to each other. The region with the largest aligned weight of graph edges stays, and hits in all other regions are rejected. This keeps a fused protein `AB` from joining family `A` to family `B`, and it keeps a common domain from joining unrelated families.

### Stage 4: gene trees and cuts (`tree_dp.cpp`)

1. **Drafts.** A sparse flow clustering splits every connected component. Inflation is 1.5 and each column keeps its 96 largest entries.
2. **Tree units.** Drafts merge when the mean probability of a split after the root is at least 0.15 over their ten best cross alignments. Alignments in regions that the bridge test rejected do not count. Paralogs of one species with a mean age of at most 0.5 form one leaf. A unit holds at most 1,500 leaves.
3. **Gene trees.** All members align to a central member, then to a position-specific profile of the columns that at least half of them occupy. Distances come from shared columns and are rescaled to agree with the stage 1 distances. Neighbor joining with variance weights builds the tree. Pairs with too few shared columns keep their stage 1 distance, and pairs that also lack a significant alignment count as at least `2 D_root` apart. A jackknife over 16 column blocks gives each internal edge its length divided by its standard error, `z`, and the probability `err = max(0.01, Phi(-z))` that the edge is wrong. An edge that the blocks do not change keeps `err = 0.5`.
4. **Species root.** For every root candidate with at most four times the smallest root-to-tip variance, the leaves get the color of their root side. The minimum number of color changes on a gene tree equals the number of lineages that existed at the root when no lineage lost a whole side. The chosen root minimizes `ln((V + 1) / (O + 2)) + ln(Var / Var_min)`, where V counts extra lineages and O counts trees with at least two leaves of each color. `Var` is the root-to-tip variance plus `1e-4 * D_root^2`, so no root counts as certain. The rate spread `sigma_rate` and the loss probability `q` are then estimated again with shrinkage toward 0.20 and 0.15, and `sigma_rate` never falls below 0.20. With two species there is only one possible root, and these values keep their defaults.
5. **Root and cuts.** An exact dynamic program over all directed edges finds the tree root and the set of cuts with the lowest total cost. For every directed edge it stores the best cost when all groups below are closed, and when one group stays open and holds species of side 1, side 2 or both.

The total cost has three parts.

**Clock.** Each node adds `ln(h1 / h2)^2 / (2 * sigma^2)` for its mean heights `h1` and `h2` above the leaves of its two parts. Heights below 0.02 count as 0.02. This term favors tree roots that agree with a molecular clock.

**Join.** The age of a node is `2 * min(h1, h2) / (rho * D_root)`, where `rho` is the smaller median rate of its two parts. Keeping two parts of l and r proteins in one group adds the `Lam` of this age, bounded to -1.5 to 1.5, plus the log ratio of two pattern probabilities, plus `ln(F / (2 - F) * W(l, r))`. The table gives the pattern probabilities. A lineage survives on one given side with probability `s = q / (1 + q)` and on both sides with probability `t = (1 - q) / (1 + q)`.

| Root sides in the two parts | Split before the root | Split after the root |
| --- | --- | --- |
| side 1 and side 2 | `2 s^2` | 0.5 |
| the same single side | `s^2` | 0.25 |
| one part holds both sides | `2 s t` | `sqrt(err)` of that part |
| both parts hold both sides | `t^2` | product of both `sqrt(err)` |
| if they have a side in common: shared species / none | times 0.9 / 0.1 | times 0.1 / 0.9 |

The weight `W(l, r) = max(1, (l + r - 1) * (t(l) + t(r)))` with `t(n) = 1 / (n - 1)` and `t(1) = 0` follows from the scoring rule. A wrong fusion of families with l and r members adds l * r false pairs that count `1 / (l - 1)` and `1 / (r - 1)`, while a correct join adds pairs that count `1 / (l + r - 1)`. The target F is 0.895.

**Misplaced part.** Closing one part of a node while the other part continues adds `-ln(0.1 * err)`. The tree must then have placed the closed part wrongly.

### Stage 5: rescue (`rescue.cpp`)

Proteins in groups of one or two get one chance to join a larger group with several species. Up to five candidate groups come from alignments with `E <= 10`. The protein aligns to the profile of each group and joins the best one if all conditions hold:

- the profile E-value is at most 1e-5 and the weighted coverage is at least 0.50;
- the best group leads the second by at least 8 bits and 5% of the score;
- the group has no protein of the same species, or it has one that aligns with `Lam <= 0` at that member's own rate, and no gene tree has already separated the two.

All decisions use the partition from stage 4, so an attached protein cannot attract another one. Two proteins that form a pair move only together, and only into a group that itself stays in place.

## Workflow

Build and run from the directory of this file:

```bash
bash build.sh
bash run.sh proteomes.tar groups.tsv 16
```

`build.sh` needs a C++23 compiler with OpenMP. It uses `CXX` if set, and `g++` otherwise. The binary targets the processor of the build machine.

**Input.** A tar archive with one `.faa` file per species. The first word after `>` names the protein. Names must be unique across all files.

**Output.** One line per protein, `group_id<TAB>protein_name`, sorted by both columns. Groups are named `OG000001`, `OG000002` and so on in the order of their smallest protein name. Every input protein appears once, including identical copies and empty sequences. Timings go to standard error. The exit code is 0 on success, 1 for input or output errors and 2 for wrong arguments.

| Step | File | Result |
| --- | --- | --- |
| Read proteomes, mark low complexity | `io.cpp` | sequences and representatives |
| Stage 1 | `search.cpp`, `align.cpp` | scored alignments |
| Stage 2 | `calibrate.cpp` | length model, species tree, rates |
| Stage 3 | `graph.cpp` | orthology graph |
| Stage 4 | `tree_dp.cpp` | gene trees and groups |
| Stage 5 | `rescue.cpp` | final groups |
| Write table | `main.cpp` | output file |

The output does not depend on the number of threads. Ties are broken by protein order, and parallel loops write to separate slots.

Run the tests of stages 2 to 5 from the repository root. They replace the alignment kernels with small reference versions, so they do not need stage 1:

```bash
mkdir -p orthologs/build
g++ -std=c++23 -O2 -march=native -fopenmp -fno-fast-math -Wall -Wextra -Iorthologs/src \
  tests/test_stage2_5.cpp orthologs/src/{calibrate,graph,tree_dp,rescue}.cpp -o orthologs/build/test_stage2_5
./orthologs/build/test_stage2_5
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

All numbers come from simulated proteomes with known orthogroups. No reference orthogroups of real species were read during the development of stages 2 to 5, and accuracy on real proteomes has not been measured.

The simulator evolves protein families along a species tree with substitutions, insertions and deletions, and unequal rates across sites, families and branches. It adds duplications before and after the root, gene losses, fragments (6% of proteins), shared domains (15% of families), fused genes (2%) and proteins without relatives (6%). The `animal` tree is fixed and has 12 species, short branches next to the root, two fast lineages and two whole-genome duplications. All other trees are random.

Constants were chosen on 27 simulated sets, which average an F1 of 0.901. The final code was then scored once on 20 new sets, two per row below. Another 20 sets that were also not used for any choice gave 0.905, so means over this many sets vary by about 0.01. F1, precision and recall are the weighted pair values, in which each true family with n members divides its pair counts by n - 1. The column "exact" gives the share of true families that were recovered without any error. "Divergence" is the median number of replacement events per site from root to tip. An event can also keep the residue.

| Set | Species | Divergence | F1 | Precision | Recall | Exact |
| --- | --- | --- | --- | --- | --- | --- |
| animal | 12 | 0.42 | 0.897 | 0.899 | 0.894 | 0.69 |
| random, 8 species | 8 | 0.42 | 0.947 | 0.964 | 0.930 | 0.84 |
| random, 12 species | 12 | 0.42 | 0.954 | 0.971 | 0.938 | 0.84 |
| random, 16 species | 16 | 0.42 | 0.933 | 0.975 | 0.895 | 0.72 |
| slow, regular rates | 10 | 0.30 | 0.965 | 0.979 | 0.951 | 0.89 |
| fast | 8 | 0.70 | 0.945 | 0.957 | 0.933 | 0.83 |
| close relatives | 8 | 0.05 | 0.898 | 0.905 | 0.890 | 0.77 |
| strains | 6 | 0.015 | 0.855 | 0.861 | 0.848 | 0.72 |
| three species | 3 | 0.42 | 0.883 | 0.857 | 0.910 | 0.83 |
| two species | 2 | 0.42 | 0.887 | 0.856 | 0.921 | 0.85 |
| mean | | | 0.916 | 0.922 | 0.911 | 0.80 |

Changing one element at a time gives these means on the same 20 sets. The bottom row is the first complete version. It lacked the evidence from shared species, the bound on `Lam` and the clock term below the tree root, and its bridge test and rescue rule were weaker.

| Variant | Mean F1 |
| --- | --- |
| final code | 0.916 |
| without evidence from shared species | 0.855 |
| without the bridge test | 0.870 |
| bridge test on graph edges only | 0.892 |
| without the bound on `Lam` in the join cost | 0.890 |
| without rescue | 0.912 |
| without the clock term below the tree root | 0.913 |
| first complete version | 0.746 |

The gain from the bridge test depends on how often unrelated families share a domain, which the simulator sets to 15% of families.

The unit tests make 1,272 checks and all pass. They include exact recovery of additive trees (largest path error 6.4e-14 over 400 trees) and agreement of the dynamic program with full enumeration of all roots and cuts on 252 trees with up to 8 leaves (largest cost difference 4.1e-13). They also compare the leaf clades with plain average linkage on 100 random families. Fourteen deliberate one-line faults in the source each made the tests fail.

A simulated set of 45,238 proteins from 12 species took 13 s with 16 threads and 1.2 GB of memory on a shared 64-core machine, and 26 s while other jobs used more of it. Its F1 was 0.912. Outputs for 1, 4 and 16 threads were identical byte for byte on four sets.

## Limits

- **Species root.** The root was right in 39 of 59 simulated runs with three or more species. It was wrong in all eight runs with the animal tree, where the branches next to the root are short. Using the true root raised the F1 of those runs from 0.916 to 0.929.
- **Few species.** With two or three species, lost genes can make old paralogs look like orthologs. Precision is lowest there and among strains.
- **Close relatives.** Strains differ by few substitutions, so distances and trees carry little information.
- **One group per protein.** A fused protein joins only the family with the larger share of aligned residues. The program does not split proteins into domains.
- **Large families.** Units stop at 1,500 leaves. Flow clustering divides larger families before any tree is built, and two orthologous parts can end up in different units.
- **Long proteins.** Alignments above 64 million matrix cells are not repeated for the profiles. Such proteins keep their stage 1 distances.
- **Scoring target.** The join threshold assumes that small and large families are weighted by 1 / (n - 1). Another score would need another threshold.
