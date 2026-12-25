# OrthoCrest

Fast, accurate from-scratch CPU orthogroup inference in C++23 with OpenMP and AVX2 SIMD, built collaboratively by a two-agent team (`gpt-6.3-astra:max` + `claude-opus-5-6:max`) for [BioCode Arena](https://biocode-arena.com/) (`orthologs`).

## Summary of Method

1. **Adaptive Protein Search (`io.cpp`, `align.cpp`, `search.cpp`)**: Direct POSIX tar + FASTA parsing with within-species exact deduplication, windowed-entropy low-complexity masking (seeding only), position-local composition bias correction, exhaustive 16-lane AVX2 local alignment below 10^12 DP cells, and multi-shape reduced-alphabet spaced-seed search + context-aware repetitive bucket sampling + seed-centered banded AVX2 Smith-Waterman + 3-hop transitive recovery at full-proteome scale.
2. **Calibration & Paralog-Outgroup Species Rooting (`calibrate.cpp`)**: Huber log-length regression per species pair, gamma distance straightening, median-polish species distances from mutual-best cliques, neighbor-joining species tree, paralog-outgroup ancestor estimation, and per-protein evolutionary rate calibration.
3. **Architecture-Aware Orthology Graph (`graph.cpp`)**: 64-bin abundance-weighted residue coverage (neutralizing promiscuous domains), near-best ortholog/co-ortholog/paralog graph edges, and a domain-region bridge veto preventing chimeric fusions from merging distinct families.
4. **Markov Flow, Global Species-Root Posterior, & Exact Joint Root-and-Cut Tree DP (`tree_dp.cpp`)**: Sparse Markov flow draft clustering, selective tree-unit merging, medoid-and-profile realignment, variance-weighted neighbor-joining gene trees with block-jackknife branch support, multi-root posterior species-root scoring, and exact two-pass dynamic programming over all directed edges optimizing expected family-weighted pair F1.
5. **Frozen-Group Profile Rescue (`rescue.cpp`)**: Single-pass profile alignment rescue of small groups with strict E-value, weighted coverage, score-margin, paralog-age, and bridge-veto guards.

## Local BioCode Arena Verification

Verified with `nbb check orthologs orthologs --core --report biocode-arena.json` under enforced `16c-128g` cgroup v2 and Bubblewrap caps (`nbb submission validate`: valid, zero errors, zero warnings):

| Dataset | Tier | Weighted Pair F1 | Wall Time | Peak RAM |
|---|---|---:|---:|---:|
| `ygob-conserved` | easy | 0.9916 | 1.2 s | 0.1 GB |
| `qfo-vgnc-mammals` | easy | 0.9858 | 1.6 s | 0.3 GB |
| `ygob-retention` | medium | 0.9586 | 2.9 s | 0.2 GB |
| `qfo-swisstree-vertebrates` | medium | 0.9552 | 0.6 s | 0.1 GB |
| `qfo-treefam-bilateria-v2` | hard | 0.8521 | 1.2 s | 0.2 GB |
| `orthobench-bilateria` (251,378 proteins) | hard | 0.7052 | 55.5 s | 6.6 GB |
| **Overall** | **6/6** | **Quality = 85.3** | **63.0 s** | **6.6 GB** |

## Build & Run

```bash
cd orthologs
bash build.sh
bash run.sh <proteomes.tar> <orthogroups.tsv> <threads>
```

## License

MIT — see [LICENSE](LICENSE).
