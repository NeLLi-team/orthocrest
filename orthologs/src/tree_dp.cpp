// Stage 4: draft clusters, gene trees, alternative species roots, and the cuts between orthogroups.
#include "stages25.hpp"
#include <bit>
#include <cstdio>
#include <immintrin.h>
#include <limits>
#include <omp.h>

namespace orthocrest::s25 {
namespace {
constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr uint32_t kMaxLeaves = 1500;       // of a draft cluster
constexpr double kMergedLeaves = 50;        // of a unit that joins several drafts
constexpr double kMergeLimit = 0.65;        // mean probability of a split after the root that joins drafts
constexpr int kReplicates = 32;             // further trees of a unit
constexpr size_t kMaxReplicated = 200;      // leaves of a unit that gets further trees
constexpr double kPriorWeight = 20;         // pseudo-observations behind estimated rates and ages
constexpr double kMinShare = 0.45;          // mean share of trees that keeps two leaves together
constexpr double kMixup = 0.10;             // chance that a tree misplaces a whole group
constexpr double kTrust = 0.35;             // weight of copy numbers, whose model is crude, against distances
constexpr double kBurst = 0.3;              // share of duplicated genes that only a burst such as a genome duplication reaches
constexpr double kPull = 0.4;               // weight of the average duplication rate on branches without a burst
constexpr size_t kMaxRoots = 3;
using Group = std::vector<uint32_t>;
using Neighbors = std::vector<std::vector<std::pair<uint32_t,float>>>;

double edge_length(const Walk& w, const Geometry& g, uint32_t v) {
    return g.across[v]-g.depth[v]-g.depth[w.above(v)];
}

// Heights of the two sides with the root on the edge above v. They come as close to the ratio
// of the expected heights as the edge allows.
std::array<double,2> root_heights(const Walk& w, const Geometry& g, uint32_t v, double expect_v, double expect_up) {
    double span = std::max(0.0,g.across[v]);
    double low = std::max(0.0,g.depth[v]), high = span-std::max(0.0,g.depth[w.above(v)]);
    double h = low <= high ? std::clamp(span*expect_v/(expect_v+expect_up),low,high) : std::clamp((low+high)/2,0.0,span);
    return {h,span-h};
}

// Tree unit: leaves are ranks; index maps a leaf rank to its position in its unit.
struct Units {
    std::vector<Group> leaves;
    std::vector<uint32_t> owner, index;  // per rank; owner is kNone for ranks that are not leaves
};

// Residues of all leaves in the profile columns, stored by column. 20 is a gap or uninformative.
struct Columns {
    uint32_t count = 0;
    size_t leaves, stride;
    std::vector<uint8_t> aa;
    explicit Columns(size_t n) : leaves(n), stride((n+31)/32*32) {}

    struct Match { uint32_t n = 0, score = 0, self = 0; };  // shared columns, score + 4 per column, both self scores
    // Compare leaf i with all leaves in the given columns.
    void compare(size_t i, std::span<const uint32_t> use, std::vector<Match>& out) const {
        struct Tables { alignas(32) uint8_t score[20][32], self[20][32]; };
        static const Tables tables = [] {
            Tables t{};
            for (int a = 0; a < 20; ++a) for (int b = 0; b < 20; ++b) {
                t.score[a][b] = uint8_t(BLOSUM62[a][b]+4);
                t.self[a][b] = uint8_t(BLOSUM62[a][a]+BLOSUM62[b][b]);
            }
            return t;
        }();
        out.assign(stride,{});
#ifdef __AVX2__
        auto twice = [](const uint8_t* half) { return _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(half))); };
        for (size_t j = 0; j < stride; j += 32) {
            for (size_t start = 0; start < use.size(); start += 2048) {
                __m256i sum[6];  // 16-bit sums, bytes interleaved within each half
                for (auto& x : sum) x = _mm256_setzero_si256();
                for (size_t at = start; at < std::min(use.size(),start+2048); ++at) {
                    const size_t k = use[at];
                    const uint8_t a = aa[k*stride+i];
                    if (a >= 20) continue;
                    const __m256i key = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&aa[k*stride+j]));
                    const __m256i low = _mm256_add_epi8(key,_mm256_set1_epi8(0x70)), high = _mm256_sub_epi8(key,_mm256_set1_epi8(16));
                    auto add = [&](int to, __m256i x) {
                        sum[to] = _mm256_add_epi16(sum[to],_mm256_unpacklo_epi8(x,_mm256_setzero_si256()));
                        sum[to+1] = _mm256_add_epi16(sum[to+1],_mm256_unpackhi_epi8(x,_mm256_setzero_si256()));
                    };
                    auto find = [&](const uint8_t* t) { return _mm256_or_si256(_mm256_shuffle_epi8(twice(t),low),_mm256_shuffle_epi8(twice(t+16),high)); };
                    add(0,_mm256_and_si256(_mm256_cmpgt_epi8(_mm256_set1_epi8(20),key),_mm256_set1_epi8(1)));
                    add(2,find(tables.score[a]));
                    add(4,find(tables.self[a]));
                }
                alignas(32) uint16_t v[6][16];
                for (int x = 0; x < 6; ++x) _mm256_store_si256(reinterpret_cast<__m256i*>(v[x]),sum[x]);
                for (size_t l = 0; l < 32; ++l) {
                    const size_t half = l/8%2, at = l/16*8+l%8;
                    out[j+l].n += v[half][at];
                    out[j+l].score += v[2+half][at];
                    out[j+l].self += v[4+half][at];
                }
            }
        }
#else
        for (size_t k : use) if (const uint8_t a = aa[k*stride+i]; a < 20)
            for (size_t j = 0; j < leaves; ++j) if (const uint8_t b = aa[k*stride+j]; b < 20) {
                ++out[j].n;
                out[j].score += tables.score[a][b];
                out[j].self += tables.self[a][b];
            }
#endif
    }
};

// Align all leaves to a profile of the unit.
Columns align_leaves(const Context& c, std::span<const uint32_t> leaf, uint32_t center) {
    Columns out(leaf.size());
    std::vector<Band> bands;
    Profile prof = build_profile(c,leaf,center,&bands);
    if (prof.length < 16) return out;
    out.count = prof.length;
    out.aa.assign(out.count*out.stride,AA_UNKNOWN);
    const auto hits = align_to_profile(c,leaf,prof,bands);
    for (size_t i = 0; i < leaf.size(); ++i) {
        const uint32_t offset = c.protein(leaf[i]).offset;
        for (uint32_t k = 0; k < hits[i].prof_to_seq.size(); ++k)
            if (const int at = hits[i].prof_to_seq[k]; at >= 0 && !c.ds.mask_pool[offset+at]) out.aa[k*out.stride+i] = c.ds.seq_pool[offset+at];
    }
    return out;
}

// Neighbor-joining trees of one unit. Distances come from the common columns of a unit profile.
// They are rescaled to agree with the pairwise distances of stage 1, which fill in where two
// leaves share no columns. The first tree uses all columns. Units of moderate size get further
// trees that show what is uncertain: each takes a random half of the columns, and one in four
// takes the stage 1 distances with random errors instead.
std::vector<GeneTree> grow_trees(const Context& c, const Calibration& cal, const Units& u, uint32_t unit) {
    const auto& leaf = u.leaves[unit];
    const size_t n = leaf.size();
    GeneTree empty;
    std::vector<uint32_t> known(n*n,kNone);  // significant alignments inside the unit
    uint32_t center = 0;
    double best = -1;
    for (uint32_t i = 0; i < n; ++i) {
        empty.species.push_back(c.species(leaf[i]));
        empty.rate.push_back(cal.rho[leaf[i]]);
        double sum = 0;
        for (auto e : c.hits(leaf[i])) {
            const uint32_t p = c.partner(e,leaf[i]);
            if (u.owner[p] != unit || !c.significant(e)) continue;
            known[i*n+u.index[p]] = e;
            sum += cal.normalized_score(c,e);
        }
        if (sum > best) { best = sum; center = i; }
    }
    const Columns columns = n >= 4 ? align_leaves(c,leaf,center) : Columns(n);
    uint64_t state = 0x9e3779b97f4a7c15u*(leaf[0]+1);
    auto random = [&] {
        state ^= state<<13;
        state ^= state>>7;
        state ^= state<<17;
        return double(state>>12)*0x1p-52;
    };
    std::vector<GeneTree> out;
    for (int replicate = 0; replicate <= (n >= 4 && n <= kMaxReplicated ? kReplicates : 0); ++replicate) {
        std::vector<uint32_t> use;
        for (uint32_t k = 0; k < columns.count; ++k) if (!replicate || random() >= 0.5) use.push_back(k);
        const uint32_t enough = std::max(1u,std::min(replicate ? 15u : 30u,uint32_t(use.size())/2));
        std::vector<double> d(n*n), var(n*n,-1), ratio;  // `var` holds the number of columns first
        #pragma omp parallel num_threads(c.threads) if(n > kMaxReplicated && !omp_in_parallel())
        {
            std::vector<Columns::Match> match;
            #pragma omp for schedule(dynamic,8)
            for (size_t i = 0; i < (use.empty() ? 0 : n); ++i) {
                columns.compare(i,use,match);
                for (size_t j = 0; j < n; ++j) if (j != i && match[j].n >= enough) {
                    d[i*n+j] = compute_aln_distance(int32_t(match[j].score)-4*int32_t(match[j].n),int32_t(match[j].self),0,match[j].n);
                    var[i*n+j] = match[j].n;
                }
            }
        }
        for (size_t i = 0; i < n; ++i) for (size_t j = i+1; j < n; ++j)
            if (const uint32_t e = known[i*n+j]; e != kNone && var[i*n+j] > 0 && d[i*n+j] > 0.02 && c.aln[e].dist > 0.02)
                ratio.push_back(cal.distance(c,e)/d[i*n+j]);
        const double scale = ratio.size() < 3 ? 1 : std::clamp(quantile(ratio,0.5),0.5,2.0);
        double sum_columns = 0, pairs = 0, widest = 2*cal.D_root;
        for (size_t i = 0; i < n; ++i) for (size_t j = i+1; j < n; ++j) {
            const size_t p = i*n+j;
            const uint32_t e = known[p];
            const bool direct = e != kNone && (var[p] < 0 || (replicate && replicate%4 == 0));
            if (direct) {
                d[p] = cal.distance(c,e);
                var[p] = c.aln[e].aligned_len;
                if (replicate) d[p] *= std::exp((random()+random()+random()+random()-2)*std::sqrt(3*cal.noise(d[p],var[p])));
            } else if (var[p] < 0) continue;
            else {
                d[p] *= scale;
                // Stage 1 saw no similarity, so the pair is older than these well aligned columns suggest.
                if (e == kNone) d[p] = std::max(d[p],(d[p]+cal.D_root)/2);
            }
            widest = std::max(widest,d[p]);
            sum_columns += var[p]*(replicate && !direct ? 2 : 1);  // support always refers to all columns
            pairs += 1;
        }
        for (size_t i = 0; i < n; ++i) for (size_t j = i+1; j < n; ++j) {
            const size_t p = i*n+j;
            if (var[p] < 0) { d[p] = widest; var[p] = 10; }  // no shared evidence: as far apart as anything in the unit
            d[j*n+i] = d[p];
            var[p] = var[j*n+i] = d[p]*d[p]*cal.noise(d[p],var[p]);
        }
        GeneTree& g = out.emplace_back(empty);
        g.columns = pairs > 0 ? sum_columns/pairs : 1;
        g.tree = join_neighbors(uint32_t(n),d,std::move(var));
        g.geo = measure(g.tree,d);
        // An edge is supported if it is long for the sampling error of the distance across it.
        // Noise that all leaves of a side share cancels out, which leaves 40% of the error.
        const Walk w(g.tree);
        for (uint32_t v = w.n; v+1 < w.N; ++v) if (w.count[v]+1 < n) {
            const double across = g.geo.across[v], error = 0.4*across*std::sqrt(cal.noise(across,g.columns));
            g.tree.err[v] = std::max(0.01,0.5*std::erfc(std::max(0.0,edge_length(w,g.geo,v))/(std::sqrt(2.0)*error)));
        }
    }
    return out;
}

// Average linkage by the share of trees that put two leaves into one group. Pair F1 is highest
// if exactly the pairs above F1/2 stay together, and F1 is about 0.9.
std::vector<uint32_t> vote(const std::vector<std::vector<uint32_t>>& labels) {
    const uint32_t n = labels[0].size();
    std::vector<uint32_t> together(size_t(n)*n);
    for (auto& l : labels) for (uint32_t i = 0; i < n; ++i) for (uint32_t j = 0; j < n; ++j) together[size_t(i)*n+j] += l[i] == l[j];
    std::vector<std::map<uint32_t,double>> share(n);
    for (uint32_t i = 0; i < n; ++i) for (uint32_t j = 0; j < n; ++j)
        if (const uint32_t k = together[size_t(i)*n+j]; k && i != j) share[i].emplace_hint(share[i].end(),j,double(k)/double(labels.size()));
    return link_averages(std::move(share),std::vector<double>(n,1),kMinShare,n).labels();
}

struct Draft {
    std::vector<Group> clades;  // leaf clades of each draft cluster
};

// Flow-cluster every connected component. Clusters with too many leaf clades are split again
// at higher inflation.
std::vector<Draft> draft_clusters(const Context& c, const Calibration& cal, const Graph& g) {
    Neighbors adj(c.R);
    Forest component(c.R);
    for (auto [a,b,w] : g.links) {
        adj[a].push_back({b,w});
        adj[b].push_back({a,w});
        component.join(a,b);
    }
    std::vector<Group> parts(c.R);
    for (uint32_t r = 0; r < c.R; ++r) parts[component.find(r)].push_back(r);
    std::erase_if(parts,[](auto& p) { return p.empty(); });
    std::stable_sort(parts.begin(),parts.end(),[](auto& a, auto& b) { return a.size() > b.size(); });

    std::vector<uint32_t> local(c.R);
    std::vector<std::vector<Draft>> out(parts.size());
    auto split = [&](auto& self, const Group& nodes, double inflation, std::vector<Draft>& drafts) -> void {
        const uint32_t n = nodes.size();
        for (uint32_t i = 0; i < n; ++i) local[nodes[i]] = i;
        Neighbors sub(n);
        for (uint32_t i = 0; i < n; ++i) for (auto [y,w] : adj[nodes[i]])
            if (local[y] < n && nodes[local[y]] == y) sub[i].push_back({local[y],w});
        auto label = flow_clusters(sub,inflation,c.threads);
        std::vector<Group> clusters(n);
        for (uint32_t i = 0; i < n; ++i) clusters[label[i]].push_back(nodes[i]);
        for (auto& members : clusters) {
            if (members.empty()) continue;
            Draft d;
            young_clades(c,cal,members,d.clades);
            if (d.clades.size() <= kMaxLeaves) drafts.push_back(std::move(d));
            else if (inflation < 12) self(self,members,1.5*inflation,drafts);
            else for (size_t b = 0; b < d.clades.size(); b += kMaxLeaves)
                drafts.push_back({{d.clades.begin()+b,d.clades.begin()+std::min(d.clades.size(),b+kMaxLeaves)}});
        }
    };
    constexpr double inflation = 1.8;
    size_t big = 0;
    for (; big < parts.size() && parts[big].size() > 512; ++big) split(split,parts[big],inflation,out[big]);
    #pragma omp parallel for schedule(dynamic,16) num_threads(c.threads)
    for (size_t i = big; i < parts.size(); ++i) split(split,parts[i],inflation,out[i]);
    std::vector<Draft> all;
    for (auto& o : out) for (auto& d : o) all.push_back(std::move(d));
    return all;
}

// Average linkage of drafts by the probability that they split after the root, taken from their
// ten best cross alignments. Unrelated families blur the profile and the tree of a unit, so only
// drafts that more likely belong together share one, and only up to a moderate size.
std::vector<uint32_t> merge_drafts(const Context& c, const Calibration& cal, const Graph& g, const std::vector<Draft>& drafts) {
    std::vector<uint32_t> owner(c.R);
    std::vector<double> leaves;
    for (uint32_t d = 0; d < drafts.size(); ++d) {
        leaves.push_back(double(drafts[d].clades.size()));
        for (auto& clade : drafts[d].clades) for (auto r : clade) owner[r] = d;
    }
    struct Cross { uint32_t a, b; float p; };
    std::vector<std::vector<Cross>> found(c.threads);
    #pragma omp parallel for schedule(static) num_threads(c.threads)
    for (size_t e = 0; e < c.aln.size(); ++e) {
        uint32_t x = c.rank_x(e), y = c.rank_y(e), a = owner[x], b = owner[y];
        if (a == b || g.cov[e] <= 0) continue;
        auto vetoed = [&](uint32_t r) {
            uint64_t m = c.mask(e,r);
            return 2*std::popcount(m&g.veto[r]) > std::popcount(m);
        };
        if (vetoed(x) || vetoed(y)) continue;
        double lam = std::clamp(cal.log_odds(c,e),-20.0,20.0);
        found[omp_get_thread_num()].push_back({std::min(a,b),std::max(a,b),float(1/(1+std::exp(lam)))});
    }
    std::vector<Cross> cross;
    for (auto& f : found) cross.insert(cross.end(),f.begin(),f.end());
    std::sort(cross.begin(),cross.end(),[](const Cross& s, const Cross& t) {
        return s.a != t.a ? s.a < t.a : s.b != t.b ? s.b < t.b : s.p > t.p;
    });
    std::vector<std::map<uint32_t,double>> sum(drafts.size());
    for (size_t i = 0, end; i < cross.size(); i = end) {
        const auto [a,b,p] = cross[i];
        double top = 0;
        for (end = i; end < cross.size() && cross[end].a == a && cross[end].b == b; ++end) if (end-i < 10) top += cross[end].p;
        sum[a][b] = sum[b][a] = top/double(std::min<size_t>(10,end-i))*leaves[a]*leaves[b];
    }
    return link_averages(std::move(sum),leaves,kMergeLimit,kMergedLeaves).labels();
}

// Copy numbers of every group, one row of species counts per group.
struct CopyTable {
    std::vector<uint8_t> copies;
    std::vector<uint32_t> species;  // per group: species with a copy
    size_t units = 0;               // trees with at least one group of several species
};
void count_copies(const std::vector<GeneTree>& trees, const std::vector<std::vector<uint32_t>>& cuts, uint32_t S, CopyTable& t) {
    for (size_t i = 0; i < trees.size(); ++i) {
        const size_t start = t.species.size(), end = start+1+*std::max_element(cuts[i].begin(),cuts[i].end());
        t.species.resize(end);
        t.copies.resize(end*S);
        for (size_t l = 0; l < cuts[i].size(); ++l) {
            uint8_t& n = t.copies[(start+cuts[i][l])*S+trees[i].species[l]];
            t.species[start+cuts[i][l]] += !n;
            n = uint8_t(std::min<uint32_t>(n+1,kCopies-1));
        }
        t.units += std::any_of(t.species.begin()+ptrdiff_t(start),t.species.end(),[](uint32_t x) { return x > 1; });
    }
}

// Expectation maximization for the loss and duplication rate of every species-tree branch, from
// lineages that enter a branch alone, and for the chance of an older paralog. Every tree was
// counted `draws` times.
void refine_history(Calibration& cal, const CopyTable& t, int draws) {
    const uint32_t S = cal.S, root = 2*S-2;
    auto& h = cal.history;
    std::map<std::vector<uint8_t>,double> kinds;
    double groups = 0;
    for (size_t k = 0; k < t.species.size(); ++k) if (t.species[k] > 1) {
        groups += 1.0/draws;
        if (t.species[k] > 2 || S < 4) kinds[{t.copies.begin()+ptrdiff_t(k*S),t.copies.begin()+ptrdiff_t((k+1)*S)}] += 1.0/draws;
    }
    h.old = std::clamp((groups-double(t.units)/draws+5*0.25)/(groups+5),0.05,0.60);
    using Row = std::array<double,kCopies>;
    std::vector<Row> like(root+1), out(root+1), inner(root+1);
    for (int round = 0; round < 4; ++round) {
        std::vector<std::array<double,kCopies>> seen(root+1);  // expected lineages by their number of copies below
        for (auto& [copies,weight] : kinds) {
            for (uint32_t v = 0; v < root; ++v) {
                Row& in = inner[v];
                in.fill(0);
                if (v < S) in[copies[v]] = 1;
                else for (uint32_t j = 0; j < kCopies; ++j) in[j] = like[cal.species.kid[v-S][0]][j]*like[cal.species.kid[v-S][1]][j];
                for (uint32_t k = 0; k < kCopies; ++k) {
                    like[v][k] = 0;
                    for (uint32_t j = 0; j < kCopies; ++j) like[v][k] += in[j]*h.step[(size_t(v)*kCopies+j)*kCopies+k];
                }
            }
            for (uint32_t v = root; v >= S; --v) {
                Row at{};  // probability of the rest of the tree given the copies at node v
                if (v == root) at[1] = 1;
                else for (uint32_t j = 0; j < kCopies; ++j) for (uint32_t k = 0; k < kCopies; ++k)
                    at[j] += out[v][k]*h.step[(size_t(v)*kCopies+j)*kCopies+k];
                auto [a,b] = cal.species.kid[v-S];
                for (uint32_t j = 0; j < kCopies; ++j) { out[a][j] = at[j]*like[b][j]; out[b][j] = at[j]*like[a][j]; }
            }
            for (uint32_t v = 0; v < root; ++v) {
                double total = 0;
                for (uint32_t k = 0; k < kCopies; ++k) total += out[v][k]*like[v][k];
                if (total <= 0) continue;
                for (uint32_t j = 0; j < kCopies; ++j)
                    seen[v][j] += weight*out[v][1]*h.step[(size_t(v)*kCopies+j)*kCopies+1]*inner[v][j]/total;
            }
        }
        double further = kPriorWeight*0.25, steps = kPriorWeight;
        for (uint32_t v = 0; v < root; ++v) {
            double several = 0;
            for (uint32_t j = 2; j < kCopies; ++j) {
                several += seen[v][j];
                further += (j-2)*seen[v][j];
                steps += (j-1)*seen[v][j];
            }
            const double alive = seen[v][1]+several;
            h.lost[v] = std::clamp((seen[v][0]+5*0.10)/(alive+seen[v][0]+5),0.01,0.60);
            h.more[v] = std::clamp((several+kPriorWeight*0.05)/(alive+kPriorWeight),0.01,0.80);
        }
        h.many = std::clamp(further/steps,0.02,0.80);
        h.prepare();
    }
}

// Measure how regular gene trees are, from trees with one clean split between the two root
// sides: the typical relative age of the root and its spread beyond sampling noise.
void refine_ages(Calibration& cal, const std::vector<GeneTree>& trees) {
    std::vector<double> age, noise;
    for (auto& g : trees) {
        const Walk w(g.tree);
        std::vector<uint32_t> ones(w.N);
        std::vector<double> reach(w.N);
        for (uint32_t v = 0; v < w.N; ++v) {
            if (v < w.n) { ones[v] = cal.species.side[g.species[v]] == 1; reach[v] = cal.species.reach[g.species[v]]; }
            else { auto [a,b] = g.tree.kid[v-w.n]; ones[v] = ones[a]+ones[b]; reach[v] = reach[a]+reach[b]; }
        }
        const uint32_t all = ones[w.N-1];
        if (all < 2 || w.n-all < 2) continue;
        for (uint32_t v = 0; v+1 < w.N; ++v) {
            if (w.count[v] != (ones[v] ? all : w.n-all) || (ones[v] && ones[v] != all)) continue;
            const double near = reach[v]/w.count[v], far = (reach[w.N-1]-reach[v])/(w.n-w.count[v]);
            auto rate = g.rate;
            const double span = g.geo.across[v];
            if (span > 0) {
                age.push_back(std::log(span/(quantile(rate,0.5)*(near+far))));
                noise.push_back(cal.noise(span,g.columns));
            }
            break;
        }
    }
    if (age.empty()) return;
    const double n = double(age.size()), center = quantile(age,0.5);
    for (auto& a : age) a = std::abs(a-center);
    const double sd = std::sqrt(std::max(0.0,std::pow(1.4826*quantile(age,0.5),2)-quantile(noise,0.5)));
    cal.root_age = std::exp(center*n/(n+kPriorWeight));
    cal.sigma_rate = std::clamp((n*sd+kPriorWeight*kRateSdPrior)/(n+kPriorWeight),0.15,0.50);
}

// Density of a measured age if the true age is uniform between lo and hi and its logarithm has
// this SD. One measurement in ten has twice the SD.
double smear(double a, double lo, double hi, double sd) {
    double sum = 0;
    for (auto [weight,s] : {std::pair{0.9,sd},std::pair{0.1,2*sd}}) {
        auto below = [&](double t) { return t <= 0 ? 0.0 : 0.5*std::erfc((s*s-std::log(t/a))/(s*std::sqrt(2.0))); };
        sum += weight*std::exp(s*s/2)*(below(hi)-below(lo))/(hi-lo);
    }
    return sum+1e-12;
}
double before_root(double a, double sd) {
    return 0.6*smear(a,1,1.6,sd)+0.3*smear(a,1.6,2.6,sd)+0.1*smear(a,2.6,6,sd);
}
double at_split(double a, double at, double sd) {  // speciation at a known age
    double sum = 0;
    for (auto [weight,s] : {std::pair{0.9,sd},std::pair{0.1,2*sd}})
        sum += weight*std::exp(-std::pow(std::log(a/at)/s,2)/2)/(a*s*2.5066282746310002);
    return sum+1e-12;
}
}

Geometry measure(const Tree& t, const std::vector<double>& d) {
    const Walk w(t);
    const uint32_t n = w.n, N = w.N;
    Geometry g{std::vector<double>(2*N),std::vector<double>(2*N),std::vector<double>(2*N),std::vector<double>(N)};
    // Distance sums: between the two parts of a node, among its leaves, from them to all leaves
    // and to all others.
    std::vector<double> cross(N), within(N), total(N), out(N);
    for (uint32_t v = 0; v < N; ++v) {
        if (v < n) total[v] = std::accumulate(&d[size_t(v)*n],&d[size_t(v)*n]+n,0.0);
        else {
            auto [a,b] = t.kid[v-n];
            for (uint32_t p = w.lo[a]; p < w.lo[a]+w.count[a]; ++p) for (uint32_t q = w.lo[b]; q < w.lo[b]+w.count[b]; ++q)
                cross[v] += d[size_t(w.leaf[p])*n+w.leaf[q]];
            total[v] = total[a]+total[b];
            within[v] = within[a]+within[b]+cross[v];
        }
        out[v] = total[v]-2*within[v];
        if (v < N-1) g.across[v] = out[v]/(double(w.count[v])*(n-w.count[v]));
    }
    auto place = [&](uint32_t e, double lr, double lp, double rp) {  // heights from three mean distances
        auto [l,r] = w.parts(e);
        g.left[e] = (lr+lp-rp)/2;
        g.right[e] = (lr+rp-lp)/2;
        g.depth[e] = (w.leaves(l)*g.left[e]+w.leaves(r)*g.right[e])/(w.leaves(l)+w.leaves(r));
    };
    for (uint32_t v = n; v+1 < N; ++v) {
        auto [a,b] = t.kid[v-n];
        double ca = w.count[a], cb = w.count[b], cu = n-w.count[v];
        double ab = cross[v]/(ca*cb), au = (out[a]-cross[v])/(ca*cu), bu = (out[b]-cross[v])/(cb*cu);
        place(v,ab,au,bu);
        place(a+N,bu,ab,au);
        place(b+N,au,ab,bu);
    }
    return g;
}

// ln odds above which joining l and r proteins raises the expected weighted pair F1. Each false
// pair counts 1/(l-1)+1/(r-1), and each true pair 1/(l+r-1).
double join_threshold(double l, double r) {
    auto t = [](double n) { return n >= 2 ? 1/(n-1) : 0.0; };
    return std::log(std::max(1.0,(l+r-1)*(t(l)+t(r))));
}

// Dynamic program over the directed subtrees. Each one knows its cheapest open group, which
// continues through the edge above it, and its lowest cost when all of its groups are final.
std::vector<uint32_t> cut_tree(const GeneTree& g, const Calibration& cal, std::optional<double> odds) {
    const Tree& t = g.tree;
    std::vector<uint32_t> out(t.n);
    if (t.n < 2) return out;
    const uint32_t S = cal.S, top_species = 2*S-2, words = (S+63)/64;
    const auto& sp = cal.species;
    const double old = -std::log(cal.history.old);
    const Walk w(t);
    const uint32_t n = w.n, N = w.N;
    struct Open {
        double cost;       // without that of the copy numbers of this unfinished group
        double size;       // proteins
        uint32_t lca;      // species-tree node of the group
        uint64_t parts;    // parts of the species tree with a member
        bool left, right;  // whether the group continues in the two subtrees
    };
    std::vector<Open> open(2*N);
    std::vector<uint8_t> copies(size_t(2*N)*S), closing(2*N);  // `closing`: a group ends at the top of the subtree
    std::vector<double> closed(2*N), rate(2*N), reach(2*N), buffer;
    std::vector<uint64_t> has(size_t(2*N)*words);              // species of each subtree
    for (uint32_t e = 0; e < 2*N; ++e) {
        if (e == N-1 || (e >= N && (e == 2*N-1 || w.parent[e-N] == N-1))) continue;
        buffer.clear();
        const uint32_t v = e < N ? e : e-N;
        for (uint32_t p = 0; p < n; ++p) if ((p >= w.lo[v] && p < w.lo[v]+w.count[v]) == (e < N)) {
            const uint32_t leaf = w.leaf[p], s = g.species[leaf];
            buffer.push_back(g.rate[leaf]);
            reach[e] += sp.reach[s]/w.leaves(e);
            has[size_t(e)*words+s/64] |= uint64_t(1)<<s%64;
        }
        rate[e] = quantile(buffer,0.5);
    }

    // Rate of a clade from its own depth: the height of its top node relative to the age of the
    // common ancestor of its species. Older duplications inside make it too high, so the mean
    // rate of the two parts is an upper limit. Clades of one species keep the rate of their leaves.
    std::vector<double> inner(2*N);  // 0 if unknown
    auto measure_rate = [&](uint32_t e) {
        const auto [l,r] = w.parts(e);
        uint32_t m = kNone;
        for (uint32_t s = 0; s < S; ++s) if (has[size_t(e)*words+s/64]>>s%64&1) m = m == kNone ? s : sp.lca[size_t(m)*(2*S-1)+s];
        const double own = sp.age[m] > 0.05 ? std::max(0.0,g.geo.depth[e])/(reach[e]*sp.age[m]*cal.root_age) : 0;
        double sum = 0, leaves = 0;
        for (auto x : {l,r}) if (inner[x] > 0) { sum += w.leaves(x)*std::log(inner[x]); leaves += w.leaves(x); }
        const double parts = leaves > 0 ? std::exp(sum/leaves) : 0;
        inner[e] = own > 0 && parts > 0 ? std::min(own,parts) : std::max(own,parts);
        if (inner[e] > 0) inner[e] = std::clamp(inner[e],0.25,4.0);
    };
    for (uint32_t v = n; v+1 < N; ++v) measure_rate(v);
    for (uint32_t v = N-1; v-- > 0;) if (w.parent[v] != N-1) measure_rate(v+N);
    auto own_rate = [&](uint32_t e) { return inner[e] > 0 ? inner[e] : rate[e]; };

    // Cost of duplicating somewhere between the root and each species-tree node. A duplication
    // below the root cannot span it, so at the root itself this only stands for tree errors.
    // Misplaced leaves look like duplications, which matters most on short branches. The average
    // rate over time therefore pulls on every branch without a burst.
    std::vector<double> event(2*S-1);
    double found = 0, time = 0;
    for (uint32_t v = top_species; v-- > 0;) {
        event[v] = event[sp.up[v]]+cal.history.more[v];
        found += std::min(cal.history.more[v],kBurst/2);
        time += sp.age[sp.up[v]]-sp.age[v];
    }
    event[top_species] = 0.3;
    for (uint32_t v = 0; v <= top_species; ++v) {
        const double own = std::clamp(event[v],0.01,0.9), usual = found/time*(v == top_species ? 0.5 : 1-std::min(sp.age[v],0.95));
        event[v] = -std::log(own)+kPull*std::max(0.0,1-own/kBurst)*std::log(own/usual);
    }

    // Age of a node, and the costs of uneven heights after a speciation, of uneven heights after
    // a duplication, and of a split before the root.
    struct Node { double age, sd, clock, uneven, cut; };
    auto weigh = [&](uint32_t l, uint32_t r, double left, double right) {
        Node j;
        const double pace = std::min(rate[l],rate[r])*cal.root_age, noise = cal.noise(std::max(0.0,left)+std::max(0.0,right),g.columns);
        const double a = std::max(0.01,left/(reach[l]*pace)), b = std::max(0.01,right/(reach[r]*pace));
        const double x = std::log(std::max(a,0.05)/std::max(b,0.05)), var = 2*cal.sigma_rate*cal.sigma_rate+noise;
        auto tail = [&](double y) { return 2.5*std::log1p(y*y/(4*var)); };
        j.age = std::clamp(std::min(a,b),0.01,6.0);
        j.sd = std::sqrt(cal.sigma_rate*cal.sigma_rate+noise);
        j.clock = tail(x);
        j.uneven = tail(x-std::log(own_rate(l)/own_rate(r)));  // one copy often evolves faster
        j.cut = -std::log(before_root(j.age,j.sd));
        return j;
    };
    auto common = [&](uint32_t l, uint32_t r) { return sp.lca[size_t(open[l].lca)*(2*S-1)+open[r].lca]; };
    auto join = [&](const Node& j, uint32_t l, uint32_t r) {
        const Open &a = open[l], &b = open[r];
        const uint32_t m = common(l,r);
        // A duplication dates from below the parent of m. If it looks younger than its species
        // allow, that only shows noise.
        const double low = m == top_species ? 0.5 : std::min(sp.age[m],0.95);
        const double later = smear(std::max(j.age,(1+low)/2),low,1,j.sd), at = std::max(0.02,sp.age[m]);
        const bool speciation = sp.doubtful[m] ? !(a.parts & b.parts) : m != a.lca && m != b.lca;
        double cost = speciation ? j.clock-std::log(0.9*at_split(std::max(j.age,at),at,j.sd)+0.1*later)
                                 : j.uneven-std::log(later)+event[m];
        // A group that spans the root cannot be older than the root, so the tree must be wrong.
        if (a.lca == top_species) cost -= std::log(w.err(l));
        if (b.lca == top_species) cost -= std::log(w.err(r));
        return cost+(odds ? *odds : join_threshold(a.size,b.size));
    };
    auto merge = [&](uint32_t l, uint32_t r, uint8_t* to) {
        for (uint32_t s = 0; s < S; ++s) to[s] = uint8_t(std::min<uint32_t>(copies[size_t(l)*S+s]+copies[size_t(r)*S+s],kCopies-1));
    };
    auto finish = [&](uint32_t e) {  // close the open group, if that is cheaper
        const double cost = open[e].cost+kTrust*cal.history.cost(sp,&copies[size_t(e)*S],nullptr)+old;
        if (cost < closed[e]) { closed[e] = cost; closing[e] = 1; }
    };
    std::vector<uint8_t> both(S);
    auto solve = [&](uint32_t e) {
        uint8_t* row = &copies[size_t(e)*S];
        if (e < n) {
            open[e] = {0,g.size[e],g.species[e],uint64_t(1)<<sp.part[g.species[e]],false,false};
            row[g.species[e]] = 1;
            closed[e] = kInf;
            finish(e);
            return;
        }
        const auto [l,r] = w.parts(e);
        const Node j = weigh(l,r,g.geo.left[e],g.geo.right[e]);
        const uint64_t* outside = has.data()+size_t(e < N ? w.above(e) : e-N)*words;
        double best = kInf;
        auto offer = [&](const Open& o, const uint8_t* counts) {
            const double cost = o.cost+kTrust*cal.history.cost(sp,counts,outside);  // the rest may lie outside
            if (cost < best) { best = cost; open[e] = o; std::copy_n(counts,S,row); }
        };
        // Closing one part while the other continues means that the tree misplaces the closed part.
        const double misplaced = j.uneven-std::log(kMixup*w.err(e))
                               -std::log(std::max(before_root(j.age,j.sd),smear(std::max(j.age,0.5),0,1,j.sd)));
        merge(l,r,both.data());
        offer({open[l].cost+open[r].cost+join(j,l,r),open[l].size+open[r].size,common(l,r),open[l].parts|open[r].parts,true,true},both.data());
        offer({open[l].cost+closed[r]+misplaced,open[l].size,open[l].lca,open[l].parts,true,false},&copies[size_t(l)*S]);
        offer({open[r].cost+closed[l]+misplaced,open[r].size,open[r].lca,open[r].parts,false,true},&copies[size_t(r)*S]);
        closed[e] = closed[l]+closed[r]+j.cut+j.uneven;
        finish(e);
    };
    for (uint32_t v = 0; v+1 < N; ++v) solve(v);
    for (uint32_t v = N-1; v-- > 0;) if (w.parent[v] != N-1) solve(v+N);

    double best = kInf;
    uint32_t root = 0;
    bool spans = false;  // whether one group continues across the root
    for (uint32_t v = 0; v+1 < N; ++v) {
        if (v == t.kid.back()[1]) continue;  // same edge as its sibling
        const uint32_t u = w.above(v);
        const auto h = root_heights(w,g.geo,v,reach[v]*rate[v],reach[u]*rate[u]);
        const Node j = weigh(v,u,h[0],h[1]);
        merge(v,u,both.data());
        const double apart = closed[v]+closed[u]+j.cut+j.uneven;
        const double joined = open[v].cost+open[u].cost+join(j,v,u)+old+kTrust*cal.history.cost(sp,both.data(),nullptr);
        if (std::min(apart,joined) < best) { best = std::min(apart,joined); root = v; spans = joined < apart; }
    }

    // Walk down from the root. A closed subtree starts a new group unless it is cut at its top.
    struct Task { uint32_t subtree; bool inside; uint32_t group; };
    uint32_t groups = spans;  // group 0 spans the root, if any does
    std::vector<Task> todo{{root,spans,0},{w.above(root),spans,0}};
    while (!todo.empty()) {
        auto [e,inside,group] = todo.back();
        todo.pop_back();
        if (!inside && closing[e]) { inside = true; group = groups++; }
        if (e < n) { out[e] = group; continue; }
        const auto [l,r] = w.parts(e);
        todo.push_back({l,inside && open[e].left,group});
        todo.push_back({r,inside && open[e].right,group});
    }
    return out;
}

Forest link_averages(std::vector<std::map<uint32_t,double>> sum, std::vector<double> size, double limit, double largest) {
    // Follow nearest neighbors until two groups are each other's nearest, and merge those.
    Forest set(sum.size());
    std::vector<uint32_t> todo(sum.size()), chain;
    std::iota(todo.begin(),todo.end(),0u);
    while (!todo.empty() || !chain.empty()) {
        if (chain.empty()) { chain.push_back(todo.back()); todo.pop_back(); }
        uint32_t x = chain.back(), y = kNone;
        const uint32_t before = chain.size() > 1 ? chain[chain.size()-2] : kNone;
        double near = limit;
        for (auto [j,total] : sum[x]) {
            const double mean = total/(size[x]*size[j]);
            if (size[x]+size[j] > largest || mean < near || (mean == near && y != kNone && j != before)) continue;
            near = mean;
            y = j;
        }
        if (y == kNone) chain.pop_back();  // merged already, or too far from every other group
        else if (y != before) chain.push_back(y);
        else {
            chain.resize(chain.size()-2);
            if (sum[x].size() > sum[y].size()) std::swap(x,y);
            for (auto [j,total] : sum[x]) if (j != y) {
                sum[j].erase(x);
                sum[j][y] = sum[y][j] += total;
            }
            sum[y].erase(x);
            sum[x].clear();
            size[y] += size[x];
            set.join(x,y);
            todo.push_back(y);
        }
    }
    return set;
}

void young_clades(const Context& c, const Calibration& cal, std::span<const uint32_t> members, std::vector<Group>& clades) {
    for (size_t b = 0, end; b < members.size(); b = end) {
        const uint32_t s = c.species(members[b]);
        for (end = b+1; end < members.size() && c.species(members[end]) == s; ++end) {}
        auto run = members.subspan(b,end-b);
        std::vector<std::map<uint32_t,double>> youth(run.size());  // 2 - age
        for (uint32_t i = 0; i < run.size() && run.size() > 1; ++i) for (auto e : c.hits_in(run[i],s)) {
            auto it = std::lower_bound(run.begin(),run.end(),c.partner(e,run[i]));
            if (it != run.end() && *it == c.partner(e,run[i]) && c.significant(e) && cal.age(c,e) < 2)
                youth[i][uint32_t(it-run.begin())] = 2-cal.age(c,e);
        }
        const auto label = link_averages(std::move(youth),std::vector<double>(run.size(),1),1.5,kInf).labels();
        const size_t start = clades.size();
        clades.resize(start+1+*std::max_element(label.begin(),label.end()));
        for (size_t i = 0; i < run.size(); ++i) clades[start+label[i]].push_back(run[i]);
    }
}

std::vector<uint32_t> flow_clusters(const Neighbors& adj, double inflation, int threads) {
    struct Cell { uint32_t row; float v; };
    using Column = std::vector<Cell>;
    // Keep the 96 largest entries, given as (-value, row), in row order and with sum 1.
    auto pack = [](std::vector<std::pair<double,uint32_t>>& top, Column& column) {
        if (top.size() > 96) {
            std::nth_element(top.begin(),top.begin()+96,top.end());
            top.resize(96);
        }
        std::sort(top.begin(),top.end(),[](auto& a, auto& b) { return a.second < b.second; });
        double total = 0;
        for (auto& x : top) total += x.first;
        column.clear();
        for (auto [v,i] : top) if (v/total > 1e-6) column.push_back({i,float(v/total)});
    };
    const uint32_t n = adj.size();
    std::vector<Column> m(n), next(n);
    std::vector<std::pair<double,uint32_t>> start;
    for (uint32_t j = 0; j < n; ++j) {
        start.assign(1,{adj[j].empty() ? -1 : 0,j});
        for (auto [i,w] : adj[j]) {
            start.push_back({-w,i});
            start[0].first = std::min(start[0].first,-double(w));
        }
        pack(start,m[j]);
    }
    for (int round = 0; round < 40 && n > 2; ++round) {
        float change = 0;
        #pragma omp parallel num_threads(threads) reduction(max:change) if(n > 512 && !omp_in_parallel())
        {
            std::vector<double> flow(n);
            std::vector<uint32_t> seen;
            std::vector<std::pair<double,uint32_t>> top;
            #pragma omp for schedule(dynamic,32)
            for (uint32_t j = 0; j < n; ++j) {
                seen.clear();
                top.clear();
                for (auto [k,v] : m[j]) for (auto [i,u] : m[k]) {
                    if (flow[i] == 0) seen.push_back(i);
                    flow[i] += double(u)*v;
                }
                for (auto i : seen) {
                    top.push_back({-std::pow(flow[i],inflation),i});
                    flow[i] = 0;
                }
                auto& column = next[j];
                pack(top,column);
                auto old = m[j].begin();
                for (auto [i,v] : column) {
                    for (; old != m[j].end() && old->row < i; ++old) change = std::max(change,old->v);
                    bool same = old != m[j].end() && old->row == i;
                    change = std::max(change,std::abs(v-(same ? old->v : 0)));
                    old += same;
                }
                for (; old != m[j].end(); ++old) change = std::max(change,old->v);
            }
        }
        m.swap(next);
        if (change < 1e-5f) break;
    }
    Forest set(n);
    for (uint32_t j = 0; j < n; ++j) {
        float high = 0;
        for (auto x : m[j]) high = std::max(high,x.v);
        for (auto x : m[j]) if (x.v >= 0.5f*high) set.join(j,x.row);
    }
    std::vector<uint32_t> label(n);
    for (uint32_t j = 0; j < n; ++j) label[j] = set.find(j);
    return label;
}

Partition resolve_groups(const Context& c, Calibration& cal, const Graph& g) {
    double clock = seconds();
    const auto drafts = draft_clusters(c,cal,g);
    report("stage4a-flow",clock);

    // Units in order of decreasing size. Every leaf clade is represented by its member with the
    // highest total score.
    const auto unit_of = merge_drafts(c,cal,g,drafts);
    std::vector<std::vector<const Group*>> clades(drafts.empty() ? 0 : 1+*std::max_element(unit_of.begin(),unit_of.end()));
    for (uint32_t d = 0; d < drafts.size(); ++d) for (auto& clade : drafts[d].clades) clades[unit_of[d]].push_back(&clade);
    std::stable_sort(clades.begin(),clades.end(),[](auto& a, auto& b) { return a.size() > b.size(); });
    Units u{std::vector<Group>(clades.size()),std::vector<uint32_t>(c.R,kNone),std::vector<uint32_t>(c.R)};
    #pragma omp parallel for schedule(dynamic,16) num_threads(c.threads)
    for (uint32_t k = 0; k < clades.size(); ++k) for (auto clade : clades[k]) {
        uint32_t leaf = clade->front();
        double best = -1;
        for (auto r : *clade) {
            double sum = 0;
            if (clade->size() > 1) for (auto e : c.hits(r)) if (g.cov[e] > 0) sum += cal.normalized_score(c,e);
            if (sum > best) { best = sum; leaf = r; }
        }
        u.owner[leaf] = k;
        u.index[leaf] = uint32_t(u.leaves[k].size());
        u.leaves[k].push_back(leaf);
    }
    report("stage4b-units",clock);

    const size_t multi = std::partition_point(clades.begin(),clades.end(),[](auto& k) { return k.size() > 1; })-clades.begin();
    std::vector<GeneTree> trees(multi);
    std::vector<std::vector<GeneTree>> replicates(multi);
    auto grow = [&](size_t k) {
        replicates[k] = grow_trees(c,cal,u,uint32_t(k));
        for (auto& tree : replicates[k]) for (auto clade : clades[k]) {
            double size = 0;
            for (auto r : *clade) size += c.copies[r];
            tree.size.push_back(size);
        }
        trees[k] = std::move(replicates[k].front());
        replicates[k].erase(replicates[k].begin());
    };
    // A unit with more than one thread's share of the leaves runs alone, with parallel loops inside.
    size_t left = 0, alone = 0;
    for (size_t k = 0; k < multi; ++k) left += clades[k].size();
    for (; alone < multi && clades[alone].size()*c.threads > left; ++alone) {
        left -= clades[alone].size();
        grow(alone);
    }
    #pragma omp parallel for schedule(dynamic) num_threads(c.threads)
    for (size_t k = alone; k < multi; ++k) grow(k);
    report("stage4c-trees",clock);

    // With one species there is no root, and every unit stays together.
    std::vector<std::vector<uint32_t>> cuts(multi);
    for (size_t k = 0; k < multi; ++k) cuts[k].assign(clades[k].size(),0);
    if (c.S > 1 && multi) {
        // The best cuts would count every doubtful duplication on the same side, and the rates would
        // drift that way. With odds drawn from the logistic distribution, a cut occurs as often as
        // its probability says.
        auto refine = [&](Calibration& m) {
            refine_ages(m,trees);
            const int draws = multi < 1000 ? 4 : 1;  // per tree
            for (int round = 0; round < 4; ++round) {
                CopyTable table;
                for (int draw = 0; draw < draws; ++draw) {
                    #pragma omp parallel for schedule(dynamic,4) num_threads(c.threads)
                    for (size_t k = 0; k < multi; ++k) {
                        const double part = std::fmod(double(k+1)*0.6180339887498949,1.0), u = std::clamp((draw+part)/draws,1e-6,1-1e-6);
                        cuts[k] = cut_tree(trees[k],m,std::log(u/(1-u)));
                    }
                    count_copies(trees,cuts,c.S,table);
                }
                refine_history(m,table,draws);
            }
        };
        // All roots with nearly the best score stay in play, each with its own rates. They share
        // the replicate trees, so a cut that only one doubtful root demands finds few votes.
        std::vector<uint32_t> roots(cal.roots.size());
        std::iota(roots.begin(),roots.end(),0u);
        std::stable_sort(roots.begin(),roots.end(),[&](uint32_t a, uint32_t b) { return cal.roots[a].score < cal.roots[b].score; });
        std::vector<Calibration> models;
        std::vector<double> share;  // cumulative
        for (auto v : roots) {
            const double gap = cal.roots[v].score-cal.roots[roots[0]].score;
            if (models.size() == kMaxRoots || gap >= kRootGap) break;
            models.push_back(cal);
            models.back().set_root(v);
            refine(models.back());
            share.push_back((share.empty() ? 0 : share.back())+std::exp(-gap));
        }
        cal = models[0];
        report("stage4d-root",clock);
        for (size_t m = 0; m < models.size(); ++m) {
            std::string side[2];
            for (uint32_t s = 0; s < c.S; ++s) side[models[m].species.side[s]-1] += " "+c.ds.species_names[s];
            std::fprintf(stderr,"  species root %.2f:%s |%s; D_root %.2f, root age %.2f, rate sd %.2f, old paralogs %.2f\n",
                         (share[m]-(m ? share[m-1] : 0))/share.back(),side[0].c_str(),side[1].c_str(),
                         models[m].D_root,models[m].root_age,models[m].sigma_rate,models[m].history.old);
        }
        #pragma omp parallel for schedule(dynamic,4) num_threads(c.threads)
        for (size_t k = 0; k < multi; ++k) {
            cuts[k] = cut_tree(trees[k],cal);
            const size_t trials = replicates[k].size();
            if (!trials) continue;
            std::vector<std::vector<uint32_t>> labels(2,cuts[k]);  // the tree of all columns counts twice
            for (size_t b = 0; b < trials; ++b) {
                const double at = (double(b)+0.5)/double(trials)*share.back();
                labels.push_back(cut_tree(replicates[k][b],models[size_t(std::upper_bound(share.begin(),share.end()-1,at)-share.begin())]));
            }
            cuts[k] = vote(labels);
        }
        report("stage4e-dp",clock);
    }

    Partition part{std::vector<uint32_t>(c.R),std::vector<uint32_t>(c.R)};
    uint32_t groups = 0;
    for (size_t k = 0; k < clades.size(); ++k) {
        uint32_t used = 1;
        for (size_t l = 0; l < clades[k].size(); ++l) {
            const uint32_t id = k < multi ? cuts[k][l] : 0;
            used = std::max(used,id+1);
            for (auto r : *clades[k][l]) { part.group[r] = groups+id; part.unit[r] = uint32_t(k); }
        }
        groups += used;
    }
    return part;
}

}  // namespace orthocrest::s25
