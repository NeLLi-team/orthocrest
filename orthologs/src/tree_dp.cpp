// Stage 4: draft clusters, gene trees, species-root refinement, exact root-and-cut search.
#include "stages25.hpp"
#include <bit>
#include <limits>
#include <map>
#include <omp.h>

namespace orthocrest::s25 {
namespace {
constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr uint32_t kMaxLeaves = 1500;
constexpr int kBlocks = 16;
constexpr double kMaxDistance = 4.0;
using Group = std::vector<uint32_t>;
using Neighbors = std::vector<std::vector<std::pair<uint32_t,float>>>;

// Neighbors and leaf intervals of a tree. Leaves below a node are contiguous in `leaf`.
struct Walk {
    const Tree& t;
    uint32_t n, N;
    std::vector<uint32_t> parent, sibling, lo, count, leaf;
    explicit Walk(const Tree& tree) :
        t(tree), n(t.n), N(2*n-1), parent(t.parents()), sibling(N,kNone), lo(N), count(N,1), leaf(n) {
        for (uint32_t v = n; v < N; ++v) {
            auto [a,b] = t.kid[v-n];
            count[v] = count[a]+count[b];
            sibling[a] = b;
            sibling[b] = a;
        }
        for (uint32_t v = N; v-- > n;) {
            auto [a,b] = t.kid[v-n];
            lo[a] = lo[v];
            lo[b] = lo[v]+count[a];
        }
        for (uint32_t v = 0; v < n; ++v) leaf[lo[v]] = v;
    }
    // Directed subtree on the far side of the edge above v.
    uint32_t above(uint32_t v) const { return parent[v] == N-1 ? sibling[v] : v+N; }
    std::array<uint32_t,2> parts(uint32_t e) const {
        if (e < N) return t.kid[e-n];
        return {sibling[e-N],above(parent[e-N])};
    }
    uint32_t leaves(uint32_t e) const { return e < N ? count[e] : n-count[e-N]; }
    double err(uint32_t e) const { return t.err[e < N ? e : e-N]; }
};

struct Sums {  // distance sums that determine every mean-distance quantity of a tree
    std::vector<double> cross, leaf;  // per internal node between its clades; per leaf to all others
    explicit Sums(uint32_t n) : cross(2*n-1), leaf(n) {}
    void add(uint32_t v, uint32_t i, uint32_t j, double d) {
        cross[v] += d;
        leaf[i] += d;
        leaf[j] += d;
    }
};

// Visit every leaf pair once, together with its lowest common node.
template<class F>
void each_pair(const Walk& w, F&& visit) {
    for (uint32_t v = w.n; v < w.N; ++v) {
        auto [a,b] = w.t.kid[v-w.n];
        for (uint32_t p = w.lo[a]; p < w.lo[a]+w.count[a]; ++p)
            for (uint32_t q = w.lo[b]; q < w.lo[b]+w.count[b]; ++q) visit(v,w.leaf[p],w.leaf[q]);
    }
}

Geometry geometry(const Walk& w, const Sums& s) {
    const uint32_t n = w.n, N = w.N;
    Geometry g{std::vector<double>(2*N),std::vector<double>(2*N),std::vector<double>(2*N),std::vector<double>(N)};
    std::vector<double> total(s.leaf), within(N), out(N);
    total.resize(N);
    for (uint32_t v = 0; v < N; ++v) {
        if (v >= n) {
            auto [a,b] = w.t.kid[v-n];
            total[v] = total[a]+total[b];
            within[v] = within[a]+within[b]+s.cross[v];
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
        auto [a,b] = w.t.kid[v-n];
        double ca = w.count[a], cb = w.count[b], cu = n-w.count[v];
        double ab = s.cross[v]/(ca*cb), au = (out[a]-s.cross[v])/(ca*cu), bu = (out[b]-s.cross[v])/(cb*cu);
        place(v,ab,au,bu);
        place(a+N,bu,ab,au);
        place(b+N,au,ab,bu);
    }
    return g;
}

double edge_length(const Walk& w, const Geometry& g, uint32_t v) {
    return g.across[v]-g.depth[v]-g.depth[w.above(v)];
}

// Heights of the two sides with the root on the edge above v, as balanced as the edge allows.
std::array<double,2> root_heights(const Walk& w, const Geometry& g, uint32_t v) {
    double span = std::max(0.0,g.across[v]);
    double low = std::max(0.0,g.depth[v]), high = span-std::max(0.0,g.depth[w.above(v)]);
    double h = low <= high ? std::clamp(span/2,low,high) : std::clamp((low+high)/2,0.0,span);
    return {h,span-h};
}

struct Comparison {
    int32_t score = 0, self_i = 0, self_j = 0, n = 0;
    void add(const Comparison& o, int sign) {
        score += sign*o.score;
        self_i += sign*o.self_i;
        self_j += sign*o.self_j;
        n += sign*o.n;
    }
    double distance() const {
        return std::min(kMaxDistance,double(compute_aln_distance(score,self_i,self_j,uint32_t(n))));
    }
};

// Informative residues of all leaves in the profile columns.
struct Rows {
    uint32_t columns = 0;
    std::vector<uint8_t> aa;  // one row per leaf, 20 = gap or uninformative
    std::array<Comparison,kBlocks> compare(uint32_t i, uint32_t j) const {
        // Each entry packs count, score + 4 and both self scores into 16-bit fields.
        static const auto table = [] {
            std::array<std::array<uint64_t,21>,21> t{};
            for (int a = 0; a < 20; ++a) for (int b = 0; b < 20; ++b)
                t[a][b] = 1u | uint64_t(BLOSUM62[a][b]+4)<<16 | uint64_t(BLOSUM62[a][a])<<32
                        | uint64_t(BLOSUM62[b][b])<<48;
            return t;
        }();
        std::array<Comparison,kBlocks> out;
        const uint8_t *x = aa.data()+size_t(i)*columns, *y = aa.data()+size_t(j)*columns;
        for (uint32_t b = 0; b < kBlocks; ++b) {
            uint64_t sum = 0;
            for (uint32_t k = b*columns/kBlocks; k < (b+1)*columns/kBlocks; ++k) sum += table[x[k]][y[k]];
            int n = int(sum&0xffff);
            out[b] = {int((sum>>16)&0xffff)-4*n,int((sum>>32)&0xffff),int(sum>>48),n};
        }
        return out;
    }
};

// Delete-one-block jackknife over the columns. An edge is wrong with probability Phi(-length/SE).
// Edges that rest on no resampled distance keep the prior error of 0.5.
template<class F>
void add_support(Tree& t, const Walk& w, const Geometry& full, F&& block_distances) {
    std::vector<Sums> sums(kBlocks,Sums(w.n));
    std::array<double,kBlocks> d;
    each_pair(w,[&](uint32_t v, uint32_t i, uint32_t j) {
        block_distances(i,j,d);
        for (int b = 0; b < kBlocks; ++b) sums[b].add(v,i,j,d[b]);
    });
    std::vector<double> mean(w.N), square(w.N);
    for (auto& s : sums) {
        auto g = geometry(w,s);
        for (uint32_t v = 0; v+1 < w.N; ++v) {
            double len = edge_length(w,g,v);
            mean[v] += len/kBlocks;
            square[v] += len*len;
        }
    }
    for (uint32_t v = w.n; v+1 < w.N; ++v) if (w.count[v] < w.n-1) {
        double var = std::max(0.0,square[v]-kBlocks*mean[v]*mean[v])*(kBlocks-1)/kBlocks;
        if (var < 1e-12) continue;
        double z = std::max(0.0,edge_length(w,full,v))/std::sqrt(var);
        t.err[v] = std::max(0.01,0.5*std::erfc(z/std::sqrt(2.0)));
    }
}

// Tree unit: leaves are ranks; index maps a leaf rank to its position in its unit.
struct Units {
    std::vector<Group> leaves;
    std::vector<uint32_t> owner, index;  // per rank; owner is kNone for ranks that are not leaves
};

GeneTree grow_tree(const Context& c, const Calibration& cal, const Units& u, uint32_t unit) {
    const auto& leaf = u.leaves[unit];
    const uint32_t n = leaf.size();
    GeneTree g;
    for (auto r : leaf) {
        g.species.push_back(c.species(r));
        g.rate.push_back(cal.rho[r]);
    }
    std::vector<uint32_t> known(size_t(n)*n,kNone);  // pairwise alignments inside the unit
    uint32_t center = 0;
    double best = -1;
    for (uint32_t i = 0; i < n; ++i) {
        double sum = 0;
        for (auto e : c.hits(leaf[i])) {
            uint32_t p = c.partner(e,leaf[i]);
            if (u.owner[p] != unit || !c.significant(e)) continue;
            known[size_t(i)*n+u.index[p]] = e;
            sum += cal.normalized_score(c,e);
        }
        if (sum > best) { best = sum; center = i; }
    }
    Rows rows;
    if (n >= 4) {
        Profile prof = build_profile(c,leaf,center);
        if (prof.length >= kBlocks && prof.length <= 60000) rows.columns = prof.length;
        rows.aa.assign(size_t(n)*rows.columns,AA_UNKNOWN);
        #pragma omp parallel for schedule(dynamic) num_threads(c.threads) if(n > 32 && !omp_in_parallel())
        for (uint32_t i = 0; i < n; ++i) {
            const auto& p = c.protein(leaf[i]);
            if (!rows.columns || uint64_t(p.length)*rows.columns > kMaxTraceCells) continue;
            auto hit = align_seq_to_profile(c.ds,p.id,prof,c.ds.total_residues,true);
            for (uint32_t k = 0; k < hit.prof_to_seq.size(); ++k)
                if (int at = hit.prof_to_seq[k]; at >= 0 && !c.ds.mask_pool[p.offset+at])
                    rows.aa[size_t(i)*rows.columns+k] = c.ds.seq_pool[p.offset+at];
        }
    }

    // Column distances, rescaled so that they agree with the calibrated pairwise distances.
    const int enough = std::max(1,int(std::min(30u,rows.columns/2)));
    std::vector<double> d(size_t(n)*n), var(size_t(n)*n), ratio;
    std::vector<bool> by_column(size_t(n)*n);
    for (uint32_t i = 0; i < n && rows.columns; ++i) for (uint32_t j = i+1; j < n; ++j) {
        Comparison all;
        for (auto& b : rows.compare(i,j)) all.add(b,1);
        if (all.n < enough) continue;
        size_t p = size_t(i)*n+j;
        by_column[p] = true;
        d[p] = all.distance();
        var[p] = all.n;
        if (known[p] != kNone && d[p] > 0.02 && c.aln[known[p]].dist > 0.02) ratio.push_back(c.aln[known[p]].dist/d[p]);
    }
    const double scale = ratio.size() < 3 ? 1 : std::clamp(quantile(ratio,0.5),0.5,2.0);
    std::vector<std::array<uint32_t,2>> missing;
    double sum_columns = 0, pairs = 0, widest = 0;
    for (uint32_t i = 0; i < n; ++i) for (uint32_t j = i+1; j < n; ++j) {
        size_t p = size_t(i)*n+j, q = size_t(j)*n+i;
        if (by_column[p]) d[p] = std::min(kMaxDistance,scale*d[p]);
        else if (known[p] != kNone) {
            d[p] = std::min(kMaxDistance,double(c.aln[known[p]].dist));
            var[p] = c.aln[known[p]].aligned_len;
        } else {
            missing.push_back({i,j});
            continue;
        }
        d[q] = d[p];
        widest = std::max(widest,d[p]);
        sum_columns += var[p];
        pairs += 1;
    }
    for (auto [i,j] : missing) {  // no shared evidence: as far apart as anything in the unit
        d[size_t(i)*n+j] = d[size_t(j)*n+i] = std::max(widest,2*cal.D_root);
        var[size_t(i)*n+j] = 10;
    }
    for (uint32_t i = 0; i < n; ++i) for (uint32_t j = i+1; j < n; ++j) {
        size_t p = size_t(i)*n+j;
        double sim = std::max(0.01,std::exp(-d[p]));
        var[p] = var[size_t(j)*n+i] = (1-sim)/(sim*std::max(1.0,var[p]));
    }
    g.columns = pairs > 0 ? sum_columns/pairs : 1;
    g.tree = join_neighbors(n,d,std::move(var));
    g.geo = measure(g.tree,d);
    if (n >= 4 && rows.columns) {
        Walk w(g.tree);
        add_support(g.tree,w,g.geo,[&](uint32_t i, uint32_t j, std::array<double,kBlocks>& out) {
            out.fill(d[size_t(i)*n+j]);
            if (!by_column[size_t(std::min(i,j))*n+std::max(i,j)]) return;
            auto blocks = rows.compare(i,j);
            Comparison all;
            for (auto& b : blocks) all.add(b,1);
            for (int b = 0; b < kBlocks; ++b) if (blocks[b].n && all.n > blocks[b].n) {
                auto rest = all;
                rest.add(blocks[b],-1);
                out[b] = std::min(kMaxDistance,scale*rest.distance());
            }
        });
    }
    return g;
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
    size_t big = 0;
    for (; big < parts.size() && parts[big].size() > 512; ++big) split(split,parts[big],1.5,out[big]);
    #pragma omp parallel for schedule(dynamic,16) num_threads(c.threads)
    for (size_t i = big; i < parts.size(); ++i) split(split,parts[i],1.5,out[i]);
    std::vector<Draft> all;
    for (auto& o : out) for (auto& d : o) all.push_back(std::move(d));
    return all;
}

// Merge drafts whose best cross alignments leave a fair chance of post-root divergence.
std::vector<uint32_t> merge_drafts(const Context& c, const Calibration& cal, const Graph& g, const std::vector<Draft>& drafts) {
    std::vector<uint32_t> owner(c.R);
    for (uint32_t d = 0; d < drafts.size(); ++d)
        for (auto& clade : drafts[d].clades) for (auto r : clade) owner[r] = d;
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
    auto by_pair = [](const Cross& s, const Cross& t) {
        return s.a != t.a ? s.a < t.a : s.b != t.b ? s.b < t.b : s.p > t.p;
    };
    std::sort(cross.begin(),cross.end(),by_pair);
    std::vector<Cross> links;
    for (size_t i = 0, end; i < cross.size(); i = end) {
        double sum = 0;
        for (end = i; end < cross.size() && cross[end].a == cross[i].a && cross[end].b == cross[i].b; ++end)
            if (end-i < 10) sum += cross[end].p;
        double mean = sum/double(std::min<size_t>(10,end-i));
        if (mean >= 0.15) links.push_back({cross[i].a,cross[i].b,float(mean)});
    }
    std::stable_sort(links.begin(),links.end(),[](auto& s, auto& t) { return s.p > t.p; });
    Forest unit(drafts.size());
    std::vector<uint32_t> leaves;
    for (auto& d : drafts) leaves.push_back(d.clades.size());
    for (auto [a,b,p] : links) {
        a = unit.find(a);
        b = unit.find(b);
        if (a == b || leaves[a]+leaves[b] > kMaxLeaves) continue;
        unit.join(a,b);
        leaves[std::min(a,b)] = leaves[a]+leaves[b];
    }
    std::vector<uint32_t> out(drafts.size());
    for (uint32_t d = 0; d < drafts.size(); ++d) out[d] = unit.find(d);
    return out;
}

// Choose the species root that explains gene trees with the fewest extra lineages.
void refine_root(Calibration& cal, const std::vector<GeneTree>& trees, int threads) {
    auto var = cal.root_variance;
    for (auto& v : var) v += 1e-4*cal.D_root*cal.D_root;  // no root is certain beyond 1% of the depth
    const double low = *std::min_element(var.begin(),var.end());
    double best = kInf;
    uint32_t choice = 0;
    auto trial = cal;
    for (uint32_t v = 0; v < var.size(); ++v) {
        if (var[v] > 4*low || v == cal.species.kid.back()[1]) continue;  // both root edges are one edge
        trial.set_root(v);
        int64_t extra = 0, informative = 0;
        #pragma omp parallel for schedule(dynamic,64) num_threads(threads) reduction(+:extra,informative)
        for (size_t i = 0; i < trees.size(); ++i) {
            const auto& g = trees[i];
            std::vector<uint8_t> color;
            for (auto s : g.species) color.push_back(trial.side[s]);
            auto ones = std::count(color.begin(),color.end(),1);
            if (ones < 2 || color.size()-ones < 2) continue;
            ++informative;
            extra += color_changes(g.tree,color)-1;
        }
        double score = std::log((double(extra)+1)/(double(informative)+2))+std::log(var[v]/low);
        if (score < best) { best = score; choice = v; }
    }
    cal.set_root(choice);
}

// Re-estimate the rate SD from trees with one clean split between the two root sides. These
// are the most regular trees, so the estimate can raise the prior but not lower it.
void refine_rate_sd(Calibration& cal, const std::vector<GeneTree>& trees) {
    std::vector<double> age, noise;
    for (auto& g : trees) {
        Walk w(g.tree);
        std::vector<uint32_t> ones(w.N);
        for (uint32_t v = 0; v < w.N; ++v)
            ones[v] = v < w.n ? cal.side[g.species[v]] == 1 : ones[g.tree.kid[v-w.n][0]]+ones[g.tree.kid[v-w.n][1]];
        const uint32_t all = ones[w.N-1];
        if (all < 2 || w.n-all < 2) continue;
        for (uint32_t v = 0; v+1 < w.N; ++v) {
            if (w.count[v] != (ones[v] ? all : w.n-all) || (ones[v] && ones[v] != all)) continue;
            auto h = root_heights(w,g.geo,v);
            auto rate = g.rate;
            double d = 2*std::min(h[0],h[1]), r = quantile(rate,0.5);
            if (d > 0) {
                age.push_back(std::log(d/(r*cal.D_root)));
                noise.push_back(cal.age_variance(d,g.columns)-cal.sigma_rate*cal.sigma_rate);
            }
            break;
        }
    }
    if (age.empty()) return;
    const double n = age.size(), center = quantile(age,0.5);
    for (auto& a : age) a = std::abs(a-center);
    double sd = 1.4826*quantile(age,0.5);
    sd = std::sqrt(std::max(0.0,sd*sd-quantile(noise,0.5)));
    cal.sigma_rate = std::clamp((n*sd+kPriorWeight*kRateSdPrior)/(n+kPriorWeight),kRateSdPrior,0.50);
}

// Re-estimate the loss probability: how often a lineage seen on one root side lacks the other.
void refine_loss(Calibration& cal, const std::vector<GeneTree>& trees, const std::vector<Cut>& cuts) {
    uint32_t width[3]{};
    for (auto s : cal.side) ++width[s];
    double lost = 0, seen = 0;
    for (size_t i = 0; i < trees.size(); ++i) {
        const auto& g = trees[i];
        uint32_t groups = 1+*std::max_element(cuts[i].group.begin(),cuts[i].group.end());
        if (groups < 2) continue;
        std::vector<uint8_t> mask(groups);
        std::vector<uint32_t> first(groups,kNone);
        std::vector<bool> several(groups);
        for (uint32_t l = 0; l < g.species.size(); ++l) {
            uint32_t k = cuts[i].group[l];
            mask[k] |= cal.side[g.species[l]];
            if (first[k] == kNone) first[k] = g.species[l];
            else if (first[k] != g.species[l]) several[k] = true;
        }
        if (std::find(mask.begin(),mask.end(),3) == mask.end()) continue;
        for (uint32_t k = 0; k < groups; ++k) if (several[k]) for (int s : {1,2}) if ((mask[k]&s) && width[s] > 1) {
            seen += 1;
            lost += mask[k] != 3;
        }
    }
    cal.q = std::clamp((lost+kPriorWeight*kLossPrior)/(seen+kPriorWeight),0.02,0.50);
}
}

Geometry measure(const Tree& t, const std::vector<double>& d) {
    Walk w(t);
    Sums s(t.n);
    each_pair(w,[&](uint32_t v, uint32_t i, uint32_t j) { s.add(v,i,j,d[size_t(i)*t.n+j]); });
    return geometry(w,s);
}

// Minimum number of color changes on an unrooted tree with leaves colored 1 or 2.
uint32_t color_changes(const Tree& t, std::span<const uint8_t> color) {
    std::vector<uint8_t> set(color.begin(),color.end());
    uint32_t changes = 0;
    for (auto [a,b] : t.kid) {
        uint8_t common = set[a]&set[b];
        changes += !common;
        set.push_back(common ? common : set[a]|set[b]);
    }
    return changes;
}

// ln P(species of two sister clades | duplication before the root) - ln P(same | later event).
// Sets are 1, 2 or 3 (both sides). After the root no clade below a join can hold both sides, so
// each such clade needs a tree error; err is their joint probability, and its square root allows
// for errors that occur together. Independent lineages usually share species on a common side.
// Most later nodes are speciations, which do not.
double side_log_ratio(int a, int b, bool shared, double q, double err) {
    const double one = q/(1+q), both = (1-q)/(1+q);
    double before = (a == b ? 1 : 2)*(a == 3 ? both : one)*(b == 3 ? both : one);
    double after = a == 3 || b == 3 ? std::sqrt(err) : a == b ? 0.25 : 0.5;
    if (a&b) {
        before *= shared ? 1-kMixup : kMixup;
        after *= shared ? kMixup : 1-kMixup;
    }
    return std::log(before/after);
}

// ln posterior odds below which joining l and r proteins raises the expected weighted pair F1.
double join_threshold(double l, double r) {
    auto t = [](double n) { return n >= 2 ? 1/(n-1) : 0.0; };
    return std::log(kTargetF1/(2-kTargetF1)*std::max(1.0,(l+r-1)*(t(l)+t(r))));
}

// Exact minimum over all roots and all sets of cut edges. A subtree is closed when its groups
// are final, or open when one group with side set 1, 2 or 3 continues through the edge above it.
Cut cut_tree(const GeneTree& g, const Calibration& cal) {
    const Tree& t = g.tree;
    Cut out;
    out.group.assign(t.n,0);
    if (t.n < 2) return out;
    Walk w(t);
    const uint32_t n = w.n, N = w.N, words = (cal.S+63)/64;
    struct Cell {
        std::array<double,4> open{kInf,kInf,kInf,kInf};
        std::array<std::array<uint8_t,2>,4> how{};  // per set: sets taken from both parts, 0 = closed
        double closed = 0;
        uint8_t state = 0;  // side set of the group that spans the subtree root, 0 if cut there
    };
    std::vector<Cell> cell(2*N);
    std::vector<double> rate(2*N), size(2*N), buffer;
    std::vector<uint64_t> has(size_t(2*N)*words), first(words);  // species of each subtree; side 1
    for (uint32_t s = 0; s < cal.S; ++s) first[s/64] |= uint64_t(cal.side[s] == 1)<<s%64;
    for (uint32_t e = 0; e < 2*N; ++e) {
        if (e == N-1 || (e >= N && (e == 2*N-1 || w.parent[e-N] == N-1))) continue;
        buffer.clear();
        const uint32_t v = e < N ? e : e-N;
        for (uint32_t p = 0; p < n; ++p) if ((p >= w.lo[v] && p < w.lo[v]+w.count[v]) == (e < N)) {
            buffer.push_back(g.rate[w.leaf[p]]);
            size[e] += g.size[w.leaf[p]];
            has[size_t(e)*words+g.species[w.leaf[p]]/64] |= uint64_t(1)<<g.species[w.leaf[p]]%64;
        }
        rate[e] = quantile(buffer,0.5);
    }
    // Offer all ways to join the open groups of parts l and r at a node with these heights.
    auto join = [&](uint32_t l, uint32_t r, double left, double right, auto&& offer) {
        double age = cal.log_odds(2*std::max(0.0,std::min(left,right)),std::min(rate[l],rate[r]),g.columns);
        double fixed = std::clamp(age,-kAgeLimit,kAgeLimit)+join_threshold(size[l],size[r]);
        int shared = 0;  // root sides with a species that both parts contain
        for (uint32_t k = 0; k < words; ++k) {
            uint64_t both = has[size_t(l)*words+k]&has[size_t(r)*words+k];
            shared |= int((both&first[k]) != 0)|int((both&~first[k]) != 0)<<1;
        }
        for (int a = 1; a <= 3; ++a) for (int b = 1; b <= 3; ++b) {
            double open = cell[l].open[a]+cell[r].open[b];
            double err = (a == 3 ? w.err(l) : 1)*(b == 3 ? w.err(r) : 1);
            if (open < kInf) offer(open+fixed+side_log_ratio(a,b,a&b&shared,cal.q,err),a,b);
        }
    };
    // Every node costs its deviation from a clock, whether or not its parts are joined.
    auto imbalance = [&](double left, double right) {
        left = std::max(0.02,left);
        right = std::max(0.02,right);
        double ratio = std::log(left/right);
        return ratio*ratio/(2*cal.age_variance(left+right,g.columns));
    };
    auto solve = [&](uint32_t e) {
        Cell& c = cell[e];
        if (e < n) {
            c.state = cal.side[g.species[e]];
            c.open[c.state] = 0;
            return;
        }
        auto [l,r] = w.parts(e);
        auto offer = [&](double cost, int a, int b) {
            if (cost < c.open[a|b]) { c.open[a|b] = cost; c.how[a|b] = {uint8_t(a),uint8_t(b)}; }
        };
        join(l,r,g.geo.left[e],g.geo.right[e],offer);
        // Closing one part while the other continues means that the tree misplaces the closed part.
        const double misplaced = -std::log(kMixup*w.err(e));
        for (int s = 1; s <= 3; ++s) {
            offer(cell[l].open[s]+cell[r].closed+misplaced,s,0);
            offer(cell[l].closed+cell[r].open[s]+misplaced,0,s);
        }
        c.closed = cell[l].closed+cell[r].closed;
        for (int s = 1; s <= 3; ++s) if (c.open[s] < c.closed) { c.closed = c.open[s]; c.state = uint8_t(s); }
        const double clock = imbalance(g.geo.left[e],g.geo.right[e]);
        c.closed += clock;
        for (auto& cost : c.open) cost += clock;
    };
    for (uint32_t v = 0; v+1 < N; ++v) solve(v);
    for (uint32_t v = N-1; v-- > 0;) if (w.parent[v] != N-1) solve(v+N);

    out.cost = kInf;
    std::array<uint8_t,2> top{};
    for (uint32_t v = 0; v+1 < N; ++v) {
        if (v == t.kid.back()[1]) continue;  // same edge as its sibling
        const uint32_t u = w.above(v);
        auto h = root_heights(w,g.geo,v);
        const double clock = imbalance(h[0],h[1]);
        auto offer = [&](double cost, int a, int b) {
            if (cost+clock < out.cost) { out.cost = cost+clock; out.root = v; top = {uint8_t(a),uint8_t(b)}; }
        };
        offer(cell[v].closed+cell[u].closed,0,0);
        join(v,u,h[0],h[1],offer);
    }

    // Walk down from the root. A closed subtree starts a new group unless it is cut at its top.
    struct Task { uint32_t subtree; uint8_t state; uint32_t group; };
    uint32_t groups = top[0] != 0;  // group 0 spans the root, if any does
    std::vector<Task> todo{{out.root,top[0],0},{w.above(out.root),top[1],0}};
    while (!todo.empty()) {
        auto [e,state,group] = todo.back();
        todo.pop_back();
        if (!state && (state = cell[e].state)) group = groups++;
        if (e < n) { out.group[e] = group; continue; }
        auto [l,r] = w.parts(e);
        auto [a,b] = cell[e].how[state];
        todo.push_back({l,a,group});
        todo.push_back({r,b,group});
    }
    return out;
}

void young_clades(const Context& c, const Calibration& cal, std::span<const uint32_t> members, std::vector<Group>& clades) {
    for (size_t b = 0, end; b < members.size(); b = end) {
        const uint32_t s = c.species(members[b]);
        for (end = b+1; end < members.size() && c.species(members[end]) == s; ++end) {}
        auto run = members.subspan(b,end-b);
        const uint32_t k = run.size();
        std::vector<std::map<uint32_t,double>> youth(k);  // sum of 2 - age over the pairs between two groups
        std::vector<double> size(k,1);
        for (uint32_t i = 0; i < k && k > 1; ++i) for (auto e : c.hits_in(run[i],s)) {
            auto it = std::lower_bound(run.begin(),run.end(),c.partner(e,run[i]));
            if (it != run.end() && *it == c.partner(e,run[i]) && c.significant(e) && cal.age(c,e) < 2)
                youth[i][uint32_t(it-run.begin())] = 2-cal.age(c,e);
        }
        // Follow nearest neighbors until two groups are each other's nearest, and merge those.
        Forest set(k);
        std::vector<uint32_t> todo(k), chain;
        std::iota(todo.begin(),todo.end(),0u);
        while (!todo.empty() || !chain.empty()) {
            if (chain.empty()) { chain.push_back(todo.back()); todo.pop_back(); }
            uint32_t x = chain.back(), y = kNone;
            const uint32_t before = chain.size() > 1 ? chain[chain.size()-2] : kNone;
            double near = 1.5;
            for (auto [j,sum] : youth[x])
                if (double mean = sum/(size[x]*size[j]); mean > near || (mean == near && (y == kNone || j == before))) {
                    near = mean;
                    y = j;
                }
            if (y == kNone) chain.pop_back();  // merged already, or too old for every other group
            else if (y != before) chain.push_back(y);
            else {
                chain.resize(chain.size()-2);
                if (youth[x].size() > youth[y].size()) std::swap(x,y);
                for (auto [j,sum] : youth[x]) if (j != y) {
                    youth[j].erase(x);
                    youth[j][y] = youth[y][j] += sum;
                }
                youth[y].erase(x);
                youth[x].clear();
                size[y] += size[x];
                set.join(x,y);
                todo.push_back(y);
            }
        }
        const size_t start = clades.size();
        std::vector<uint32_t> id(k,kNone);
        for (uint32_t i = 0; i < k; ++i) {
            uint32_t root = set.find(i);
            if (id[root] == kNone) { id[root] = uint32_t(clades.size()-start); clades.emplace_back(); }
            clades[start+id[root]].push_back(run[i]);
        }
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
    auto drafts = draft_clusters(c,cal,g);
    auto unit_of = merge_drafts(c,cal,g,drafts);

    // Every leaf clade is represented by its member with the highest total score.
    Units u{{},std::vector<uint32_t>(c.R,kNone),std::vector<uint32_t>(c.R)};
    std::vector<std::vector<const Group*>> clades;
    std::vector<uint32_t> unit_id(drafts.size(),kNone);
    for (uint32_t d = 0; d < drafts.size(); ++d) {
        uint32_t& id = unit_id[unit_of[d]];
        if (id == kNone) { id = uint32_t(clades.size()); clades.emplace_back(); }
        for (auto& clade : drafts[d].clades) clades[id].push_back(&clade);
    }
    std::stable_sort(clades.begin(),clades.end(),[](auto& a, auto& b) { return a.size() > b.size(); });
    u.leaves.resize(clades.size());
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

    const size_t multi = std::partition_point(clades.begin(),clades.end(),[](auto& k) { return k.size() > 1; })-clades.begin();
    std::vector<GeneTree> trees(multi);
    auto grow = [&](size_t k) {
        trees[k] = grow_tree(c,cal,u,uint32_t(k));
        for (auto clade : clades[k]) {
            double size = 0;
            for (auto r : *clade) size += c.copies[r];
            trees[k].size.push_back(size);
        }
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
    std::vector<Cut> cuts(multi);
    auto cut_all = [&] {
        #pragma omp parallel for schedule(dynamic,16) num_threads(c.threads)
        for (size_t k = 0; k < multi; ++k) cuts[k] = cut_tree(trees[k],cal);
    };
    if (c.S > 2 && multi) {
        refine_root(cal,trees,c.threads);
        refine_rate_sd(cal,trees);
        cut_all();
        refine_loss(cal,trees,cuts);
    }
    cut_all();

    Partition part{std::vector<uint32_t>(c.R),std::vector<uint32_t>(c.R)};
    uint32_t groups = 0;
    for (size_t k = 0; k < clades.size(); ++k) {
        uint32_t used = 1;
        for (size_t l = 0; l < clades[k].size(); ++l) {
            uint32_t id = k < multi ? cuts[k].group[l] : 0;
            used = std::max(used,id+1);
            for (auto r : *clades[k][l]) { part.group[r] = groups+id; part.unit[r] = uint32_t(k); }
        }
        groups += used;
    }
    return part;
}

}  // namespace orthocrest::s25
