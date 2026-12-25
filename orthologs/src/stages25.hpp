#pragma once
// Internal interface of stages 2-5. A "rank" is an index into Dataset::unique_reps.
#include "common.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <map>
#include <numeric>
#include <optional>
#include <span>

namespace orthocrest::s25 {

inline constexpr uint32_t kNone = UINT32_MAX;
inline constexpr float kSignificant = 1e-3f;  // E-value limit for homology evidence
inline constexpr double kRateSdPrior = 0.25;  // SD of ln(relative age) beyond sampling noise
inline constexpr uint32_t kCopies = 8;        // copy numbers 0..7 per lineage; 7 stands for 7 or more
inline constexpr double kRootGap = 1.5;       // roots this close to the best score count as possible

// Alignments seen from their endpoints. Hits are ordered by partner rank, so the hits
// of one protein in one species are contiguous.
struct Context {
    const Dataset& ds;
    const std::vector<Aln>& aln;
    int threads;
    uint32_t R, S;
    std::vector<uint64_t> first;         // hit list offsets per rank
    std::vector<uint32_t> incident;      // alignment ids
    std::vector<uint32_t> species_rank;  // first rank of each species
    std::vector<uint32_t> copies;        // identical proteins behind each rank

    Context(const Dataset& ds, const std::vector<Aln>& aln, int threads);
    const Protein& protein(uint32_t r) const { return ds.proteins[ds.unique_reps[r]]; }
    uint32_t species(uint32_t r) const { return protein(r).species; }
    uint32_t rank_x(uint32_t e) const { return ds.rep_rank[aln[e].x]; }
    uint32_t rank_y(uint32_t e) const { return ds.rep_rank[aln[e].y]; }
    uint32_t partner(uint32_t e, uint32_t r) const { return rank_x(e) == r ? rank_y(e) : rank_x(e); }
    size_t slot(uint32_t e, uint32_t r) const { return 2*size_t(e)+(rank_x(e) != r); }
    uint64_t mask(uint32_t e, uint32_t r) const { return rank_x(e) == r ? aln[e].mask_x : aln[e].mask_y; }
    bool significant(uint32_t e) const { return aln[e].evalue <= kSignificant; }
    std::span<const uint32_t> hits(uint32_t r) const {
        return {incident.data()+first[r], incident.data()+first[r+1]};
    }
    std::span<const uint32_t> hits_in(uint32_t r, uint32_t species) const;
    uint32_t between(uint32_t a, uint32_t b) const;  // alignment id or kNone
};

// Unrooted binary tree stored with an arbitrary root. Leaves are 0..n-1. Node v >= n has
// children kid[v-n] with smaller ids. Node 2n-2 is the arbitrary root.
struct Tree {
    uint32_t n = 0;
    std::vector<std::array<uint32_t,2>> kid;
    std::vector<double> len;  // edge above each node; the two root edges are halves of one edge
    std::vector<double> err;  // probability that the edge above each node is wrong
    uint32_t root() const { return 2*n-2; }
    std::vector<uint32_t> parents() const;
};
// Neighbor joining on an n x n matrix. With variances, reductions weight the closer child more.
Tree join_neighbors(uint32_t n, std::vector<double> d, std::vector<double> var = {});

// Neighbors and leaf intervals of a tree. Leaves below a node are contiguous in `leaf`.
// Directed subtree v holds the leaves below node v, and v+N holds all other leaves.
struct Walk {
    const Tree& t;
    uint32_t n, N;
    std::vector<uint32_t> parent, sibling, lo, count, leaf;
    explicit Walk(const Tree& tree);
    // Directed subtree on the far side of the edge above v.
    uint32_t above(uint32_t v) const { return parent[v] == N-1 ? sibling[v] : v+N; }
    std::array<uint32_t,2> parts(uint32_t e) const {
        if (e < N) return t.kid[e-n];
        return {sibling[e-N],above(parent[e-N])};
    }
    uint32_t leaves(uint32_t e) const { return e < N ? count[e] : n-count[e-N]; }
    double err(uint32_t e) const { return t.err[e < N ? e : e-N]; }
    double length(uint32_t v) const { return parent[v] == N-1 ? t.len[v]+t.len[sibling[v]] : t.len[v]; }
};

// Species tree below its root. Leaves are species, children precede parents, node 2S-2 is the root.
struct SpeciesTree {
    std::vector<uint32_t> up;
    std::vector<std::array<uint32_t,2>> kid;  // of node S+i
    std::vector<double> age;                  // 0 at the tips, 1 at the root
    std::vector<double> reach;                // path length from the root to each species
    std::vector<uint8_t> side;                // root side of each species, 1 or 2
    std::vector<uint32_t> lca;                // (2S-1) x (2S-1)
    std::vector<uint8_t> doubtful;            // the root, and every node between it and another possible root
    std::vector<uint8_t> part;                // per species: its part of the tree below the doubtful nodes
};

// Copy numbers of one orthogroup on the species tree. A lineage that enters a branch dies out
// with probability `lost`. Otherwise it leaves one copy with probability 1-more, and j > 1 copies
// with probability more (1-many) many^(j-2).
struct History {
    uint32_t S = 0;
    std::vector<double> lost, more;  // per species-tree node, for the branch above it
    double many = 0.25;              // chance of each copy beyond the second
    double old = 0.25;               // chance that a gene of the root ancestor had one more old paralog
    std::vector<double> step;        // [node][copies below][copies above]
    void prepare();                  // fill `step` from the rates
    // -ln P(copy numbers | one gene in the root ancestor). Species in `open` with no copy are unknown.
    double cost(const SpeciesTree& t, const uint8_t* copies, const uint64_t* open) const;
};

struct Calibration {
    uint32_t S = 0;
    std::vector<double> alpha, beta;    // ln score = alpha + beta * ln length, S x S
    std::vector<double> D;              // species distances, S x S
    Tree unrooted;
    struct Root {
        double score;  // -ln posterior, up to a constant
        double place;  // distance from the node below
    };
    std::vector<Root> roots;            // on the edge above each node of `unrooted`
    uint32_t root_edge = 0;             // node of `unrooted` below the species root
    SpeciesTree species;
    History history;
    std::vector<double> rho;            // relative evolutionary rate per rank
    double D_root = 1.0;                // mean distance across the species root
    double sigma_rate = kRateSdPrior;
    double root_age = 1.0;              // typical measured age of the root in regular gene trees

    void join_species();  // `unrooted` from D
    void set_root(uint32_t edge);
    // Sampling variance of ln(distance) over some columns.
    double noise(double d, double columns) const;
    double age_variance(double d, double columns) const { return sigma_rate*sigma_rate+noise(d,columns); }
    // Log-odds that a pair of this age diverged before the species root.
    double log_odds(double age, double variance) const;
    double distance(const Context& c, uint32_t e) const { return std::min(3.0,double(c.aln[e].dist)); }
    double age(const Context& c, uint32_t e, double rate) const;
    double age(const Context& c, uint32_t e) const { return age(c,e,std::max(rho[c.rank_x(e)],rho[c.rank_y(e)])); }
    double log_odds(const Context& c, uint32_t e, double rate) const;
    double log_odds(const Context& c, uint32_t e) const { return log_odds(c,e,std::max(rho[c.rank_x(e)],rho[c.rank_y(e)])); }
    double normalized_score(const Context& c, uint32_t e) const;
};
Calibration calibrate(const Context& c);

// Weight of 64 sequence bins. Bins hit more often than typical count less.
struct BinWeights {
    std::array<double,64> w;
    double total = 0;
    BinWeights(const Context& c, uint32_t r);
    double share(uint64_t mask) const;
};

struct Link { uint32_t a, b; float w; };
struct Graph {
    std::vector<Link> links;     // admitted edges between ranks
    std::vector<float> cov;      // weighted coverage factor per alignment
    std::vector<uint64_t> veto;  // bins of each rank whose hits the bridge test rejected
    bool vetoed(uint32_t rank, uint64_t mask) const {
        return 2*std::popcount(mask&veto[rank]) > std::popcount(mask);
    }
};
Graph build_graph(const Context& c, const Calibration& cal);

// Mean-distance geometry of a tree, per directed subtree.
struct Geometry {
    std::vector<double> left, right;  // mean height of the subtree's top node above its two parts
    std::vector<double> depth;        // mean height of that node above all leaves of the subtree
    std::vector<double> across;       // mean distance between the two sides of the edge above v
};
struct GeneTree {
    Tree tree;
    Geometry geo;
    double columns = 0;              // mean number of compared columns per leaf pair
    std::vector<uint32_t> species;   // per leaf
    std::vector<double> rate, size;  // per leaf: relative rate, number of proteins
};
Geometry measure(const Tree& t, const std::vector<double>& d);
double join_threshold(double l, double r);
// Orthogroup of every leaf: the tree root and the cuts with the lowest total cost. Every join
// needs the ln odds that `join_threshold` gives, or `odds` if set.
std::vector<uint32_t> cut_tree(const GeneTree& g, const Calibration& cal, std::optional<double> odds = {});

struct Forest {  // disjoint sets; the smallest member represents its set
    std::vector<uint32_t> up;
    explicit Forest(size_t n) : up(n) { std::iota(up.begin(),up.end(),0u); }
    uint32_t find(uint32_t x) {
        while (up[x] != x) x = up[x] = up[up[x]];
        return x;
    }
    void join(uint32_t a, uint32_t b) {
        a = find(a);
        b = find(b);
        up[std::max(a,b)] = std::min(a,b);
    }
    std::vector<uint32_t> labels() {  // consecutive set numbers in order of the smallest member
        std::vector<uint32_t> out(up.size());
        uint32_t sets = 0;
        for (uint32_t x = 0; x < up.size(); ++x) out[x] = find(x) == x ? sets++ : out[find(x)];
        return out;
    }
};

// Average linkage on sparse similarities: `sum[x][y]` is the total similarity between the members
// of x and y, which count `size` each. Two groups merge while their mean similarity is at least
// `limit` and their joint size at most `largest`.
Forest link_averages(std::vector<std::map<uint32_t,double>> sum, std::vector<double> size, double limit, double largest);
// Average-linkage groups of same-species paralogs whose mean relative age is at most 0.5, for
// members in rank order. Ages are capped at 2, which is also the age of a pair without a
// significant hit.
void young_clades(const Context& c, const Calibration& cal, std::span<const uint32_t> members,
                  std::vector<std::vector<uint32_t>>& clades);
// Flow clustering of one connected graph; returns a label per node.
std::vector<uint32_t> flow_clusters(const std::vector<std::vector<std::pair<uint32_t,float>>>& adj,
                                    double inflation, int threads);
// Stage 4: groups ranks by gene tree and refines the species root and all rates.
struct Partition { std::vector<uint32_t> group, unit; };  // per rank: group, and tree that decided it
Partition resolve_groups(const Context& c, Calibration& cal, const Graph& g);

struct Band {  // range of profile column minus residue; empty if low > high
    int low = 1, high = 0;
    bool empty() const { return low > high; }
};
// Local alignments of proteins to one profile, each inside its band if that is given and not
// empty. Without an alignment, `prof_to_seq` stays empty.
std::vector<ProfileHit> align_to_profile(const Context& c, std::span<const uint32_t> members, const Profile& prof, std::span<const Band> bands);
// Rows aligned to one member; keeps the columns that at least half of the members occupy.
// `bands` receives the position of every member on these columns.
Profile build_profile(const Context& c, std::span<const uint32_t> members, uint32_t center, std::vector<Band>* bands);
void rescue(const Context& c, const Calibration& cal, const Graph& graph, Partition& part);

inline double quantile(std::vector<double>& v, double p) {
    double at = p*double(v.size()-1);
    auto k = v.begin()+ptrdiff_t(at);
    std::nth_element(v.begin(),k,v.end());
    double low = *k, part = at-std::floor(at);
    return part > 0 ? low+part*(*std::min_element(k+1,v.end())-low) : low;
}

double seconds();                               // wall clock
void report(const char* stage, double& since);  // print the time since `since` and restart it

}  // namespace orthocrest::s25
