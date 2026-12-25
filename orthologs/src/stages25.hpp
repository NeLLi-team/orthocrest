#pragma once
// Internal interface of stages 2-5. A "rank" is an index into Dataset::unique_reps.
#include "common.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <span>

namespace orthocrest::s25 {

inline constexpr uint32_t kNone = UINT32_MAX;
inline constexpr float kSignificant = 1e-3f;  // E-value limit for homology evidence
inline constexpr double kLossPrior = 0.15;    // chance that a lineage lost one whole root side
inline constexpr double kRateSdPrior = 0.20;  // SD of ln(relative age) beyond sampling noise
inline constexpr double kPriorWeight = 30.0;  // pseudo-observations behind both priors
inline constexpr double kTargetF1 = 0.895;    // F1 level that sets the join threshold
inline constexpr double kMixup = 0.10;        // chance of an exception to the expected species pattern
inline constexpr double kAgeLimit = 1.5;      // bound on the age evidence of a single tree node
inline constexpr uint64_t kMaxTraceCells = 64000000;  // larger alignments keep only stage 1 evidence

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

struct Calibration {
    uint32_t S = 0;
    std::vector<double> alpha, beta;    // ln score = alpha + beta * ln length, S x S
    std::vector<double> D;              // species distances, S x S
    Tree species;
    std::vector<double> root_variance;  // root-to-tip variance with the root above each node
    std::vector<uint8_t> side;          // root side of each species, 1 or 2
    std::vector<double> rho;            // relative evolutionary rate per rank
    double D_root = 1.0;                // mean distance across the species root
    double sigma_rate = kRateSdPrior, q = kLossPrior;

    void set_root(uint32_t node);
    double age_variance(double d, double columns) const;
    // Log-odds that a divergence predates the species root; zero at sqrt(1.5) root ages.
    double log_odds(double d, double rate, double columns) const;
    double age(const Context& c, uint32_t e) const;
    double log_odds(const Context& c, uint32_t e) const;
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
};
Graph build_graph(const Context& c, const Calibration& cal);

// Mean-distance geometry of a tree. Directed subtree v holds the leaves below node v and
// subtree v+N (N = 2n-1) holds all other leaves.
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
uint32_t color_changes(const Tree& t, std::span<const uint8_t> color);
double side_log_ratio(int a, int b, bool shared, double q, double err);
double join_threshold(double l, double r);
struct Cut { double cost = 0; uint32_t root = 0; std::vector<uint32_t> group; };
Cut cut_tree(const GeneTree& g, const Calibration& cal);

// Average-linkage groups of same-species paralogs whose mean relative age is at most 0.5, for
// members in rank order. Ages are capped at 2, which is also the age of a pair without a
// significant hit.
void young_clades(const Context& c, const Calibration& cal, std::span<const uint32_t> members,
                  std::vector<std::vector<uint32_t>>& clades);
// Flow clustering of one connected graph; returns a label per node.
std::vector<uint32_t> flow_clusters(const std::vector<std::vector<std::pair<uint32_t,float>>>& adj,
                                    double inflation, int threads);
// Stage 4: groups ranks by gene tree and refines the species root, loss rate and rate SD.
struct Partition { std::vector<uint32_t> group, unit; };  // per rank: group, and tree that decided it
Partition resolve_groups(const Context& c, Calibration& cal, const Graph& g);

// Rows aligned to one member; keeps the columns that at least half of the members occupy.
Profile build_profile(const Context& c, std::span<const uint32_t> members, uint32_t center);
void rescue(const Context& c, const Calibration& cal, Partition& part);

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
};

inline double quantile(std::vector<double>& v, double p) {
    double at = p*double(v.size()-1);
    auto k = v.begin()+ptrdiff_t(at);
    std::nth_element(v.begin(),k,v.end());
    double low = *k, part = at-std::floor(at);
    return part > 0 ? low+part*(*std::min_element(k+1,v.end())-low) : low;
}

}  // namespace orthocrest::s25
