// Stage 3: architecture-aware orthology graph.
#include "stages25.hpp"
#include <bit>
#include <map>

namespace orthocrest::s25 {
namespace {
// Hits of one protein whose footprints chain together at 30% Jaccard overlap.
struct Bundle {
    uint64_t mask = 0;
    double admitted = 0, mass = 0;   // abundance-weighted aligned share: graph edges, all hits
    std::vector<uint32_t> edges;
    std::vector<uint32_t> partners;  // sorted
};

// Bundles in order of decreasing weight. Bundles with graph edges come first.
std::vector<Bundle> bundle_hits(const Context& c, uint32_t r, const std::vector<uint32_t>& hits,
                                const std::vector<float>& share, const std::vector<uint8_t>& admitted) {
    std::map<uint64_t,std::vector<uint32_t>> by_mask;
    for (auto e : hits) by_mask[c.mask(e,r)].push_back(e);
    std::vector<uint64_t> rest, chain, apart;
    for (auto& [m,edges] : by_mask) rest.push_back(m);
    std::vector<Bundle> out;
    while (!rest.empty()) {
        Bundle b;
        chain.assign(1,rest.back());
        rest.pop_back();
        for (size_t i = 0; i < chain.size(); ++i) {
            const uint64_t m = chain[i];
            apart.clear();
            for (auto o : rest) (std::popcount(m&o) >= 0.30*std::popcount(m|o) ? chain : apart).push_back(o);
            rest.swap(apart);
            b.mask |= m;
            for (auto e : by_mask[m]) {
                b.edges.push_back(e);
                b.partners.push_back(c.partner(e,r));
                b.mass += share[c.slot(e,r)];
                if (admitted[e]) b.admitted += share[c.slot(e,r)];
            }
        }
        std::sort(b.partners.begin(),b.partners.end());
        out.push_back(std::move(b));
    }
    std::stable_sort(out.begin(),out.end(),[](auto& a, auto& b) {
        return a.admitted != b.admitted ? a.admitted > b.admitted : a.mass > b.mass;
    });
    return out;
}

bool linked(const Context& c, const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
    if (a.size() > b.size()) return linked(c,b,a);
    for (auto r : a) for (auto e : c.hits(r))
        if (c.significant(e) && std::binary_search(b.begin(),b.end(),c.partner(e,r))) return true;
    return false;
}
}

BinWeights::BinWeights(const Context& c, uint32_t r) {
    std::array<uint32_t,64> n{};
    for (auto e : c.hits(r)) if (c.significant(e))
        for (uint64_t m = c.mask(e,r); m; m &= m-1) ++n[std::countr_zero(m)];
    auto covered = n;
    auto end = std::remove(covered.begin(),covered.end(),0u);
    double typical = 1;
    if (end != covered.begin()) {
        auto middle = covered.begin()+(end-covered.begin()-1)/2;
        std::nth_element(covered.begin(),middle,end);
        typical = *middle;
    }
    for (int b = 0; b < 64; ++b) total += w[b] = std::min(1.0,typical/std::max(1u,n[b]));
}

double BinWeights::share(uint64_t mask) const {
    double sum = 0;
    for (; mask; mask &= mask-1) sum += w[std::countr_zero(mask)];
    return sum/total;
}

Graph build_graph(const Context& c, const Calibration& cal) {
    const size_t E = c.aln.size();
    Graph g{{},std::vector<float>(E),std::vector<uint64_t>(c.R)};
    std::vector<float> share(2*E), lam(E);
    std::vector<uint8_t> near(2*E), ortholog(E), admitted(E), drop(2*E);

    // Per endpoint: weighted coverage, and membership in the near-best set of a species.
    #pragma omp parallel for schedule(dynamic,256) num_threads(c.threads)
    for (uint32_t r = 0; r < c.R; ++r) {
        BinWeights bins(c,r);
        auto all = c.hits(r);
        for (size_t b = 0, end; b < all.size(); b = end) {
            uint32_t s = c.species(c.partner(all[b],r));
            double best = 0;
            for (end = b; end < all.size() && c.species(c.partner(all[end],r)) == s; ++end)
                if (c.significant(all[end])) best = std::max(best,double(c.aln[all[end]].score));
            for (size_t i = b; i < end; ++i) {
                const auto& a = c.aln[all[i]];
                if (!c.significant(all[i])) continue;
                share[c.slot(all[i],r)] = float(bins.share(c.mask(all[i],r)));
                near[c.slot(all[i],r)] = a.score >= best-1.3*std::sqrt(8.0*a.aligned_len);
            }
        }
    }
    auto same_species = [&](uint32_t e) { return c.species(c.rank_x(e)) == c.species(c.rank_y(e)); };
    #pragma omp parallel for schedule(static) num_threads(c.threads)
    for (size_t e = 0; e < E; ++e) {
        if (!c.significant(e)) continue;
        g.cov[e] = float(std::clamp((std::min(share[2*e],share[2*e+1])-0.20)/0.30,0.0,1.0));
        lam[e] = float(std::clamp(cal.log_odds(c,e),-20.0,20.0));
        ortholog[e] = g.cov[e] > 0 && !same_species(e) && near[2*e] && near[2*e+1] && lam[e] <= 2;
    }

    // x is a co-ortholog of y if y is near-best for x and an ortholog of a young paralog of x.
    auto co_ortholog = [&](uint32_t e, uint32_t x) {
        uint32_t y = c.partner(e,x);
        if (!near[c.slot(e,x)]) return false;
        for (auto f : c.hits_in(y,c.species(x))) {
            if (!ortholog[f]) continue;
            uint32_t h = c.between(x,c.partner(f,y));
            if (h != kNone && g.cov[h] > 0 && lam[h] <= 0) return true;
        }
        return false;
    };
    std::vector<std::vector<uint32_t>> orthologs(c.R);  // sorted
    #pragma omp parallel for schedule(dynamic,256) num_threads(c.threads)
    for (uint32_t r = 0; r < c.R; ++r) for (auto e : c.hits(r)) if (ortholog[e]) orthologs[r].push_back(c.partner(e,r));
    auto shared_ortholog = [&](uint32_t x, uint32_t y) {
        for (auto a = orthologs[x].begin(), b = orthologs[y].begin(); a != orthologs[x].end() && b != orthologs[y].end();) {
            if (*a == *b) return true;
            *a < *b ? ++a : ++b;
        }
        return false;
    };
    #pragma omp parallel for schedule(dynamic,1024) num_threads(c.threads)
    for (size_t e = 0; e < E; ++e) {
        if (g.cov[e] <= 0) continue;
        uint32_t x = c.rank_x(e), y = c.rank_y(e);
        if (same_species(e))
            admitted[e] = g.cov[e] >= 0.5f && lam[e] <= 0 && (lam[e] <= -0.3f || shared_ortholog(x,y));
        else admitted[e] = ortholog[e] || co_ortholog(e,x) || co_ortholog(e,y);
    }

    // Bridge test: a protein that joins two unrelated neighbor sets through disjoint regions
    // keeps only the heavier one. All proteins decide on the same frozen set of hits.
    #pragma omp parallel for schedule(dynamic,64) num_threads(c.threads)
    for (uint32_t r = 0; r < c.R; ++r) {
        std::vector<uint32_t> covered;
        for (auto e : c.hits(r)) if (g.cov[e] > 0) covered.push_back(e);
        if (covered.size() < 2) continue;
        auto bundles = bundle_hits(c,r,covered,share,admitted);
        auto& keep = bundles[0];
        uint64_t rejected = 0;
        for (size_t i = 1; i < bundles.size(); ++i) {
            auto& b = bundles[i];
            int common = std::popcount(keep.mask&b.mask);
            int smaller = std::min(std::popcount(keep.mask),std::popcount(b.mask));
            if (common >= 0.30*smaller || linked(c,keep.partners,b.partners)) {
                keep.mask |= b.mask;
                std::vector<uint32_t> all;
                std::merge(keep.partners.begin(),keep.partners.end(),b.partners.begin(),b.partners.end(),
                           std::back_inserter(all));
                keep.partners.swap(all);
                continue;
            }
            for (auto e : b.edges) drop[c.slot(e,r)] = 1;
            rejected |= b.mask;
        }
        g.veto[r] = rejected&~keep.mask;
    }
    for (size_t e = 0; e < E; ++e) if (admitted[e] && !drop[2*e] && !drop[2*e+1])
        g.links.push_back({c.rank_x(e),c.rank_y(e),
                           float(cal.normalized_score(c,e)*g.cov[e]/(1+std::exp(double(lam[e]))))});
    return g;
}

}  // namespace orthocrest::s25
