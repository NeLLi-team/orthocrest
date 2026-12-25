// Stage 5: profile rescue against frozen groups, and the driver for stages 2-5.
#include "stages25.hpp"
#include <omp.h>

namespace orthocrest {
namespace s25 {
namespace {
constexpr double kLambda = 0.267, kUngappedLambda = 0.3176;  // per BLOSUM62 score unit
constexpr uint8_t kGap = 255;

// P(a | b): residue frequencies expected next to residue b under the substitution matrix.
const std::array<std::array<double,20>,20>& conditional() {
    static const auto table = [] {
        std::array<std::array<double,20>,20> t{};
        for (int b = 0; b < 20; ++b) {
            double total = 0;
            for (int a = 0; a < 20; ++a) total += t[b][a] = AA_BG_FREQ[a]*std::exp(kUngappedLambda*BLOSUM62[b][a]);
            for (auto& p : t[b]) p /= total;
        }
        return t;
    }();
    return table;
}
}

Profile build_profile(const Context& c, std::span<const uint32_t> members, uint32_t center) {
    const auto& mid = c.protein(members[center]);
    const uint32_t L = mid.length, n = members.size();
    std::vector<uint8_t> rows(size_t(n)*L,kGap);
    auto residue = [&](const Protein& p, uint32_t i) {
        return c.ds.mask_pool[p.offset+i] ? AA_UNKNOWN : c.ds.seq_pool[p.offset+i];
    };
    #pragma omp parallel for schedule(dynamic) num_threads(c.threads) if(n > 32 && !omp_in_parallel())
    for (uint32_t i = 0; i < n; ++i) {
        const auto& p = c.protein(members[i]);
        uint8_t* row = rows.data()+size_t(i)*L;
        if (i == center) for (uint32_t k = 0; k < L; ++k) row[k] = residue(mid,k);
        else if (uint64_t(p.length)*L <= kMaxTraceCells) {
            auto a = align_pair_exact(c.ds,mid.id,p.id,true,true);
            for (auto [x,y] : a.trace) row[x] = residue(p,y);
        }
    }

    // Keep columns that half of the members occupy, and weight members by how rare their
    // residues are in those columns.
    std::vector<uint32_t> kept;
    std::vector<double> weight(n);
    double kinds = 0;
    for (uint32_t k = 0; k < L; ++k) {
        std::array<uint32_t,20> count{};
        uint32_t occupied = 0;
        for (uint32_t i = 0; i < n; ++i) {
            uint8_t a = rows[size_t(i)*L+k];
            occupied += a != kGap;
            if (a < 20) ++count[a];
        }
        auto distinct = 20-std::count(count.begin(),count.end(),0u);
        if (2*occupied < n || !distinct) continue;
        kept.push_back(k);
        kinds += double(distinct);
        for (uint32_t i = 0; i < n; ++i)
            if (uint8_t a = rows[size_t(i)*L+k]; a < 20) weight[i] += 1/double(distinct*count[a]);
    }

    // Log-odds scores from weighted counts plus substitution-matrix pseudocounts.
    Profile prof;
    prof.length = kept.size();
    prof.scores.assign(kept.size()*AA_ALPHABET,-1);
    const double observed = kept.empty() ? 0 : kinds/double(kept.size())-1, pseudo = 10;
    for (size_t k = 0; k < kept.size(); ++k) {
        std::array<double,20> f{};
        double total = 0, self = 0;
        for (uint32_t i = 0; i < n; ++i) if (uint8_t a = rows[size_t(i)*L+kept[k]]; a < 20) {
            f[a] += weight[i];
            total += weight[i];
        }
        for (int a = 0; a < 20; ++a) {
            double expected = 0;
            for (int b = 0; b < 20; ++b) expected += f[b]/total*conditional()[b][a];
            double p = (observed*f[a]/total+pseudo*expected)/(observed+pseudo);
            auto s = std::lround(std::log(p/AA_BG_FREQ[a])/kUngappedLambda);
            prof.scores[k*AA_ALPHABET+a] = int16_t(s);
            self += f[a]/total*double(s);
        }
        prof.col_self.push_back(std::max(1,int(std::lround(self))));
        prof.total_self += prof.col_self.back();
    }
    return prof;
}

// Attach singletons and pairs to established groups. Every decision uses the partition from
// stage 4, so an attached protein never attracts another one.
void rescue(const Context& c, const Calibration& cal, Partition& part) {
    auto& label = part.group;
    if (label.empty()) return;
    std::vector<std::vector<uint32_t>> group(1+*std::max_element(label.begin(),label.end()));
    for (uint32_t r = 0; r < c.R; ++r) group[label[r]].push_back(r);
    std::vector<uint8_t> wide(group.size());  // members are sorted by species
    for (size_t k = 0; k < group.size(); ++k) wide[k] = c.species(group[k].front()) != c.species(group[k].back());

    struct Candidate { int32_t score; uint32_t target; };
    std::vector<std::vector<Candidate>> candidates(c.R);
    #pragma omp parallel for schedule(dynamic,256) num_threads(c.threads)
    for (uint32_t r = 0; r < c.R; ++r) {
        const size_t own = group[label[r]].size();
        if (own > 2) continue;
        auto& list = candidates[r];
        for (auto e : c.hits(r)) {
            uint32_t t = label[c.partner(e,r)];
            if (c.aln[e].evalue <= 10 && wide[t] && group[t].size() > own) list.push_back({c.aln[e].score,t});
        }
        std::sort(list.begin(),list.end(),[](auto& a, auto& b) { return a.target != b.target ? a.target < b.target : a.score > b.score; });
        list.erase(std::unique(list.begin(),list.end(),[](auto& a, auto& b) { return a.target == b.target; }),list.end());
        std::stable_sort(list.begin(),list.end(),[](auto& a, auto& b) { return a.score > b.score; });
        if (list.size() > 5) list.resize(5);
    }
    std::vector<uint32_t> needed;
    for (auto& list : candidates) for (auto& k : list) needed.push_back(k.target);
    std::sort(needed.begin(),needed.end());
    needed.erase(std::unique(needed.begin(),needed.end()),needed.end());
    std::vector<Profile> profiles(needed.size());
    #pragma omp parallel for schedule(dynamic) num_threads(c.threads)
    for (size_t k = 0; k < needed.size(); ++k) {
        // At most 24 evenly spaced members; the best-connected one is the center.
        const auto& all = group[needed[k]];
        std::vector<uint32_t> members;
        const size_t n = std::min<size_t>(24,all.size());
        for (size_t i = 0; i < n; ++i) members.push_back(all[i*all.size()/n]);
        uint32_t center = 0;
        double best = -1;
        for (uint32_t i = 0; i < n; ++i) {
            double sum = 0;
            for (auto e : c.hits(members[i]))
                if (c.significant(e) && label[c.partner(e,members[i])] == needed[k]) sum += cal.normalized_score(c,e);
            if (sum > best) { best = sum; center = i; }
        }
        profiles[k] = build_profile(c,members,center);
    }

    std::vector<uint32_t> choice(c.R,kNone);
    #pragma omp parallel for schedule(dynamic,16) num_threads(c.threads)
    for (uint32_t r = 0; r < c.R; ++r) {
        if (candidates[r].empty()) continue;
        const auto& p = c.protein(r);
        ProfileHit best;
        uint32_t target = kNone, columns = 1;
        int32_t second = 0;
        for (auto& k : candidates[r]) {
            const auto& prof = profiles[std::lower_bound(needed.begin(),needed.end(),k.target)-needed.begin()];
            if (!prof.length || uint64_t(p.length)*prof.length > kMaxTraceCells) continue;
            auto hit = align_seq_to_profile(c.ds,p.id,prof,c.ds.total_residues,false);
            if (hit.score <= best.score) { second = std::max(second,hit.score); continue; }
            second = best.score;
            best = std::move(hit);
            target = k.target;
            columns = prof.length;
        }
        if (target == kNone || best.evalue > 1e-5f) continue;
        double margin = std::max(8*std::log(2.0)/kLambda,0.05*best.score);
        double coverage = std::min(BinWeights(c,r).share(best.seq_mask),double(best.aligned_len)/columns);
        if (best.score-second < margin || coverage < 0.50) continue;
        // A gene tree that held both already judged this protein against its paralogs in the group.
        // Elsewhere the member's rate decides: a leftover's own rate may stem from old paralogs.
        bool present = false, young = false, judged = part.unit[r] == part.unit[group[target][0]];
        for (auto m : group[target]) if (c.species(m) == p.species) {
            uint32_t e = c.between(r,m);
            present = true;
            young |= !judged && e != kNone && c.significant(e)
                  && cal.log_odds(c.aln[e].dist,cal.rho[m],c.aln[e].aligned_len) <= 0;
        }
        if (!present || young) choice[r] = target;
    }
    // A pair moves only as a whole, and only to a group that stays where it is.
    std::vector<uint32_t> move(group.size(),kNone);
    for (size_t k = 0; k < group.size(); ++k)
        if (choice[group[k].front()] == choice[group[k].back()]) move[k] = choice[group[k].front()];
    for (size_t k = 0; k < group.size(); ++k)
        if (move[k] != kNone && move[move[k]] == kNone) for (auto r : group[k]) label[r] = move[k];
}
}

std::vector<uint32_t> infer_orthogroups(const Dataset& ds, const std::vector<Aln>& alignments, int threads) {
    using namespace s25;
    Context c(ds,alignments,threads);
    auto cal = calibrate(c);
    auto graph = build_graph(c,cal);
    auto part = resolve_groups(c,cal,graph);
    rescue(c,cal,part);
    // Copies follow their representative. Empty sequences carry no evidence and stay alone.
    std::vector<uint32_t> out, id(part.group.size(),kNone);
    uint32_t groups = 0;
    for (auto& p : ds.proteins) {
        if (!p.length) { out.push_back(groups++); continue; }
        uint32_t& k = id[part.group[ds.rep_rank[p.rep_id]]];
        if (k == kNone) k = groups++;
        out.push_back(k);
    }
    return out;
}
}
