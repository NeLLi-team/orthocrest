// Stage 5: profile rescue against frozen groups, and the driver for stages 2-5.
#include "stages25.hpp"
#include <bit>
#include <immintrin.h>
#include <omp.h>

namespace orthocrest {
namespace s25 {
namespace {
constexpr double kUngappedLambda = 0.3176;  // per BLOSUM62 score unit
constexpr uint8_t kGap = 255;
constexpr int kBandMargin = 32;                 // columns around a known alignment path
constexpr int64_t kMaxTraceCells = 16000000;    // larger alignments keep only stage 1 evidence
constexpr size_t kProfileMembers = 24;          // of a rescue profile
constexpr size_t kMaxClade = 8;                 // largest group of one species that can still move
constexpr size_t kMaxCandidates = 10;           // groups that a leftover protein is aligned to
constexpr int kLead = 52;                       // score lead over the second best group: 20 bits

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
#ifdef __AVX2__
struct alignas(32) Cells { __m256i v; };
struct alignas(16) Origin { uint8_t lane[16]; };

// Affine-gap local alignment of up to 16 proteins to one profile, one protein per 16-bit lane.
// Only cells with column minus residue inside the band count. Every cell stores in 4 bits where
// its score came from. Bits 0-1: 0 start, 1 match, 2 residue without a column, 3 column without a
// residue. Bits 2 and 3: such a gap continues. Two neighboring cells share one byte.
void align_lanes(const Dataset& ds, std::span<const uint32_t> ids, Band band, const Profile& prof,
                 std::span<const std::array<int8_t,32>> table, ProfileHit** out) {
    const int64_t P = int64_t(table.size());
    int64_t longest = 0;
    for (auto id : ids) longest = std::max<int64_t>(longest,ds.proteins[id].length);
    const int64_t width = std::min(P,int64_t(band.high)-band.low+1)/2+1;  // bytes per lane and residue
    auto from_column = [&](int64_t i) { return std::max<int64_t>(0,i+band.low); };
    thread_local std::vector<Cells> state;
    thread_local std::vector<Origin> origin;
    if (int64_t(origin.size()) < longest*width) origin.resize(size_t(longest*width));
    const __m256i zero = _mm256_setzero_si256(), open = _mm256_set1_epi16(GAP_OPEN+GAP_EXT), extend = _mm256_set1_epi16(GAP_EXT);
    state.assign(size_t(2*P),{zero});
    Cells *score = state.data(), *skip = score+P;  // of the previous residue
    __m256i top = zero, end = zero, end_high = zero;  // best score and its 32-bit column
    std::array<int64_t,16> last{};                 // residue with the best score
    for (int64_t i = 0; i < longest; ++i) {
        const int64_t first = from_column(i), stop = std::min(P,i+band.high+1);
        if (first >= stop) { if (first >= P) break; continue; }
        alignas(16) uint8_t aa[16];
        for (size_t l = 0; l < 16; ++l) {
            aa[l] = 31;
            if (l < ids.size()) if (const auto& p = ds.proteins[ids[l]]; i < p.length) aa[l] = ds.seq_pool[p.offset+size_t(i)];
        }
        const __m128i key = _mm_load_si128(reinterpret_cast<const __m128i*>(aa));
        const __m128i low = _mm_add_epi8(key,_mm_set1_epi8(0x70)), high = _mm_sub_epi8(key,_mm_set1_epi8(16));
        const __m256i before = top;
        __m256i corner = first ? score[first-1].v : zero, left = zero, gap = zero, column = _mm256_set1_epi16(int16_t(first)), even = zero;
        Origin* to = origin.data()+i*width;
        for (int64_t k = first; k < stop; ++k) {
            const auto* t = reinterpret_cast<const __m128i*>(table[size_t(k)].data());
            const __m128i s = _mm_or_si128(_mm_shuffle_epi8(_mm_loadu_si128(t),low),_mm_shuffle_epi8(_mm_loadu_si128(t+1),high));
            const __m256i match = _mm256_adds_epi16(corner,_mm256_cvtepi8_epi16(s));
            corner = score[k].v;
            const __m256i new_skip = _mm256_sub_epi16(corner,open), old_skip = _mm256_sub_epi16(skip[k].v,extend);
            const __m256i new_gap = _mm256_sub_epi16(left,open), old_gap = _mm256_sub_epi16(gap,extend);
            skip[k].v = _mm256_max_epi16(new_skip,old_skip);
            gap = _mm256_max_epi16(new_gap,old_gap);
            left = _mm256_max_epi16(_mm256_max_epi16(match,skip[k].v),_mm256_max_epi16(gap,zero));
            score[k].v = left;
            __m256i from = _mm256_add_epi16(_mm256_set1_epi16(3),_mm256_cmpeq_epi16(left,skip[k].v));
            from = _mm256_blendv_epi8(from,_mm256_set1_epi16(1),_mm256_cmpeq_epi16(left,match));
            from = _mm256_andnot_si256(_mm256_cmpeq_epi16(left,zero),from);
            from = _mm256_or_si256(from,_mm256_and_si256(_mm256_cmpgt_epi16(old_skip,new_skip),_mm256_set1_epi16(4)));
            from = _mm256_or_si256(from,_mm256_and_si256(_mm256_cmpgt_epi16(old_gap,new_gap),_mm256_set1_epi16(8)));
            const auto better = _mm256_cmpgt_epi16(left,top);
            end = _mm256_blendv_epi8(end,column,better);
            if (P > 65536) end_high = _mm256_blendv_epi8(end_high,_mm256_set1_epi16(int16_t(k>>16)),better);
            top = _mm256_max_epi16(top,left);
            column = _mm256_add_epi16(column,_mm256_set1_epi16(1));
            if ((k-first)&1) {
                even = _mm256_or_si256(even,_mm256_slli_epi16(from,4));
                _mm_store_si128(reinterpret_cast<__m128i*>((to++)->lane),_mm_packus_epi16(_mm256_castsi256_si128(even),_mm256_extracti128_si256(even,1)));
            } else even = from;
        }
        if ((stop-first)&1) _mm_store_si128(reinterpret_cast<__m128i*>(to->lane),_mm_packus_epi16(_mm256_castsi256_si128(even),_mm256_extracti128_si256(even,1)));
        const __m256i rise = _mm256_cmpgt_epi16(top,before);
        for (int m = _mm_movemask_epi8(_mm_packs_epi16(_mm256_castsi256_si128(rise),_mm256_extracti128_si256(rise,1))); m; m &= m-1)
            last[size_t(std::countr_zero(unsigned(m)))] = i;
    }
    alignas(32) std::array<uint16_t,16> best, at, high;
    _mm256_store_si256(reinterpret_cast<__m256i*>(best.data()),top);
    _mm256_store_si256(reinterpret_cast<__m256i*>(at.data()),end);
    _mm256_store_si256(reinterpret_cast<__m256i*>(high.data()),end_high);
    for (size_t l = 0; l < ids.size(); ++l) if (best[l] > 0) {
        auto& hit = *out[l];
        if (best[l] == INT16_MAX) {
            // Replay a saturated lane with the wide-score fallback within the trace budget.
            if (P*ds.proteins[ids[l]].length <= kMaxTraceCells)
                hit = align_seq_to_profile(ds,ids[l],prof,ds.total_residues,true);
            continue;
        }
        hit.score = best[l];
        hit.prof_to_seq.assign(size_t(P),-1);
        int64_t i = last[l], k = (int64_t(high[l])<<16)+at[l];
        hit.seq_end = uint32_t(i)+1;
        hit.prof_end = uint32_t(k)+1;
        for (int kind = 1; i >= 0 && k >= from_column(i) && k <= i+band.high;) {  // 1 in the alignment, 2 or 3 inside a gap
            const int64_t offset = k-from_column(i);
            const int from = origin[size_t(i*width+offset/2)].lane[l]>>(offset%2*4)&15;
            if (kind == 1) kind = from&3;
            if (!kind) break;
            if (kind == 1) {
                hit.prof_to_seq[size_t(k)] = int32_t(i);
                hit.seq_beg = uint32_t(i--);
                hit.prof_beg = uint32_t(k--);
                ++hit.aligned_len;
            } else if (kind == 2) {
                if (!(from&4)) kind = 1;
                --i;
            } else {
                if (!(from&8)) kind = 1;
                --k;
            }
        }
    }
}
#endif
}

std::vector<ProfileHit> align_to_profile(const Context& c, std::span<const uint32_t> members, const Profile& prof, std::span<const Band> bands) {
    std::vector<ProfileHit> out(members.size());
    std::vector<Band> band(members.size());
    std::vector<uint32_t> order;
    const int P = int(prof.length);
    auto length = [&](uint32_t i) { return int(c.protein(members[i]).length); };
    auto cells = [&](int64_t residues, Band b) { return residues*std::min(P,b.high-b.low+1); };
    for (uint32_t i = 0; i < members.size(); ++i) {
        band[i] = bands.empty() || bands[i].empty() ? Band{1-length(i),P-1} : bands[i];
        if (P && length(i) && cells(length(i),band[i]) <= kMaxTraceCells) order.push_back(i);
    }
#ifdef __AVX2__
    std::vector<std::array<int8_t,32>> table(prof.length);
    for (size_t k = 0; k < table.size(); ++k) {
        table[k].fill(-100);  // never part of an alignment
        for (int a = 0; a < AA_ALPHABET; ++a) table[k][size_t(a)] = int8_t(std::clamp<int>(prof.scores[k*AA_ALPHABET+size_t(a)],-100,100));
    }
    // Up to 16 proteins with similar bands share one pass, as long as that saves work.
    struct Batch { std::vector<uint32_t> ids; std::vector<ProfileHit*> hits; Band band; int longest; };
    std::vector<Batch> batches;
    std::stable_sort(order.begin(),order.end(),[&](uint32_t a, uint32_t b) { return band[a].low > band[b].low; });
    for (auto i : order) {
        Band joint = band[i];
        int longest = length(i);
        if (!batches.empty()) {
            joint = {std::min(joint.low,batches.back().band.low),std::max(joint.high,batches.back().band.high)};
            longest = std::max(longest,batches.back().longest);
        }
        if (batches.empty() || batches.back().ids.size() == 16 || cells(longest,joint) > kMaxTraceCells ||
            cells(longest,joint) > cells(batches.back().longest,batches.back().band)+cells(length(i),band[i])) {
            batches.emplace_back();
            joint = band[i];
            longest = length(i);
        }
        auto& b = batches.back();
        b.ids.push_back(c.protein(members[i]).id);
        b.hits.push_back(&out[i]);
        b.band = joint;
        b.longest = longest;
    }
    #pragma omp parallel for schedule(dynamic) num_threads(c.threads) if(batches.size() > 4 && !omp_in_parallel())
    for (size_t b = 0; b < batches.size(); ++b) align_lanes(c.ds,batches[b].ids,batches[b].band,prof,table,batches[b].hits.data());
#else
    #pragma omp parallel for schedule(dynamic) num_threads(c.threads) if(order.size() > 4 && !omp_in_parallel())
    for (size_t k = 0; k < order.size(); ++k)
        out[order[k]] = align_seq_to_profile(c.ds,c.protein(members[order[k]]).id,prof,c.ds.total_residues,true);
#endif
    return out;
}

Profile build_profile(const Context& c, std::span<const uint32_t> members, uint32_t center, std::vector<Band>* bands) {
    const auto& mid = c.protein(members[center]);
    const uint32_t L = mid.length, n = members.size();
    auto residue = [&](const Protein& p, uint32_t i) {
        return c.ds.mask_pool[p.offset+i] ? AA_UNKNOWN : c.ds.seq_pool[p.offset+i];
    };
    // Align every member to the center, whose residues are scored as in stage 1. The stage 1
    // alignment tells where to look.
    Profile star;
    star.length = L;
    for (uint32_t k = 0; k < L; ++k) {
        const int bias = c.ds.comp_bias_pool[mid.offset+k];
        for (int a = 0; a < AA_ALPHABET; ++a)
            star.scores.push_back(int16_t(BLOSUM62[c.ds.seq_pool[mid.offset+k]][a]+(bias < 0 ? bias-1 : bias+1)/2));
    }
    std::vector<Band> near(n);
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t e = i == center ? kNone : c.between(members[center],members[i]);
        if (e == kNone || !c.significant(e) || std::max(L,c.protein(members[i]).length) > 65535) continue;
        const auto& a = c.aln[e];
        const bool x = c.rank_x(e) == members[center];
        const int start = x ? a.xb-a.yb : a.yb-a.xb, end = x ? a.xe-a.ye : a.ye-a.xe;
        near[i] = {std::min(start,end)-kBandMargin,std::max(start,end)+kBandMargin};
    }
    near[center] = {0,0};
    const auto hits = align_to_profile(c,members,star,near);
    std::vector<uint8_t> rows(size_t(n)*L,kGap);
    for (uint32_t i = 0; i < n; ++i) {
        const auto& p = c.protein(members[i]);
        for (uint32_t k = 0; k < L; ++k) {
            const int at = i == center ? int(k) : hits[i].prof_to_seq.empty() ? -1 : hits[i].prof_to_seq[k];
            if (at >= 0) rows[size_t(i)*L+k] = residue(p,uint32_t(at));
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

    if (bands) {  // where the members lie on the kept columns
        bands->assign(n,{});
        for (uint32_t i = 0; i < n; ++i) for (size_t k = 0; k < kept.size(); ++k) {
            const int at = i == center ? int(kept[k]) : hits[i].prof_to_seq.empty() ? -1 : hits[i].prof_to_seq[kept[k]];
            if (at < 0) continue;
            auto& b = (*bands)[i];
            const int d = int(k)-at;
            b = b.empty() ? Band{d-kBandMargin,d+kBandMargin} : Band{std::min(b.low,d-kBandMargin),std::max(b.high,d+kBandMargin)};
        }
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

namespace {
// A group that a leftover protein may belong to.
struct Candidate {
    uint32_t rank, target;
    int score = 0, diagonal = 0;  // profile column minus residue
    uint64_t covered = 0;         // bins of the protein in the alignment
    double columns = 0;           // share of the profile in the alignment
};

// Best groups of each leftover protein, in order. Words of five residues that score well against
// profile columns start ungapped extensions, and the best targets are then aligned with gaps.
// `fits(target, i)` tells whether leftover i may join the target.
template<class Fits>
std::vector<Candidate> search_profiles(const Context& c, const std::vector<Profile>& profiles, const std::vector<uint32_t>& leftover, Fits fits) {
    constexpr std::array<uint32_t,5> kSeed{0,1,3,5,6};
    constexpr uint32_t kSpan = 7, kWords = 20*20*20*20*20;
    constexpr uint8_t kEnd = 21;
    // Positions of every word in the unmasked residues.
    std::vector<uint8_t> text(kSpan,kEnd);
    std::vector<uint32_t> begin;
    for (auto r : leftover) {
        const auto& p = c.protein(r);
        begin.push_back(uint32_t(text.size()));
        for (uint32_t i = 0; i < p.length; ++i) text.push_back(c.ds.mask_pool[p.offset+i] ? AA_UNKNOWN : c.ds.seq_pool[p.offset+i]);
        text.push_back(kEnd);
    }
    text.resize(text.size()+kSpan,kEnd);
    auto word = [&](size_t at) {
        uint32_t w = 0;
        for (auto o : kSeed) { if (text[at+o] >= 20) return kWords; w = 20*w+text[at+o]; }
        return w;
    };
    std::vector<uint32_t> first(kWords+2), place;  // word w: place[first[w]] to place[first[w+1]]
    for (bool fill : {false,true}) {
        #pragma omp parallel for schedule(dynamic) num_threads(c.threads)
        for (int a = 0; a < 20; ++a) for (size_t at = 0; at+kSpan <= text.size(); ++at) if (text[at] == a) {
            const uint32_t w = word(at);
            if (w == kWords) continue;
            if (fill) place[first[w+1]++] = uint32_t(at);
            else ++first[w+2];
        }
        if (fill) break;
        std::partial_sum(first.begin(),first.end(),first.begin());
        place.resize(first.back());
    }

    // The word threshold allows about 3e8 random extensions for any input size. The threshold for
    // extensions lets a random protein pass with only a few of all groups.
    double columns = 1;
    for (auto& p : profiles) columns += p.length;
    const int word_score = int(std::clamp(std::ceil(std::log(columns*double(place.size()+1)/5.8e7)/0.574),20.0,40.0));
    const int enough = int(std::max(38.0,std::log(3*columns)/kUngappedLambda));
    std::vector<std::vector<Candidate>> found(c.threads);
    #pragma omp parallel num_threads(c.threads)
    {
        std::vector<Candidate> best(leftover.size());
        std::vector<uint32_t> touched, words, hits;
        std::vector<std::array<int8_t,32>> row;
        std::vector<std::array<uint8_t,20>> order;  // residues by decreasing score
        #pragma omp for schedule(dynamic)
        for (uint32_t t = 0; t < profiles.size(); ++t) {
            const auto& prof = profiles[t];
            row.resize(prof.length);
            order.resize(prof.length);
            for (size_t k = 0; k < prof.length; ++k) {
                row[k].fill(-100);
                for (size_t a = 0; a < AA_ALPHABET; ++a) row[k][a] = int8_t(std::clamp<int>(prof.scores[k*AA_ALPHABET+a],-100,100));
                for (uint8_t a = 0; a < 20; ++a) order[k][a] = a;
                std::stable_sort(order[k].begin(),order[k].end(),[&](uint8_t a, uint8_t b) { return row[k][a] > row[k][b]; });
            }
            touched.clear();
            for (uint32_t k = 0; k+kSpan <= prof.length; ++k) {
                std::array<int,6> rest{};  // highest score of the remaining positions
                for (size_t i = 5; i-- > 0;) rest[i] = rest[i+1]+row[k+kSeed[i]][order[k+kSeed[i]][0]];
                words.clear();
                auto extend = [&](auto& self, size_t i, uint32_t w, int score) -> void {
                    if (i == 5) { words.push_back(w); return; }
                    for (auto a : order[k+kSeed[i]]) {
                        const int now = score+row[k+kSeed[i]][a];
                        if (now+rest[i+1] < word_score) break;
                        self(self,i+1,20*w+a,now);
                    }
                };
                extend(extend,0,0,0);
                hits.clear();
                for (size_t i = 0; i < words.size(); ++i) {
                    if (i+16 < words.size()) __builtin_prefetch(&first[words[i+16]]);
                    if (i+8 < words.size()) __builtin_prefetch(place.data()+first[words[i+8]]);
                    for (uint32_t q = first[words[i]]; q < first[words[i]+1]; ++q) {
                        hits.push_back(place[q]);
                        __builtin_prefetch(&text[place[q]]);
                    }
                }
                for (auto at : hits) {
                    int sum = 0, high = 0;
                    for (uint32_t j = 0; j < kSpan; ++j) high = sum += row[k+j][text[at+j]];
                    for (uint32_t j = kSpan; k+j < prof.length && sum >= high-12; ++j) high = std::max(high,sum += row[k+j][text[at+j]]);
                    sum = high;
                    for (uint32_t j = 1; j <= k && sum >= high-12; ++j) high = std::max(high,sum += row[k-j][text[at-j]]);
                    if (high < enough) continue;
                    const uint32_t i = uint32_t(std::upper_bound(begin.begin(),begin.end(),at)-begin.begin())-1;
                    if (high <= best[i].score || !fits(t,i)) continue;
                    if (!best[i].score) touched.push_back(i);
                    best[i] = {leftover[i],t,high,int(k)-int(at-begin[i])};
                }
            }
            for (auto i : touched) { found[omp_get_thread_num()].push_back(best[i]); best[i] = {}; }
        }
    }
    std::vector<Candidate> all;
    for (auto& f : found) all.insert(all.end(),f.begin(),f.end());
    auto rank_targets = [&] {
        std::sort(all.begin(),all.end(),[](auto& a, auto& b) { return a.rank != b.rank ? a.rank < b.rank : a.score != b.score ? a.score > b.score : a.target < b.target; });
    };
    rank_targets();
    size_t kept = 0;
    for (size_t i = 0; i < all.size(); ++i) if (kept < kMaxCandidates || all[kept-kMaxCandidates].rank != all[i].rank) all[kept++] = all[i];
    all.resize(kept);

    // Alignments with gaps around the best diagonal. A skewed composition lowers their scores.
    std::sort(all.begin(),all.end(),[](auto& a, auto& b) { return a.target != b.target ? a.target < b.target : a.rank < b.rank; });
    std::vector<size_t> start;  // first candidate of each target
    for (size_t i = 0; i <= all.size(); ++i) if (!i || i == all.size() || all[i].target != all[i-1].target) start.push_back(i);
    #pragma omp parallel for schedule(dynamic) num_threads(c.threads)
    for (size_t s = 1; s < start.size(); ++s) {
        const std::span<Candidate> some(all.data()+start[s-1],all.data()+start[s]);
        const auto& prof = profiles[some[0].target];
        std::vector<uint32_t> members;
        std::vector<Band> bands;
        for (auto& x : some) { members.push_back(x.rank); bands.push_back({x.diagonal-2*kBandMargin,x.diagonal+2*kBandMargin}); }
        const auto hits = align_to_profile(c,members,prof,bands);
        for (size_t i = 0; i < some.size(); ++i) {
            const auto& p = c.protein(members[i]);
            int bias = 0;
            for (int at : hits[i].prof_to_seq) if (at >= 0) {
                bias += c.ds.comp_bias_pool[p.offset+uint32_t(at)];
                some[i].covered |= compute_footprint_mask(uint32_t(at),uint32_t(at)+1,p.length);
            }
            some[i].score = std::max(0,hits[i].score+std::min(0,bias)/2);
            some[i].columns = double(hits[i].aligned_len)/prof.length;
        }
    }
    std::erase_if(all,[&](auto& x) { return !x.score || compute_evalue(x.score,profiles[x.target].length,c.ds.total_residues) > 0.1f; });
    rank_targets();
    return all;
}
}

// Attach small groups to larger ones. Every decision uses the partition from stage 4, so an
// attached protein never attracts another one.
void rescue(const Context& c, const Calibration& cal, const Graph& graph, Partition& part) {
    double clock = seconds();
    auto& label = part.group;
    if (label.empty()) return;
    std::vector<std::vector<uint32_t>> group(1+*std::max_element(label.begin(),label.end()));  // sorted by species
    for (uint32_t r = 0; r < c.R; ++r) group[label[r]].push_back(r);

    // Groups of several species are targets. Single proteins, pairs and small groups of one
    // species are leftovers.
    std::vector<uint32_t> targets, leftover;
    for (uint32_t k = 0; k < group.size(); ++k) {
        const bool several = c.species(group[k].front()) != c.species(group[k].back());
        if (several) targets.push_back(k);
        if (group[k].size() <= (several ? 2 : kMaxClade)) leftover.insert(leftover.end(),group[k].begin(),group[k].end());
    }
    // Profiles from evenly spaced members around the best-connected one.
    std::vector<Profile> profiles(targets.size());
    #pragma omp parallel for schedule(dynamic) num_threads(c.threads)
    for (size_t t = 0; t < targets.size(); ++t) {
        const auto& all = group[targets[t]];
        std::vector<uint32_t> members;
        const size_t n = std::min(kProfileMembers,all.size());
        for (size_t i = 0; i < n; ++i) members.push_back(all[i*all.size()/n]);
        uint32_t center = 0;
        double best = -1;
        for (uint32_t i = 0; i < n; ++i) {
            double sum = 0;
            for (auto e : c.hits(members[i]))
                if (c.significant(e) && label[c.partner(e,members[i])] == targets[t]) sum += cal.normalized_score(c,e);
            if (sum > best) { best = sum; center = i; }
        }
        profiles[t] = build_profile(c,members,center,nullptr);
    }
    report("stage5-profiles",clock);

    const auto found = search_profiles(c,profiles,leftover,[&](uint32_t t, uint32_t i) { return group[targets[t]].size() > group[label[leftover[i]]].size(); });
    report("stage5-search",clock);

    std::vector<uint32_t> choice(c.R,kNone);
    #pragma omp parallel for schedule(dynamic,16) num_threads(c.threads)
    for (size_t i = 0; i < found.size(); ++i) {
        const auto& best = found[i];
        if (i && found[i-1].rank == best.rank) continue;
        const int second = i+1 < found.size() && found[i+1].rank == best.rank ? found[i+1].score : 0;
        if (best.score-second < kLead || graph.vetoed(best.rank,best.covered)) continue;
        // A short profile match is persuasive only if it explains nearly the whole fragment.
        const double coverage = BinWeights(c,best.rank).share(best.covered);
        if (coverage < 0.50 || best.columns < 0.15 || (best.columns < 0.50 && coverage < 0.80)) continue;
        const bool complete = coverage >= 0.80 && best.columns >= 0.80;
        if (!complete && (best.score-second < 0.05*best.score ||
            compute_evalue(best.score,profiles[best.target].length,c.ds.total_residues) > 1e-5f)) continue;
        // Respect a tree that already separated the copies. Where there is direct evidence,
        // judge age at the established member's rate. Only whole matches can stand alone.
        const auto& to = group[targets[best.target]];
        const bool judged = part.unit[best.rank] == part.unit[to.front()];
        bool present = false, direct = false, young = false;
        for (auto m : to) if (c.species(m) == c.species(best.rank)) {
            present = true;
            if (judged) break;
            const auto e = c.between(best.rank,m);
            if (e == kNone || !c.significant(e)) continue;
            direct = true;
            if (cal.log_odds(c,e,cal.rho[m]) <= 0) { young = true; break; }
        }
        if (!present || (!judged && (direct ? young : complete))) choice[best.rank] = targets[best.target];
    }
    // A group moves only as a whole, and only to a group that stays where it is.
    std::vector<uint32_t> move(group.size());
    for (size_t k = 0; k < group.size(); ++k) {
        move[k] = choice[group[k][0]];
        for (auto r : group[k]) if (choice[r] != move[k]) move[k] = kNone;
    }
    for (size_t k = 0; k < group.size(); ++k)
        if (move[k] != kNone && move[move[k]] == kNone) for (auto r : group[k]) label[r] = move[k];
    report("stage5-rescue",clock);
}
}

std::vector<uint32_t> infer_orthogroups(const Dataset& ds, const std::vector<Aln>& alignments, int threads) {
    using namespace s25;
    double clock = seconds();
    const Context c(ds,alignments,threads);
    auto cal = calibrate(c);
    report("stage2",clock);
    const auto graph = build_graph(c,cal);
    report("stage3",clock);
    auto part = resolve_groups(c,cal,graph);
    rescue(c,cal,graph,part);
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
