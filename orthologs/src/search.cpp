#include "common.hpp"
#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdio>
#ifdef __AVX2__
#include <immintrin.h>
#endif
#include <omp.h>
#include <span>
#include <tuple>

namespace orthocrest {
namespace detail {
void banded_batch(const Dataset&, uint32_t, const uint32_t*, const int*, int, int, AlignDetail*, bool*);
namespace {
using Hits = std::vector<Aln>;
struct Candidate {
    uint32_t y;
    int diag, merit, band = 48;
};
using Pairs = std::vector<Candidate>;

template<class T>
std::vector<T> collect(std::vector<std::vector<T>>& parts) {
    std::vector<T> all;
    size_t n = 0;
    for (auto& part : parts) n += part.size();
    all.reserve(n);
    for (auto& part : parts) {
        all.insert(all.end(),part.begin(),part.end());
        std::vector<T>().swap(part);
    }
    return all;
}

using Lists = std::vector<Pairs>;
using HitLists = std::vector<Hits>;

// Move reverse proposals to the lower endpoint. The source lists are
// already partitioned by query, so only short, independent sorts remain.
void canonicalize(Lists& lists, int threads) {
    for (uint32_t x = 0; x < lists.size(); ++x) {
        auto& v = lists[x];
        size_t n = 0;
        for (auto p : v) {
            if (p.y < x) lists[p.y].push_back({x,-p.diag,p.merit,p.band});
            else v[n++] = p;
        }
        v.resize(n);
    }
    #pragma omp parallel for schedule(dynamic,64) num_threads(threads)
    for (auto& v : lists) {
        std::sort(v.begin(),v.end(),[](auto& a, auto& b) {
            if (a.y != b.y) return a.y < b.y;
            return a.merit != b.merit ? a.merit > b.merit : a.diag < b.diag;
        });
        v.erase(std::unique(v.begin(),v.end(),[](auto& a, auto& b) { return a.y == b.y; }),v.end());
    }
}

uint16_t small(uint32_t n) { return uint16_t(std::min(n,65535u)); }

void score(const Dataset& d, uint32_t x, std::span<const Candidate> pairs, int band, Hits& hits) {
    if (pairs.empty()) return;
    const auto& q = d.proteins[x];
    constexpr double limit = 10;
    Pairs retry;
    for (size_t i = 0; i < pairs.size(); i += 16) {
        int n = std::min<size_t>(16,pairs.size()-i);
        uint32_t ys[16];
        int diag[16];
        AlignDetail a[16];
        bool edge[16]{};
        for (int l = 0; l < n; ++l) {
            ys[l] = pairs[i+l].y;
            diag[l] = pairs[i+l].diag;
        }
        if (band) banded_batch(d,x,ys,diag,n,band,a,edge);
        else for (int l = 0; l < n; ++l) a[l] = align_pair_exact(d,x,ys[l],true,true);
        for (int l = 0; l < n; ++l) {
            const auto& r = a[l];
            if (edge[l] && band < 192) {
                retry.push_back(pairs[i+l]);
                continue;
            }
            if (r.score < 22) continue;
            auto y = ys[l];
            const auto& p = d.proteins[y];
            float e = std::max(compute_evalue(r.score,q.length,d.species_residues[p.species]),
                               compute_evalue(r.score,p.length,d.species_residues[q.species]));
            if (e > limit) continue;
            auto dist = compute_aln_distance(r.raw_score,d.interval_self_score(x,r.xb,r.xe),
                                             d.interval_self_score(y,r.yb,r.ye),r.aligned_len);
            hits.push_back({x,y,r.score,r.raw_score,e,dist,small(r.xb),small(r.xe),small(r.yb),
                            small(r.ye),small(r.aligned_len),small(r.identical),r.mask_x,r.mask_y});
        }
    }
    if (!retry.empty()) score(d,x,retry,std::min(192,2*band),hits);
}

void finish(Hits& h, SearchStats& stats, bool sorted = false) {
    if (!sorted) std::sort(h.begin(),h.end(),[](auto& a, auto& b) { return std::tie(a.x,a.y) < std::tie(b.x,b.y); });
    // Include the alignment padding in the byte-for-byte reproducibility guarantee.
    for (auto& a : h) {
        auto p = reinterpret_cast<unsigned char*>(&a);
        std::fill(p+offsetof(Aln,identical)+sizeof(a.identical),p+offsetof(Aln,mask_x),0);
    }
    stats.alignments_kept = h.size();
}

#ifdef __AVX2__
// A symbol combines a residue with its observed local composition offset.
// Build the substitution vectors once per length-sorted target block, then
// reuse them for every longer query. Signed bytes represent scores 0..255
// shifted by -128. Saturation always passes the screen for a full rescore.
struct Symbols {
    std::vector<uint16_t> code;
    std::vector<int8_t> table;
    int count;
    explicit Symbols(const Dataset& d) : code(d.seq_pool.size()) {
        int ids[AA_ALPHABET*256]{};
        std::vector<int> alphabet{0};
        for (auto x : d.unique_reps) {
            auto& p = d.proteins[x];
            for (uint32_t j = p.offset; j < p.offset+p.length; ++j) {
                int key = 256*d.seq_pool[j]+128+d.comp_bias_pool[j];
                if (!ids[key]) {
                    ids[key] = alphabet.size();
                    alphabet.push_back(key);
                }
                code[j] = ids[key];
            }
        }
        count = alphabet.size();
        table.resize(alphabet.size()*alphabet.size(),-128);
        for (size_t a = 1; a < alphabet.size(); ++a) {
            for (size_t b = 1; b < alphabet.size(); ++b) {
                int u = alphabet[a], v = alphabet[b], s = u%256+v%256-256;
                table[a*alphabet.size()+b] = BLOSUM62[u/256][v/256]+(s < 0 ? s-2 : s+2)/4;
            }
        }
    }
};

struct BlockVector { __m256i v; };
using ScreenHits = std::vector<std::pair<uint32_t,uint32_t>>;

void screen_block(const Dataset& d, const Symbols& symbols, std::span<const uint32_t> ids,
                  int first, int last, ScreenHits& passed) {
    if (first >= last) return;
    const int width = d.proteins[ids[last-1]].length;
    if (!width) return;
    const int count = symbols.count;
    std::vector<BlockVector> table(size_t(width)*count);
    for (int l = 0; l < 32; ++l) {
        auto& p = d.proteins[ids[std::min(first+l,last-1)]];
        for (int j = 0; j < width; ++j) {
            int v = unsigned(j) < p.length ? symbols.code[p.offset+j] : 0;
            for (int a = 1; a < count; ++a)
                reinterpret_cast<int8_t*>(&table[size_t(a)*width+j])[l] = symbols.table[a*count+v];
        }
    }
    const auto zero = _mm256_set1_epi8(-128);
    const auto open = _mm256_set1_epi8(GAP_OPEN+GAP_EXT), ext = _mm256_set1_epi8(GAP_EXT);
    std::vector<BlockVector> rows(2*width);
    auto h = rows.data(), f = h+width;
    for (size_t t = first+1; t < ids.size(); ++t) {
        const auto& q = d.proteins[ids[t]];
        auto seq = symbols.code.data()+q.offset;
        std::fill(rows.begin(),rows.end(),BlockVector{zero});
        auto best = zero;
        for (uint32_t i = 0; i < q.length; i += 2) {
            const auto p = table.data()+size_t(seq[i])*width;
            const auto r = table.data()+size_t(seq[i+1])*width;
            auto e1 = zero, e2 = zero, diag = zero, last_h = zero;
            #pragma GCC unroll 2
            for (int k = 0; k < width; ++k) {
                auto d1 = _mm256_adds_epi8(diag,p[k].v);
                auto d2 = _mm256_adds_epi8(last_h,r[k].v);
                diag = h[k].v;
                auto v = f[k].v;
                last_h = _mm256_max_epi8(e1,_mm256_max_epi8(d1,v));
                auto gap = _mm256_subs_epi8(last_h,open);
                v = _mm256_max_epi8(gap,_mm256_subs_epi8(v,ext));
                e1 = _mm256_max_epi8(gap,_mm256_subs_epi8(e1,ext));
                auto value = _mm256_max_epi8(e2,_mm256_max_epi8(d2,v));
                gap = _mm256_subs_epi8(value,open);
                f[k].v = _mm256_max_epi8(gap,_mm256_subs_epi8(v,ext));
                e2 = _mm256_max_epi8(gap,_mm256_subs_epi8(e2,ext));
                h[k].v = value;
                best = _mm256_max_epi8(best,_mm256_max_epi8(last_h,value));
            }
        }
        alignas(32) int8_t scores[32];
        _mm256_store_si256((__m256i*)scores,best);
        for (int k = first; k < std::min(int(t),last); ++k) {
            auto& target = d.proteins[ids[k]];
            int score = scores[k-first]+128;
            if (score < 22 || compute_evalue(score,q.length,d.species_residues[target.species]) > 10 ||
                compute_evalue(score,target.length,d.species_residues[q.species]) > 10) continue;
            passed.push_back(std::minmax(q.id,target.id));
        }
    }
}
#endif

Hits exhaustive(const Dataset& d, int threads, SearchStats& stats) {
    double start = omp_get_wtime();
    auto ids = d.unique_reps;
    std::sort(ids.begin(),ids.end(),[&](auto a, auto b) {
        return std::tie(d.proteins[a].length,a) < std::tie(d.proteins[b].length,b);
    });
    std::vector<Hits> parts(threads);
#ifdef __AVX2__
    Symbols symbols(d);
    std::vector<ScreenHits> blocks((ids.size()+31)/32);
    #pragma omp parallel for schedule(dynamic) num_threads(threads)
    for (int i = 0; i < int(blocks.size()); ++i)
        screen_block(d,symbols,ids,32*i,std::min(32*i+32,int(ids.size())-1),blocks[i]);
    std::vector<Pairs> passed(d.proteins.size());
    for (auto& block : blocks)
        for (auto [x,y] : block) passed[x].push_back({y,0,0});
    stats.filter_s = omp_get_wtime()-start;
    start = omp_get_wtime();
#endif
    #pragma omp parallel for schedule(dynamic) num_threads(threads)
    for (auto x : d.unique_reps) {
#ifdef __AVX2__
        auto& pairs = passed[x];
#else
        Pairs pairs;
        for (auto y : ids) if (x < y) pairs.push_back({y,0,0});
#endif
        score(d,x,pairs,0,parts[omp_get_thread_num()]);
    }
    auto hits = collect(parts);
    stats.candidates_scored = ids.empty() ? 0 : ids.size()*(ids.size()-1)/2;
    finish(hits,stats);
    stats.align_s = omp_get_wtime()-start;
    return hits;
}

constexpr uint8_t reduced[21] = {0,1,2,2,3,4,4,5,6,7,8,1,8,9,10,11,11,9,9,7,255};
constexpr int primary[] = {0,2,3,6,9,11};
constexpr int secondary[] = {0,1,5,8,11};
constexpr int span = 12, bins = 1024, groups = 4096;
using Words = std::vector<uint64_t>;
struct Bin {
    std::vector<uint32_t> positions;
    std::vector<uint32_t> offsets;
};

// Partition the spaced words by their low bits. The odd multiplier
// permutes the 22-bit key space, so the counting sort needs no collision test.
template<auto& shape>
std::vector<Bin> build_index(const Dataset& d, const std::vector<uint32_t>& ids,
                             const uint8_t* code, int threads) {
    std::vector<Words> chunks(bins*threads);
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (auto x : ids) {
        auto& p = d.proteins[x];
        auto bucket = chunks.data()+omp_get_thread_num()*bins;
        for (int i = 0; i+span <= int(p.length); ++i) {
            uint32_t pos = p.offset+i, key = 0, mask = 0;
            for (int k : shape) {
                auto c = code[pos+k];
                mask |= c;
                key = 12*key+c;
            }
            if (mask & 128) continue;
            key = (key*2654435761u) & (bins*groups-1);
            bucket[key%bins].push_back((uint64_t(key/bins)<<32)|pos);
        }
    }
    std::vector<Bin> index(bins);
    #pragma omp parallel for schedule(dynamic) num_threads(threads)
    for (int b = 0; b < bins; ++b) {
        auto& bin = index[b];
        auto& offsets = bin.offsets;
        offsets.resize(groups+1);
        for (int t = 0; t < threads; ++t)
            for (auto word : chunks[t*bins+b]) ++offsets[1+(word>>32)];
        for (int k = 1; k <= groups; ++k) offsets[k] += offsets[k-1];
        bin.positions.resize(offsets.back());
        auto cursor = offsets;
        for (int t = 0; t < threads; ++t) {
            auto& chunk = chunks[t*bins+b];
            for (auto word : chunk) bin.positions[cursor[word>>32]++] = word;
            Words().swap(chunk);
        }
    }
    return index;
}

#ifdef __AVX2__
struct Window { __m256i letters; };
Window window(const uint8_t* code) {
    return {_mm256_loadu_si256((const __m256i*)(code-10))};
}
uint32_t matches(Window a, Window b) {
    auto valid = _mm256_min_epu8(a.letters,_mm256_set1_epi8(-2));
    return _mm256_movemask_epi8(_mm256_cmpeq_epi8(valid,b.letters));
}
#else
using Window = const uint8_t*;
Window window(const uint8_t* code) { return code-10; }
uint32_t matches(Window a, Window b) {
    uint32_t mask = 0;
    for (int k = 0; k < 32; ++k) if (a[k] != 255 && a[k] == b[k]) mask |= 1u<<k;
    return mask;
}
#endif

// Compare each unordered pair once, in cache. For very common words place
// similar flanks next to each other, using a position hash to break ties so
// a long repeat or the first species cannot occupy the entire sample.
template<auto& shape>
void flank_filter(Bin& bin, const uint8_t* code, const std::vector<uint32_t>& owner,
                  int threshold, Words* output) {
    std::vector<Window> windows;
    Words order;
    for (int k = 0; k < groups; ++k) {
        int n = bin.offsets[k+1]-bin.offsets[k];
        if (n < 2) continue;
        auto pos = bin.positions.data()+bin.offsets[k];
        bool common = n > 192;
        if (common) {
            order.clear();
            for (int i = 0; i < n; ++i) {
                auto p = pos[i];
                auto s = code+p;
                uint32_t key = (s[1]&15)<<12 | (s[7]&15)<<8 | (s[4]&15)<<4 | (s[10]&15);
                order.push_back((uint64_t(key)<<48) | (uint64_t((p*2654435761u)>>16)<<32) | p);
            }
            std::sort(order.begin(),order.end());
            for (int i = 0; i < n; ++i) pos[i] = order[i];
        }
        windows.resize(n);
        for (int i = 0; i < n; ++i) windows[i] = window(code+pos[i]);
        for (int i = 0; i < n; ++i) {
            auto a = windows[i];
            int end = common ? std::min(n,i+49) : n;
            for (int j = i+1; j < end; ++j) {
                unsigned bits = matches(a,windows[j]);
                if (std::popcount(bits) < threshold) continue;
                // Emit the first of overlapping seeds on a diagonal. Retain
                // periodic anchors in case the earlier bucket was sampled.
                unsigned earlier = bits;
                for (int offset : shape) earlier &= bits>>offset;
                if ((earlier & 1023) && (pos[i]&31)) continue;
                auto [u,v] = std::minmax(pos[i],pos[j]);
                auto x = owner[u/SEQ_PAD];
                if (owner[v/SEQ_PAD] != x) output[x%bins].push_back((uint64_t(u)<<32)|v);
            }
        }
    }
}

// Extend both arms of a surviving seed until they lose 22 points.
int ungapped(const uint8_t* a, const uint8_t* b, int left, int right, int& lo, int& hi) {
    int seed = 0;
    for (int k = 0; k < span; ++k) seed += BLOSUM62[a[k]][b[k]];
    auto extend = [&](int from, int step, int stop, int& end) {
        int best = 0, score = 0;
        for (int k = 0; k < stop; ++k, from += step) {
            score += BLOSUM62[a[from]][b[from]];
            if (score > best) { best = score; end = k+1; }
            if (best-score > 22) break;
        }
        return best;
    };
    return seed+extend(-1,-1,left,lo)+extend(span,1,right-span,hi);
}

bool stronger(const Candidate& a, const Candidate& b) {
    return a.merit != b.merit ? a.merit > b.merit : a.y < b.y;
}

// Independent segments on either side of an insertion predict a diagonal
// shift. Reject competing offsets through the same repeated domain.
struct Anchor {
    int merit, diag, lo, hi;
    int second, offset;

    void add(int score, int shift, int begin, int end) {
        int gap = std::abs(shift-diag);
        bool separate = (end <= lo+12 && end+shift <= lo+diag+12) ||
                        (hi <= begin+12 && hi+diag <= begin+shift+12);
        bool support = gap && gap <= 372 && separate && std::min(merit,score) > gap+30;
        if (score > merit) {
            if (shift != diag) {
                second = support ? merit : 0;
                offset = diag;
            }
            merit = score;
            diag = shift;
            lo = begin;
            hi = end;
        } else if (support && score > second) {
            second = score;
            offset = shift;
        }
    }

    Candidate candidate(uint32_t y) const {
        if (!second) return {y,diag,merit,16};
        int delta = std::abs(diag-offset);
        int band = delta <= 20 ? 16 : delta <= 52 ? 32 : delta <= 116 ? 64 : 192;
        return {y,(diag+offset)/2,merit+second-delta-GAP_OPEN,band};
    }
};

template<auto& shape>
void seed_pass(const Dataset& d, const std::vector<uint32_t>& ids, const uint8_t* code,
               const std::vector<uint32_t>& owner, int threads, int flank, int minimum,
               Lists& direct, SearchStats& stats) {
    double start = omp_get_wtime();
    auto index = build_index<shape>(d,ids,code,threads);
    stats.index_s += omp_get_wtime()-start;
    std::vector<Words> anchors(threads*bins);
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (auto& bin : index) {
        flank_filter<shape>(bin,code,owner,flank,anchors.data()+omp_get_thread_num()*bins);
        bin = {};
    }
    uint64_t checks = 0;
    #pragma omp parallel num_threads(threads) reduction(+:checks)
    {
        std::vector<Anchor> best(d.proteins.size());
        std::vector<Words> by_query(d.proteins.size()/bins+1);
        std::vector<uint32_t> touched;
        #pragma omp for schedule(dynamic)
        for (int b = 0; b < bins; ++b) {
            for (int t = 0; t < threads; ++t) {
                auto& part = anchors[t*bins+b];
                for (auto pair : part) by_query[owner[(pair>>32)/SEQ_PAD]/bins].push_back(pair);
                Words().swap(part);
            }
            for (uint32_t x = b; x < d.proteins.size(); x += bins) {
                auto& q = d.proteins[x];
                auto& words = by_query[x/bins];
                if (words.empty()) continue;
                if constexpr (std::size(shape) == 5) {
                    for (auto p : direct[x]) best[p.y].merit = -1;
                }
                for (size_t k = 0; k < words.size(); ++k) {
                    if (k+12 < words.size()) {
                        uint32_t next = words[k+12], y = owner[next/SEQ_PAD];
                        __builtin_prefetch(d.seq_pool.data()+next);
                        __builtin_prefetch(&best[y]);
                        __builtin_prefetch(&d.proteins[y]);
                    }
                    auto pair = words[k];
                    uint32_t u = pair>>32, v = pair, y = owner[v/SEQ_PAD];
                    const auto& p = d.proteins[y];
                    int i = u-q.offset, j = v-p.offset, diag = j-i;
                    auto& r = best[y];
                    if (r.merit < 0 || (r.diag == diag && i >= r.lo && i < r.hi)) continue;
                    ++checks;
                    int lo = 0, hi = 0;
                    int s = ungapped(d.seq_pool.data()+u,d.seq_pool.data()+v,std::min(i,j),
                                     std::min(q.length-i,p.length-j),lo,hi);
                    if (s < minimum) continue;
                    if (!r.merit) touched.push_back(y);
                    r.add(s,diag,i-lo,i+span+hi);
                }
                words.clear();
                if constexpr (std::size(shape) == 5)
                    for (auto p : direct[x]) best[p.y].merit = 0;
                for (auto y : touched) {
                    auto& r = best[y];
                    direct[x].push_back(r.candidate(y));
                    r = {};
                }
                touched.clear();
            }
        }
    }
    stats.seed_pairs_checked += checks;
}

Lists select_pairs(const Dataset& d, int threads, SearchStats& stats) {
    double start = omp_get_wtime();
    std::vector<uint8_t> padded(d.seq_pool.size()+32,255);
    auto code = padded.data()+16;
    std::vector<uint32_t> owner(d.seq_pool.size()/SEQ_PAD+1);
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (auto x : d.unique_reps) {
        auto& p = d.proteins[x];
        for (uint32_t i = 0; i < p.length; ++i) {
            uint32_t pos = p.offset+i;
            if (!d.mask_pool[pos]) code[pos] = reduced[d.seq_pool[pos]];
            owner[pos/SEQ_PAD] = x;
        }
    }
    stats.index_s = omp_get_wtime()-start;
    stats.seed_pairs_checked = 0;
    int flank = d.total_residues < 3000000 ? 10 : d.total_residues < 25000000 ? 12 : 13;
    int minimum = d.total_residues < 3000000 ? 27 : d.total_residues < 25000000 ? 39 : 49;
    Lists direct(d.proteins.size());
    seed_pass<primary>(d,d.unique_reps,code,owner,threads,flank,minimum,direct,stats);
    // A second, lighter shape is affordable on the sparse subgraph.
    std::vector<int> degree(d.proteins.size());
    for (auto x : d.unique_reps) for (auto p : direct[x]) if (p.merit >= 75) {
        ++degree[x];
        ++degree[p.y];
    }
    std::vector<uint32_t> sparse;
    for (auto x : d.unique_reps) if (degree[x] < 3) sparse.push_back(x);
    if (sparse.size() > 1)
        seed_pass<secondary>(d,sparse,code,owner,threads,flank-1,minimum,direct,stats);
    // Score once but apply quotas from both endpoints.
    for (size_t x = direct.size(); x-- > 0; )
        for (auto p : direct[x]) direct[p.y].push_back({uint32_t(x),-p.diag,p.merit,p.band});
    #pragma omp parallel num_threads(threads)
    {
        std::vector<Pairs> by_species(d.species_names.size());
        #pragma omp for schedule(dynamic,32)
        for (auto x : d.unique_reps) {
            auto& pairs = direct[x];
            for (auto p : pairs) by_species[d.proteins[p.y].species].push_back(p);
            pairs.clear();
            for (size_t s = 0; s < by_species.size(); ++s) {
                auto& v = by_species[s];
                int n = std::min<int>(v.size(),s == d.proteins[x].species ? 56 : 18);
                std::partial_sort(v.begin(),v.begin()+n,v.end(),stronger);
                int factor = s == d.proteins[x].species ? 6 : 4;
                for (int k = 0; k < n && (k < 3 || int64_t(v[k].merit)*factor >= v[0].merit); ++k)
                    pairs.push_back(v[k]);
                v.clear();
            }
        }
    }
    canonicalize(direct,threads);
    stats.filter_s = omp_get_wtime()-start-stats.index_s;
    return direct;
}

// Keep the closest neighbors and a route to each represented species.
// A dense paralog group should not crowd all cross-species links out.
Lists close_gaps(const Dataset& d, const Lists& scored, const HitLists& hits, int threads) {
    Lists adj(d.proteins.size());
    for (auto& row : hits) for (auto& h : row) if (h.evalue <= 1e-5f) {
        int diag = (h.yb-h.xb+h.ye-h.xe)/2;
        adj[h.x].push_back({h.y,diag,h.score});
        adj[h.y].push_back({h.x,-diag,h.score});
    }
    auto species = [&](uint32_t y) { return d.proteins[y].species; };
    const size_t ns = d.species_names.size();
    #pragma omp parallel num_threads(threads)
    {
        std::vector<int> seen(ns);
        #pragma omp for schedule(dynamic,64)
        for (auto& v : adj) {
            std::fill(seen.begin(),seen.end(),0);
            std::sort(v.begin(),v.end(),stronger);
            size_t n = 0;
            for (auto p : v) {
                if (++seen[species(p.y)] <= 1 || n < 10) v[n++] = p;
            }
            v.resize(n);
        }
    }
    Lists extra(d.proteins.size());
    #pragma omp parallel num_threads(threads)
    {
        std::vector<uint32_t> stamp(d.proteins.size(),UINT32_MAX);
        std::vector<int> covered(ns);
        #pragma omp for schedule(dynamic,64)
        for (auto x : d.unique_reps) {
            if (adj[x].empty()) continue;
            std::fill(covered.begin(),covered.end(),0);
            for (auto& p : adj[x]) ++covered[species(p.y)];
            bool missing = false;
            for (size_t s = 0; s < ns; ++s) if (s != species(x) && !covered[s]) missing = true;
            stamp[x] = x;
            for (auto& p : scored[x]) stamp[p.y] = x;
            for (auto& p : adj[x]) stamp[p.y] = x;
            auto& v = extra[x];
            int ia = 0;
            for (auto& a : adj[x]) {
                int ib = 0;
                for (auto& b : adj[a.y]) {
                    if (stamp[b.y] != x && ((ia < 10 && ib < 10) || !covered[species(b.y)])) {
                        v.push_back({b.y,a.diag+b.diag,std::min(a.merit,b.merit)});
                        stamp[b.y] = x;
                    }
                    if (missing && ia < 3 && ib < 3 && b.y != x) {
                        for (auto& c : adj[b.y]) {
                            if (stamp[c.y] == x || covered[species(c.y)]) continue;
                            v.push_back({c.y,a.diag+b.diag+c.diag,std::min({a.merit,b.merit,c.merit})});
                            stamp[c.y] = x;
                        }
                    }
                    ++ib;
                }
                ++ia;
            }
            // Bound rescue work in families with many copies.
            if (v.size() > 16) {
                std::partial_sort(v.begin(),v.begin()+16,v.end(),[&](auto& a, auto& b) {
                    bool ma = !covered[species(a.y)], mb = !covered[species(b.y)];
                    return ma != mb ? ma : stronger(a,b);
                });
                v.resize(16);
            }
        }
    }
    canonicalize(extra,threads);
    #pragma omp parallel for schedule(dynamic,64) num_threads(threads)
    for (auto x : d.unique_reps) {
        auto it = scored[x].begin();
        std::erase_if(extra[x],[&](auto& p) {
            while (it != scored[x].end() && it->y < p.y) ++it;
            return it != scored[x].end() && it->y == p.y;
        });
    }
    return extra;
}
}

std::vector<Aln> seeded_search(const Dataset& d, int threads, SearchStats& stats) {
    stats.exhaustive = false;
    auto pairs = select_pairs(d,threads,stats);
    double start = omp_get_wtime();
    HitLists hits(d.proteins.size());
    #pragma omp parallel for schedule(dynamic,4) num_threads(threads)
    for (auto x : d.unique_reps) {
        auto& v = pairs[x];
        auto first = v.begin();
        for (int band : {16,32,64,192}) {
            auto split = std::partition(first,v.end(),[&](auto& p) { return p.band == band; });
            score(d,x,std::span(first,split),band,hits[x]);
            first = split;
            if (first == v.end()) break;
        }
        std::sort(v.begin(),v.end(),[](auto& a, auto& b) { return a.y < b.y; });
    }
    stats.align_s = omp_get_wtime()-start;
    start = omp_get_wtime();
    auto extra = close_gaps(d,pairs,hits,threads);
    stats.candidates_scored = 0;
    for (auto x : d.unique_reps) stats.candidates_scored += pairs[x].size()+extra[x].size();
    #pragma omp parallel for schedule(dynamic,4) num_threads(threads)
    for (auto x : d.unique_reps) {
        score(d,x,extra[x],48,hits[x]);
        std::sort(hits[x].begin(),hits[x].end(),[](auto& a, auto& b) { return a.y < b.y; });
    }
    auto result = collect(hits);
    finish(result,stats,true);
    stats.closure_s = omp_get_wtime()-start;
    return result;
}
}

std::vector<Aln> run_stage1_search(const Dataset& d, int threads, SearchStats* stats) {
    SearchStats s;
    if (stats) s.parse_s = stats->parse_s;
    uint64_t total = 0;
    for (auto id : d.unique_reps) {
        uint64_t n = d.proteins[id].length;
        s.total_dp_cells += total*n;
        total += n;
    }
    s.exhaustive = s.total_dp_cells <= 1000000000000ULL;
    threads = std::max(threads,1);
    auto result = s.exhaustive ? detail::exhaustive(d,threads,s) : detail::seeded_search(d,threads,s);
    std::fprintf(stderr,"[stage1] mode=%s index=%.3fs filter=%.3fs align=%.3fs closure=%.3fs cands=%llu alns=%llu\n",
                 s.exhaustive ? "exhaustive" : "seeded",s.index_s,s.filter_s,s.align_s,s.closure_s,
                 (unsigned long long)s.candidates_scored,(unsigned long long)s.alignments_kept);
    if (stats) *stats = s;
    return result;
}
}
