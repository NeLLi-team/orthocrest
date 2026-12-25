#include "common.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <omp.h>
#include <span>
#include <tuple>

namespace orthocrest {
namespace detail {
void score_batch(const Dataset&, uint32_t, const uint32_t*, const int*, int, int, const int*, AlignDetail*, bool*);
namespace {
using Hits = std::vector<Aln>;
struct Candidate {
    uint32_t x, y;
    int diag, merit;
    auto key() const { return std::pair{x,y}; }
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

void canonicalize(Pairs& pairs) {
    for (auto& p : pairs) if (p.x > p.y) {
        std::swap(p.x,p.y);
        p.diag = -p.diag;
    }
    std::sort(pairs.begin(),pairs.end(),[](auto& a, auto& b) {
        if (a.key() != b.key()) return a.key() < b.key();
        return a.merit != b.merit ? a.merit > b.merit : a.diag < b.diag;
    });
    auto end = std::unique(pairs.begin(),pairs.end(),[](auto& a, auto& b) { return a.key() == b.key(); });
    pairs.erase(end,pairs.end());
}

uint16_t small(uint32_t n) { return uint16_t(std::min(n,65535u)); }

void score(const Dataset& d, std::span<const Candidate> pairs, int band, Hits& hits, bool screen = false) {
    if (pairs.empty()) return;
    uint32_t x = pairs.front().x;
    const auto& q = d.proteins[x];
    double limit = band ? 10 : 20;
    Pairs retry;
    for (size_t i = 0; i < pairs.size(); i += 16) {
        int n = std::min<size_t>(16,pairs.size()-i);
        uint32_t ys[16];
        int diag[16], cut[16];
        AlignDetail a[16];
        bool edge[16];
        for (int l = 0; l < n; ++l) {
            ys[l] = pairs[i+l].y;
            diag[l] = pairs[i+l].diag;
            const auto& p = d.proteins[ys[l]];
            double space = std::max(double(q.length)*d.species_residues[p.species],
                                    double(p.length)*d.species_residues[q.species]);
            // Leave room for rounding the final E-value to float at the boundary.
            cut[l] = std::max(22,int(std::ceil(std::log(std::max(1.,.041*space/limit))/.267-1e-6)));
        }
        score_batch(d,x,ys,diag,n,band,screen ? nullptr : cut,a,edge);
        for (int l = 0; l < n; ++l) {
            const auto& r = a[l];
            if (edge[l] && band < 192) {
                retry.push_back(pairs[i+l]);
                continue;
            }
            if (r.score < cut[l]) continue;
            if (screen) {
                retry.push_back(pairs[i+l]);
                continue;
            }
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
    if (!retry.empty()) score(d,retry,2*band,hits);
}

void finish(Hits& h, SearchStats& stats) {
    std::sort(h.begin(),h.end(),[](auto& a, auto& b) { return std::tie(a.x,a.y) < std::tie(b.x,b.y); });
    // Include the alignment padding in the byte-for-byte reproducibility guarantee.
    for (auto& a : h) {
        auto p = reinterpret_cast<unsigned char*>(&a);
        std::fill(p+offsetof(Aln,identical)+sizeof(a.identical),p+offsetof(Aln,mask_x),0);
    }
    stats.alignments_kept = h.size();
}

Hits exhaustive(const Dataset& d, int threads, SearchStats& stats) {
    double start = omp_get_wtime();
    auto ids = d.unique_reps;
    std::sort(ids.begin(),ids.end(),[&](auto a, auto b) {
        return std::tie(d.proteins[a].length,a) < std::tie(d.proteins[b].length,b);
    });
    std::vector<Hits> parts(threads);
    #pragma omp parallel num_threads(threads)
    {
        Pairs pairs;
        #pragma omp for schedule(dynamic)
        for (auto x : d.unique_reps) {
            pairs.clear();
            for (auto y : ids) if (x < y) pairs.push_back({x,y,0,0});
            // Use two rolling rows for the screen. Rebatch passing lanes for traceback.
#ifdef __AVX2__
            constexpr bool screen = true;
#else
            constexpr bool screen = false;
#endif
            score(d,pairs,0,parts[omp_get_thread_num()],screen);
        }
    }
    auto hits = collect(parts);
    // A marginal pair qualifies if it ranks high enough from either endpoint.
    std::vector<std::vector<uint32_t>> adj(d.proteins.size());
    std::vector<bool> keep(hits.size());
    for (size_t i = 0; i < hits.size(); ++i) {
        adj[hits[i].x].push_back(i);
        adj[hits[i].y].push_back(i);
    }
    for (auto x : ids) {
        std::vector<int> rank(d.species_names.size());
        auto other = [&](auto i) { return hits[i].x ^ hits[i].y ^ x; };
        std::sort(adj[x].begin(),adj[x].end(),[&](auto i, auto j) {
            return hits[i].score != hits[j].score ? hits[i].score > hits[j].score : other(i) < other(j);
        });
        for (auto i : adj[x]) {
            auto s = d.proteins[other(i)].species;
            if (++rank[s] <= (s == d.proteins[x].species ? 40 : 12) || hits[i].evalue <= 10) keep[i] = true;
        }
    }
    size_t n = 0;
    for (size_t i = 0; i < hits.size(); ++i) if (keep[i]) hits[n++] = hits[i];
    hits.resize(n);
    stats.candidates_scored = ids.empty() ? 0 : ids.size()*(ids.size()-1)/2;
    finish(hits,stats);
    stats.align_s = omp_get_wtime()-start;
    return hits;
}

constexpr uint8_t reduced[21] = {0,1,2,2,3,4,4,5,6,7,8,1,8,9,10,11,11,9,9,7,255};
constexpr int shape[2][8] = {{0,1,3,5,7,8,10,12},{0,2,3,4,6,9,11,12}};
struct Index {
    std::vector<uint32_t> begin, targets;
    std::vector<uint8_t> count;
    int span;
};

Index build_index(const Dataset& d, const std::vector<uint8_t>& code, const int* pattern,
                  int weight, int threads) {
    constexpr int bins = 4096, cap = 24;
    int span = pattern[weight-1]+1;
    std::vector<std::vector<uint64_t>> chunks(bins*threads);
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (auto x : d.unique_reps) {
        auto& p = d.proteins[x];
        auto bucket = chunks.data()+omp_get_thread_num()*bins;
        for (int i = 0; i+span <= int(p.length); ++i) {
            uint32_t pos = p.offset+i, key = 0;
            int k = 0;
            for (; k < weight; ++k) {
                auto c = code[pos+pattern[k]];
                if (c == 255) break;
                key = 12*key+c;
            }
            if (k < weight) continue;
            key *= 2654435761u;
            bucket[key>>20].push_back((uint64_t(key)<<32)|pos);
        }
    }
    std::vector<uint32_t> start(bins+1);
    for (int b = 0; b < bins; ++b) {
        start[b+1] = start[b];
        for (int t = 0; t < threads; ++t) start[b+1] += chunks[t*bins+b].size();
    }
    Index idx;
    idx.span = span;
    idx.begin.resize(code.size());
    idx.count.resize(code.size());
    idx.targets.resize(start.back());
    #pragma omp parallel for schedule(dynamic) num_threads(threads)
    for (int b = 0; b < bins; ++b) {
        std::vector<uint64_t> v;
        v.reserve(start[b+1]-start[b]);
        for (int t = 0; t < threads; ++t) {
            auto& part = chunks[t*bins+b];
            v.insert(v.end(),part.begin(),part.end());
        }
        std::sort(v.begin(),v.end());
        auto group_end = [&](size_t i, size_t stop) {
            size_t j = i+1;
            while (j < stop && (v[j]>>32) == (v[i]>>32)) ++j;
            return j;
        };
        for (size_t i = 0, end; i < v.size(); i = end) {
            end = group_end(i,v.size());
            if (end-i <= 1) continue;
            if (end-i > cap) {
                // Padding separates flanks of adjacent proteins. Split common keys more finely.
                for (size_t j = i; j < end; ++j) {
                    uint32_t pos = v[j], f = code[pos+span];
                    if (end-i > 96) f = 256*f+(pos ? code[pos-1] : 255);
                    if (end-i > 1024) f = 256*f+code[pos+span+1];
                    v[j] = (uint64_t(f)<<32)|pos;
                }
                std::sort(v.begin()+i,v.begin()+end);
            }
            for (size_t j = i, k; j < end; j = k) {
                k = group_end(j,end);
                if (k-j < 2) continue;
                uint32_t at = start[b]+j;
                int n = std::min<size_t>(cap,k-j);
                for (int l = 0; l < n; ++l) idx.targets[at+l] = v[j+(2*l+1)*(k-j)/(2*n)];
                for (size_t l = j; l < k; ++l) {
                    uint32_t pos = v[l];
                    idx.begin[pos] = at;
                    idx.count[pos] = n;
                }
            }
        }
    }
    return idx;
}

// Score a 48-residue window around the seed. Extend promising diagonals
// until the running score drops 18 points below the best endpoint.
int ungapped(const uint8_t* a, const uint8_t* b, int left, int right, int span, int& covered) {
    int seed = 0;
    for (int k = 0; k < span; ++k) seed += BLOSUM62[a[k]][b[k]];
    int radius = (48-span)/2;
    auto extend = [&](int from, int step, int stop, int& end) {
        int best = 0, score = 0;
        for (int k = 0; k < stop; ++k, from += step) {
            score += BLOSUM62[a[from]][b[from]];
            if (score > best) { best = score; end = k+1; }
            if (best-score > 18 || (k == radius && seed+best < 24)) break;
        }
        return best;
    };
    int unused = 0;
    return seed+extend(-1,-1,left,unused)+extend(span,1,right-span,covered);
}

Pairs select_pairs(const Dataset& d, int threads, SearchStats& stats) {
    double start = omp_get_wtime();
    std::vector<uint8_t> code(d.seq_pool.size(),255);
    std::vector<uint32_t> owner(d.seq_pool.size()/SEQ_PAD+1);
    uint64_t residues = 0;
    for (auto x : d.unique_reps) {
        auto& p = d.proteins[x];
        residues += p.length;
        for (uint32_t i = 0; i < p.length; ++i) {
            uint32_t pos = p.offset+i;
            if (!d.mask_pool[pos]) code[pos] = reduced[d.seq_pool[pos]];
            owner[pos/SEQ_PAD] = x;
        }
    }
    int weight = residues < 200000 ? 5 : residues < 3000000 ? 6 : residues < 25000000 ? 7 : 8;
    Index idx[2];
    for (int s = 0; s < 2; ++s) idx[s] = build_index(d,code,shape[s],weight,threads);
    stats.index_s = omp_get_wtime()-start;
    start = omp_get_wtime();
    uint64_t checks = 0;
    std::vector<Pairs> parts(threads);
    #pragma omp parallel num_threads(threads) reduction(+:checks)
    {
        struct Best { int merit, diag, until; };
        std::vector<Best> best(d.proteins.size());
        std::vector<Pairs> by_species(d.species_names.size());
        std::vector<uint32_t> touched;
        auto& pairs = parts[omp_get_thread_num()];
        #pragma omp for schedule(dynamic,8)
        for (auto x : d.unique_reps) {
            const auto& q = d.proteins[x];
            for (int i = 0; i < int(q.length); ++i) {
                uint32_t pos = q.offset+i;
                for (const auto& index : idx) {
                    int n = index.count[pos];
                    for (int k = 0; k < n; ++k) {
                        uint32_t other = index.targets[index.begin[pos]+k], y = owner[other/SEQ_PAD];
                        if (x == y) continue;
                        const auto& p = d.proteins[y];
                        int j = other-p.offset, diag = j-i;
                        auto& b = best[y];
                        if (b.merit && b.diag == diag && i < b.until) continue;
                        ++checks;
                        int covered = 0;
                        int s = ungapped(d.seq_pool.data()+pos,d.seq_pool.data()+other,std::min(i,j),
                                         std::min(q.length-i,p.length-j),index.span,covered);
                        if (s < 21+6*(weight-5) || s <= b.merit) continue;
                        if (!b.merit) touched.push_back(y);
                        b = {s,diag,i+covered+1};
                    }
                }
            }
            for (auto y : touched) {
                auto& b = best[y];
                by_species[d.proteins[y].species].push_back({x,y,b.diag,b.merit});
                b.merit = 0;
            }
            touched.clear();
            for (size_t s = 0; s < by_species.size(); ++s) {
                auto& v = by_species[s];
                int n = std::min<int>(v.size(),s == q.species ? 40 : 12);
                std::partial_sort(v.begin(),v.begin()+n,v.end(),[](auto& a, auto& b) {
                    return a.merit != b.merit ? a.merit > b.merit : a.y < b.y;
                });
                for (int k = 0; k < n && (k < 3 || v[k].merit*4 >= v[0].merit); ++k) pairs.push_back(v[k]);
                v.clear();
            }
        }
    }
    auto pairs = collect(parts);
    canonicalize(pairs);
    stats.seed_pairs_checked = checks;
    stats.filter_s = omp_get_wtime()-start;
    return pairs;
}

Hits align_candidates(const Dataset& d, const Pairs& pairs, int threads) {
    std::vector<Hits> parts(threads);
    std::vector<size_t> start;
    for (size_t i = 0; i < pairs.size(); ++i)
        if (!i || pairs[i].x != pairs[i-1].x) start.push_back(i);
    start.push_back(pairs.size());
    #pragma omp parallel for schedule(dynamic,4) num_threads(threads)
    for (size_t i = 1; i < start.size(); ++i)
        score(d,std::span(pairs).subspan(start[i-1],start[i]-start[i-1]),48,parts[omp_get_thread_num()]);
    return collect(parts);
}

Pairs close_once(const Dataset& d, const Pairs& scored, const Hits& hits, int threads) {
    std::vector<Pairs> adj(d.proteins.size());
    for (auto& h : hits) if (h.evalue <= 1e-5f) {
        int diag = (h.yb-h.xb+h.ye-h.xe)/2;
        adj[h.x].push_back({h.x,h.y,diag,h.score});
        adj[h.y].push_back({h.y,h.x,-diag,h.score});
    }
    for (auto& v : adj) {
        size_t n = std::min<size_t>(10,v.size());
        std::partial_sort(v.begin(),v.begin()+n,v.end(),[](auto& a, auto& b) {
            return a.merit != b.merit ? a.merit > b.merit : a.y < b.y;
        });
        v.resize(n);
    }
    std::vector<Pairs> parts(threads);
    #pragma omp parallel for schedule(dynamic,64) num_threads(threads)
    for (auto x : d.unique_reps) {
        auto& extra = parts[omp_get_thread_num()];
        for (auto& a : adj[x]) for (auto& b : adj[a.y]) {
            if (x == b.y) continue;
            extra.push_back({x,b.y,a.diag+b.diag,std::min(a.merit,b.merit)});
        }
    }
    auto extra = collect(parts);
    canonicalize(extra);
    auto it = scored.begin();
    std::erase_if(extra,[&](const Candidate& c) {
        while (it != scored.end() && it->key() < c.key()) ++it;
        return it != scored.end() && it->key() == c.key();
    });
    return extra;
}
}

std::vector<Aln> seeded_search(const Dataset& d, int threads, SearchStats& stats) {
    stats.exhaustive = false;
    auto pairs = select_pairs(d,threads,stats);
    double start = omp_get_wtime();
    auto hits = align_candidates(d,pairs,threads);
    stats.align_s = omp_get_wtime()-start;
    start = omp_get_wtime();
    auto extra = close_once(d,pairs,hits,threads);
    auto recovered = align_candidates(d,extra,threads);
    stats.candidates_scored = pairs.size()+extra.size();
    hits.insert(hits.end(),recovered.begin(),recovered.end());
    finish(hits,stats);
    stats.closure_s = omp_get_wtime()-start;
    return hits;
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
    if (stats) *stats = s;
    return result;
}
}
