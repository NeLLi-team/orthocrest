#include "common.hpp"
#include <algorithm>
#include <bit>
#include <climits>
#include <cmath>
#include <cstring>
#include <limits>
#include <type_traits>
#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace orthocrest {
const int8_t BLOSUM62[21][21] = {
    { 4,-1,-2,-2, 0,-1,-1, 0,-2,-1,-1,-1,-1,-2,-1, 1, 0,-3,-2, 0,-1},
    {-1, 5, 0,-2,-3, 1, 0,-2, 0,-3,-2, 2,-1,-3,-2,-1,-1,-3,-2,-3,-1},
    {-2, 0, 6, 1,-3, 0, 0, 0, 1,-3,-3, 0,-2,-3,-2, 1, 0,-4,-2,-3,-1},
    {-2,-2, 1, 6,-3, 0, 2,-1,-1,-3,-4,-1,-3,-3,-1, 0,-1,-4,-3,-3,-1},
    { 0,-3,-3,-3, 9,-3,-4,-3,-3,-1,-1,-3,-1,-2,-3,-1,-1,-2,-2,-1,-1},
    {-1, 1, 0, 0,-3, 5, 2,-2, 0,-3,-2, 1, 0,-3,-1, 0,-1,-2,-1,-2,-1},
    {-1, 0, 0, 2,-4, 2, 5,-2, 0,-3,-3, 1,-2,-3,-1, 0,-1,-3,-2,-2,-1},
    { 0,-2, 0,-1,-3,-2,-2, 6,-2,-4,-4,-2,-3,-3,-2, 0,-2,-2,-3,-3,-1},
    {-2, 0, 1,-1,-3, 0, 0,-2, 8,-3,-3,-1,-2,-1,-2,-1,-2,-2, 2,-3,-1},
    {-1,-3,-3,-3,-1,-3,-3,-4,-3, 4, 2,-3, 1, 0,-3,-2,-1,-3,-1, 3,-1},
    {-1,-2,-3,-4,-1,-2,-3,-4,-3, 2, 4,-2, 2, 0,-3,-2,-1,-2,-1, 1,-1},
    {-1, 2, 0,-1,-3, 1, 1,-2,-1,-3,-2, 5,-1,-3,-1, 0,-1,-3,-2,-2,-1},
    {-1,-1,-2,-3,-1, 0,-2,-3,-2, 1, 2,-1, 5, 0,-2,-1,-1,-1,-1, 1,-1},
    {-2,-3,-3,-3,-2,-3,-3,-3,-1, 0, 0,-3, 0, 6,-4,-2,-2, 1, 3,-1,-1},
    {-1,-2,-2,-1,-3,-1,-1,-2,-2,-3,-3,-1,-2,-4, 7,-1,-1,-4,-3,-2,-1},
    { 1,-1, 1, 0,-1, 0, 0, 0,-1,-2,-2, 0,-1,-2,-1, 4, 1,-3,-2,-2,-1},
    { 0,-1, 0,-1,-1,-1,-1,-2,-2,-1,-1,-1,-1,-2,-1, 1, 5,-2,-2, 0,-1},
    {-3,-3,-4,-4,-2,-2,-3,-2,-2,-3,-2,-3,-1, 1,-4,-3,-2,11, 2,-3,-1},
    {-2,-2,-2,-3,-2,-1,-2,-3, 2,-1,-1,-2,-1, 3,-3,-2,-2, 2, 7,-1,-1},
    { 0,-3,-3,-3,-1,-2,-2,-3,-3, 3, 1,-2, 1,-1,-2,-2, 0,-3,-1, 4,-1},
    {-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1}
};

const double AA_BG_FREQ[20] = {
    .07805,.05129,.04487,.05364,.01925,.04264,.06295,.07377,.02199,.05142,
    .09019,.05744,.02243,.03856,.05203,.07120,.05841,.01330,.03216,.06441
};

uint8_t encode_aa(char c) {
    constexpr uint8_t table[] = {0,20,4,3,6,13,7,8,9,20,11,10,12,2,20,14,5,1,15,16,20,19,17,20,18,20};
    unsigned i = (static_cast<unsigned char>(c) | 32u)-'a';
    return i < 26 ? table[i] : AA_UNKNOWN;
}
char decode_aa(uint8_t a) { return "ARNDCQEGHILKMFPSTWYVX"[std::min(a,AA_UNKNOWN)]; }

uint64_t compute_footprint_mask(uint32_t beg, uint32_t end, uint32_t n) {
    if (beg >= n || beg >= end) return 0;
    int lo = 64ULL*beg/n, hi = (64ULL*std::min(n,end)-1)/n;
    return (UINT64_MAX << lo) & (UINT64_MAX >> (63-hi));
}
float compute_evalue(int32_t score, uint32_t qlen, uint64_t db) {
    if (!qlen || !db) return 0;
    double e = .041*qlen*db*std::exp(-.267*score);
    return float(std::min(e,double(std::numeric_limits<float>::max())));
}
float compute_aln_distance(int32_t score, int32_t sx, int32_t sy, uint32_t len) {
    double base = -.52*len, denom = .5*(double(sx)+sy)-base;
    double ratio = denom > 0 ? (score-base)/denom : 1e-4;
    return float(-std::log(std::clamp(ratio,1e-4,1.0)));
}

namespace {
constexpr int first_gap = GAP_OPEN+GAP_EXT;
struct Pair {
    const uint8_t *a, *b;
    const int8_t *ca, *cb;
    bool bias;
    Pair(const Dataset& d, uint32_t x, uint32_t y, bool use) :
        a(d.seq_pool.data()+d.proteins[x].offset), b(d.seq_pool.data()+d.proteins[y].offset),
        ca(use ? d.comp_bias_pool.data()+d.proteins[x].offset : nullptr),
        cb(use ? d.comp_bias_pool.data()+d.proteins[y].offset : nullptr), bias(use) {}
    int operator()(int i, int j) const {
        int s = bias ? ca[i]+cb[j] : 0;
        return BLOSUM62[a[i]][b[j]] + (s < 0 ? s-2 : s+2)/4;
    }
    int raw(int i, int j) const { return BLOSUM62[a[i]][b[j]]; }
    bool same(int i, int j) const { return a[i] == b[j]; }
};

struct Columns {
    const uint8_t* seq;
    const Profile& p;
    int operator()(int i, int j) const { return p.scores[j*AA_ALPHABET+seq[i]]; }
    int raw(int i, int j) const { return (*this)(i,j); }
    bool same(int, int) const { return false; }
};

template<class Scores, class Step>
AlignDetail walk(const Scores& sub, Step step, int m, int n, int i, int j, int score,
                 int band, int diag, bool& edge, bool trace) {
    AlignDetail a;
    if (i < 0 || j < 0) return a;
    a.score = score;
    a.xe = i+1;
    a.ye = j+1;
    int xend = i+1, yend = j+1;
    auto mark = [&] {
        a.mask_x |= compute_footprint_mask(i+1,xend,m);
        a.mask_y |= compute_footprint_mask(j+1,yend,n);
    };
    while (i >= 0 && j >= 0) {
        int move = step(i,j);
        if (move == INT_MAX) break;
        if (band && std::abs(j-i-diag) >= band-3) edge = true;
        if (!move) {
            a.raw_score += sub.raw(i,j);
            ++a.aligned_len;
            a.identical += sub.same(i,j);
            if (trace) a.trace.emplace_back(i,j);
            --i;
            --j;
        } else {
            mark();
            if (move > 0) i -= move;
            else j += move;
            a.raw_score -= GAP_OPEN+std::abs(move)*GAP_EXT;
            xend = i+1;
            yend = j+1;
        }
    }
    mark();
    a.xb = i+1;
    a.yb = j+1;
    std::reverse(a.trace.begin(),a.trace.end());
    return a;
}

// Prefer diagonal, then the shortest gap, then vertical.
template<class Scores, class Cell>
AlignDetail recover(const Scores& sub, Cell cell, int m, int n, int i, int j,
                    int band, int diag, bool& edge, bool trace) {
    auto step = [&](int x, int y) {
        int h = cell(x,y);
        if (!h) return INT_MAX;
        if (h == cell(x-1,y-1)+sub(x,y)) return 0;
        // Finish looking left before visiting older rows. Interleaving the
        // two scans would repeatedly replay the current row for long gaps.
        int left = INT_MAX;
        for (int k = 1; k <= y; ++k) {
            int score = cell(x,y-k);
            if (score == h+GAP_OPEN+k*GAP_EXT) { left = k; break; }
            // Any longer optimal gap would have scored at least this
            // much on the way through the current cell.
            if (score < h+k*GAP_EXT) break;
        }
        for (int k = 1; k <= x && k <= left; ++k)
            if (cell(x-k,y) == h+GAP_OPEN+k*GAP_EXT) return k;
        return -left;
    };
    return walk(sub,step,m,n,i,j,i < 0 ? 0 : cell(i,j),band,diag,edge,trace);
}

AlignDetail banded_scalar(const Pair& sub, int m, int n, int band, int diag, bool& edge) {
    if (!m || !n) return {};
    int width = 2*band+1, pitch = width+2;
    auto left = [=](int i) { return i+diag-band; };
    // For long alignments save H and F at block boundaries. Replay a block
    // only if the traceback enters it, using O(width * sqrt(m)) space.
    int block = size_t(pitch)*m <= 4000000 ? m : std::min(m,std::max(16,int(std::sqrt(2.*m))));
    std::vector<int> h(size_t(pitch)*(block+1)), f(pitch);
    std::vector<int> checkpoints(size_t(pitch)*2*((m-1)/block));
    int best = 0, bi = -1, bj = -1, base = 0;
    auto fill = [&](int start) {
        base = start;
        if (start) {
            auto saved = checkpoints.data()+size_t(start/block-1)*2*pitch;
            std::copy_n(saved,pitch,h.data());
            std::copy_n(saved+pitch,pitch,f.data());
        } else {
            std::fill_n(h.data(),pitch,0);
            std::fill(f.begin(),f.end(),0);
        }
        for (int i = start; i < std::min(m,start+block); ++i) {
            int* row = h.data()+size_t(i-start+1)*pitch+1;
            int* prev = row-pitch+1;
            int e = 0, from = left(i);
            #pragma GCC unroll 2
            for (int k = 0; k < width; ++k) {
                int j = from+k;
                f[k] = std::max(prev[k]-first_gap,f[k+1]-GAP_EXT);
                if (j < 0 || j >= n) { row[k] = 0; continue; }
                e = std::max(row[k-1]-first_gap,e-GAP_EXT);
                int s = std::max({0,prev[k-1]+sub(i,j),e,f[k]});
                row[k] = s;
                if (s > best) { best = s; bi = i; bj = j; }
            }
        }
        if (start+block < m) {
            auto saved = checkpoints.data()+size_t(start/block)*2*pitch;
            std::copy_n(h.data()+size_t(block)*pitch,pitch,saved);
            std::copy_n(f.data(),pitch,saved+pitch);
        }
    };
    for (int i = 0; i < m; i += block) fill(i);
    auto cell = [&](int i, int j) {
        int k = j-left(i);
        if (i < 0 || k < 0 || k >= width) return 0;
        if (i < base-1 || i >= base+block) fill(i/block*block);
        return h[size_t(i-base+1)*pitch+k+1];
    };
    return recover(sub,cell,m,n,bi,bj,band,diag,edge,false);
}

// Each direction byte records all ties and both possible gap openings.
// The no-map path uses only score rows. Keep the most recent row at each
// radix-eight boundary so exact interval and mask recovery can replay short
// prefixes without a directions matrix.
enum Direction { Stop=1, Match=2, Up=4, Left=8, OpenUp=16, OpenLeft=32 };

struct Peak { int score = 0, i = -1, j = -1; };

template<class Scores>
struct PlainRows {
    static constexpr int lanes = 1;
    struct Cell { int h, f; };
    const Scores& sub;
    int width;
    int index(int j) const { return j; }
    int get(const Cell* row, int j) const { return row[j].h; }

    template<bool Trace, bool Find>
    void fill(int i, const Cell* prev, Cell* row, uint8_t* dir, Peak& best) const {
        int e = 0;
        for (int j = 0; j < width; ++j) {
            int d = (j ? prev[j-1].h : 0)+sub(i,j), f = prev[j].f;
            int h = std::max({0,d,e,f}), open = h-first_gap;
            row[j] = {h,std::max(open,f-GAP_EXT)};
            if constexpr (Trace)
                dir[j] = (!h)*Stop+(h==d)*Match+(h==f)*Up+(h==e)*Left+
                         (open>=f-GAP_EXT)*OpenUp+(open>=e-GAP_EXT)*OpenLeft;
            e = std::max(open,e-GAP_EXT);
            if constexpr (Find) if (h > best.score) best = {h,i,j};
        }
    }
};

#ifdef __AVX2__
struct V { __m256i v; };

inline __m256i shift_lane(__m256i v) {
    return _mm256_alignr_epi8(v,_mm256_permute2x128_si256(v,v,0x08),14);
}

// Stripes store columns k, k+width, ... in one register. Only horizontal
// gaps can cross a stripe boundary after the diagonal has been shifted.
template<class Scores>
struct Stripes {
    static constexpr int lanes = 16;
    struct Cell { __m256i h, f; };
    const Scores& sub;
    int width;
    std::vector<V> table;
    static constexpr bool pair = std::is_same_v<Scores,Pair>;

    Stripes(const Scores& s, int n) : sub(s), width((n+15)/16), table(AA_ALPHABET*width) {
        for (int a = 0; a < AA_ALPHABET; ++a) {
            for (int k = 0; k < width; ++k) {
                alignas(32) int16_t v[16];
                for (int l = 0; l < 16; ++l) {
                    int j = l*width+k;
                    if (j >= n) v[l] = -16384;
                    else if constexpr (pair) {
                        int b = s.bias ? s.cb[j] : 0;
                        v[l] = 512*BLOSUM62[a][s.b[j]]+256+129*b;
                    } else v[l] = s.p.scores[size_t(j)*AA_ALPHABET+a];
                }
                table[a*width+k].v = _mm256_load_si256((const __m256i*)v);
            }
        }
    }

    int index(int j) const { return j%width*16+j/width; }
    int get(const Cell* row, int j) const {
        int16_t h;
        std::memcpy(&h,reinterpret_cast<const char*>(&row[j%width].h)+2*(j/width),2);
        return h;
    }

    template<bool Trace, bool Find>
    void fill(int i, const Cell* prev, Cell* row, uint8_t* dir, Peak& best) const {
        const auto zero = _mm256_setzero_si256();
        const auto gap = _mm256_set1_epi16(first_gap), ext = _mm256_set1_epi16(GAP_EXT);
        const V* p;
        auto bias = zero;
        if constexpr (pair) {
            p = table.data()+sub.a[i]*width;
            if (sub.bias) bias = _mm256_set1_epi16(129*sub.ca[i]);
        } else p = table.data()+sub.seq[i]*width;
        auto high = zero, e = zero;
        auto first = shift_lane(prev[width-1].h), diag = first;
        auto substitution = [&](int k) {
            if constexpr (pair) return _mm256_srai_epi16(_mm256_add_epi16(p[k].v,bias),9);
            else return p[k].v;
        };
        for (int k = 0; k < width; ++k) {
            auto d = _mm256_adds_epi16(diag,substitution(k)), f = prev[k].f;
            diag = prev[k].h;
            auto h = _mm256_max_epi16(d,_mm256_max_epi16(e,f));
            auto open = _mm256_subs_epu16(h,gap);
            row[k] = {h,_mm256_max_epi16(open,_mm256_subs_epu16(f,ext))};
            if constexpr (Find) high = _mm256_max_epi16(h,high);
            e = _mm256_max_epi16(open,_mm256_subs_epu16(e,ext));
        }
        // Crossing a complete stripe costs width extensions. A carried
        // horizontal gap can never set a new maximum in this row.
        auto stride = _mm256_set1_epi16(std::min(INT16_MAX,width*GAP_EXT));
        e = shift_lane(e);
        for (;;) {
            auto next = _mm256_max_epi16(e,shift_lane(_mm256_subs_epu16(e,stride)));
            if (_mm256_movemask_epi8(_mm256_cmpeq_epi16(next,e)) == -1) break;
            e = next;
        }
        diag = first;
        for (int k = 0; k < width; ++k) {
            auto h = _mm256_max_epi16(row[k].h,e);
            auto open = _mm256_subs_epu16(h,gap);
            auto up = _mm256_max_epi16(open,row[k].f);
            row[k] = {h,up};
            auto ext_e = _mm256_subs_epu16(e,ext);
            if constexpr (Trace) {
                auto flag = [](__m256i x, __m256i y, int bit) {
                    return _mm256_and_si256(_mm256_cmpeq_epi16(x,y),_mm256_set1_epi16(bit));
                };
                auto d = _mm256_adds_epi16(diag,substitution(k));
                auto flags = flag(h,zero,Stop) | flag(h,d,Match) | flag(h,prev[k].f,Up) |
                             flag(h,e,Left) | flag(open,up,OpenUp);
                e = _mm256_max_epi16(ext_e,open);
                flags |= flag(open,e,OpenLeft);
                diag = prev[k].h;
                auto packed = _mm_packus_epi16(_mm256_castsi256_si128(flags),_mm256_extracti128_si256(flags,1));
                _mm_storeu_si128((__m128i*)(dir+k*16),packed);
            } else {
                if (!_mm256_movemask_epi8(_mm256_cmpgt_epi16(ext_e,open))) break;
                e = ext_e;
            }
        }
        if constexpr (Find) {
            if (!_mm256_movemask_epi8(_mm256_cmpgt_epi16(high,_mm256_set1_epi16(best.score)))) return;
            auto v = _mm_max_epi16(_mm256_castsi256_si128(high),_mm256_extracti128_si256(high,1));
            v = _mm_max_epi16(v,_mm_srli_si128(v,8));
            v = _mm_max_epi16(v,_mm_srli_si128(v,4));
            v = _mm_max_epi16(v,_mm_srli_si128(v,2));
            int h = _mm_extract_epi16(v,0);
            int lane = std::countr_zero(unsigned(_mm256_movemask_epi8(_mm256_cmpeq_epi16(high,_mm256_set1_epi16(h)))))/2;
            int j = lane*width;
            while (get(row,j) != h) ++j;
            best = {h,i,j};
        }
    }
};
#endif

template<bool Trace, class Rows>
AlignDetail align_rows(const Rows& r, int m, int n, bool trace) {
    using Cell = typename Rows::Cell;
    constexpr int lanes = Rows::lanes;
    const size_t pitch = size_t(r.width)*lanes;
    int slots = Trace ? 2 : 1+7*((std::bit_width(unsigned(m))+2)/3);
    std::vector<Cell> rows(size_t(r.width)*slots);
    std::vector<uint8_t> directions(Trace ? pitch*m : 0);
    int saved[1+7*((std::numeric_limits<int>::digits+2)/3)]{};
    Peak best;
    auto slot = [](int end) {
        if (!end) return 0;
        int level = std::countr_zero(unsigned(end))/3;
        return 7*level+((end>>(3*level))&7);
    };
    auto row = [&](int end) { return rows.data()+size_t(Trace ? end%2 : slot(end))*r.width; };
    for (int i = 0; i < m; ++i) {
        r.template fill<Trace,true>(i,row(i),row(i+1),Trace ? directions.data()+pitch*i : nullptr,best);
        if constexpr (!Trace) saved[slot(i+1)] = i+1;
    }
    if constexpr (lanes > 1)
        if (best.score == INT16_MAX) return align_rows<Trace>(PlainRows{r.sub,n},m,n,trace);
    bool edge = false;
    if constexpr (Trace) {
        auto at = [&](int i, int j) { return directions[pitch*i+r.index(j)]; };
        auto step = [&](int i, int j) {
            int bits = at(i,j);
            if (bits & Stop) return INT_MAX;
            if (bits & Match) return 0;
            for (int k = 1; ; ++k) {
                if ((bits & Up) && (at(i-k,j) & OpenUp)) return k;
                if ((bits & Left) && (at(i,j-k) & OpenLeft)) return -k;
            }
        };
        return walk(r.sub,step,m,n,best.i,best.j,best.score,0,0,edge,true);
    } else {
        auto cell = [&](int i, int j) {
            if (i < 0 || j < 0) return 0;
            int end = i+1;
            if (saved[slot(end)] != end) {
                int start = 0;
                for (int l = 1; l < slots; ++l) if (saved[l] <= end) start = std::max(start,saved[l]);
                for (int k = start; k < end; ++k) {
                    r.template fill<false,false>(k,row(k),row(k+1),nullptr,best);
                    saved[slot(k+1)] = k+1;
                }
            }
            return r.get(row(end),j);
        };
        return recover(r.sub,cell,m,n,best.i,best.j,0,0,edge,trace);
    }
}

template<class Scores>
AlignDetail exact(const Scores& sub, int m, int n, bool trace) {
    if (!m || !n) return {};
    auto run = [&](const auto& r) {
        if (trace && uint64_t(m)*n <= 64000000)
            return align_rows<true>(r,m,n,trace);
        return align_rows<false>(r,m,n,trace);
    };
#ifdef __AVX2__
    if (n >= 16) return run(Stripes(sub,n));
#endif
    return run(PlainRows{sub,n});
}
}

AlignDetail align_pair_exact(const Dataset& d, uint32_t x, uint32_t y, bool bias, bool trace) {
    if (x > y) {
        auto a = align_pair_exact(d,y,x,bias,trace);
        std::swap(a.xb,a.yb);
        std::swap(a.xe,a.ye);
        std::swap(a.mask_x,a.mask_y);
        for (auto& p : a.trace) std::swap(p.first,p.second);
        return a;
    }
    return exact(Pair(d,x,y,bias),d.proteins[x].length,d.proteins[y].length,trace);
}

ProfileHit align_seq_to_profile(const Dataset& d, uint32_t pid, const Profile& prof, uint64_t db, bool trace) {
    auto& p = d.proteins[pid];
    auto a = exact(Columns{d.seq_pool.data()+p.offset,prof},p.length,prof.length,trace);
    ProfileHit hit;
    hit.score = a.score;
    hit.evalue = compute_evalue(a.score,prof.length,db);
    hit.seq_beg = a.xb;
    hit.seq_end = a.xe;
    hit.prof_beg = a.yb;
    hit.prof_end = a.ye;
    hit.aligned_len = a.aligned_len;
    hit.seq_mask = a.mask_x;
    if (trace) {
        hit.prof_to_seq.assign(prof.length,-1);
        for (auto [i,j] : a.trace) hit.prof_to_seq[j] = i;
    }
    return hit;
}

namespace detail {
#ifdef __AVX2__
namespace {
struct Table {
    alignas(16) int8_t row[21][32];
    Table() {
        for (int a = 0; a < 21; ++a)
            for (int b = 0; b < 32; ++b) row[a][b] = b < 21 ? 4*BLOSUM62[a][b]+2 : -128;
    }
};

// Each lane follows one target. Padding is represented by the reserved
// negative entry in the second shuffle table, never by a real residue.
struct TargetColumn {
    __m128i lo, hi;
    __m256i bias;
};

void lanes(const Dataset& d, uint32_t x, const uint32_t* ys, const int* diag, int count,
           int band, AlignDetail* out, bool* edge) {
    static const Table table;
    const auto& q = d.proteins[x];
    int m = q.length, width = 2*band+1;
    int lengths[16]{}, start[16]{};
    uint32_t offset[16]{};
    int begin = m, end = 0;
    for (int l = 0; l < count; ++l) {
        const auto& p = d.proteins[ys[l]];
        offset[l] = p.offset;
        lengths[l] = p.length;
        start[l] = diag[l]-band;
        begin = std::min(begin,std::max(0,-diag[l]-band));
        end = std::max(end,std::min(m,lengths[l]-start[l]));
    }
    if (begin >= end) return;
    int cols = end-begin+width-1;
    thread_local std::vector<TargetColumn> target;
    thread_local std::vector<V> storage;
    size_t size = size_t(end-begin+2)*width+1;
    if (storage.size() < size) storage.resize(size);
    if (int(target.size()) < cols) target.resize(cols);
    auto f = storage.data(), h = f+width+1;
    for (int k = 0; k < cols; ++k) {
        alignas(16) uint8_t aa[16];
        alignas(16) int8_t c[16];
        for (int l = 0; l < 16; ++l) {
            int j = k+begin+start[l];
            if (unsigned(j) < unsigned(lengths[l])) {
                aa[l] = d.seq_pool[offset[l]+j];
                c[l] = d.comp_bias_pool[offset[l]+j];
            } else { aa[l] = 31; c[l] = 0; }
        }
        auto key = _mm_load_si128((const __m128i*)aa);
        auto high = _mm_cmpgt_epi8(key,_mm_set1_epi8(15));
        auto cy = _mm256_cvtepi8_epi16(_mm_load_si128((const __m128i*)c));
        target[k] = {_mm_or_si128(key,high),_mm_sub_epi8(key,_mm_set1_epi8(16)),
                     _mm256_add_epi16(cy,_mm256_slli_epi16(cy,7))};
    }
    const auto zero = _mm256_setzero_si256();
    const auto open = _mm256_set1_epi16(first_gap), ext = _mm256_set1_epi16(GAP_EXT);
    std::fill_n(f,2*width+1,V{zero});
    auto best = zero, last = zero;
    auto prev = h;
    for (int i = begin; i < end; ++i) {
        auto r = (const __m128i*)table.row[d.seq_pool[q.offset+i]];
        auto cx = _mm256_set1_epi16(129*d.comp_bias_pool[q.offset+i]);
        auto p = target.data()+(i-begin);
        auto e = zero, high = zero;
        auto row = prev+width;
        #pragma GCC unroll 2
        for (int k = 0; k < width; ++k) {
            // For |b| < 128, floor((129*b+256)/512) rounds b/4 away from
            // zero at ties. Each local correction is bounded by 2*(11-(-4)).
            auto raw = _mm_or_si128(_mm_shuffle_epi8(r[0],p[k].lo),_mm_shuffle_epi8(r[1],p[k].hi));
            auto base = _mm256_slli_epi16(_mm256_cvtepi8_epi16(raw),7);
            auto bias = _mm256_add_epi16(p[k].bias,cx);
            auto s = _mm256_srai_epi16(_mm256_add_epi16(base,bias),9);
            auto match = _mm256_adds_epi16(prev[k].v,s);
            auto v = f[k+1].v;
            auto value = _mm256_max_epi16(e,_mm256_max_epi16(match,v));
            auto opened = _mm256_subs_epu16(value,open);
            f[k].v = _mm256_max_epi16(opened,_mm256_subs_epu16(v,ext));
            row[k].v = value;
            e = _mm256_max_epi16(opened,_mm256_subs_epu16(e,ext));
            high = _mm256_max_epi16(value,high);
        }
        last = _mm256_blendv_epi8(last,_mm256_set1_epi16(i),_mm256_cmpgt_epi16(high,best));
        prev = row;
        best = _mm256_max_epi16(best,high);
    }
    alignas(32) uint16_t scores[16], ends[16];
    _mm256_store_si256((__m256i*)scores,best);
    _mm256_store_si256((__m256i*)ends,last);
    for (int l = 0; l < count; ++l) {
        out[l].score = scores[l];
        if (!scores[l]) continue;
        Pair sub(d,x,ys[l],true);
        if (scores[l] == INT16_MAX) {
            out[l] = banded_scalar(sub,m,lengths[l],band,diag[l],edge[l]);
            continue;
        }
        auto cell = [&](int i, int j) -> int {
            int k = j-i-start[l];
            if (i < begin || k < 0 || k >= width) return 0;
            int16_t value;
            auto p = reinterpret_cast<const char*>(&h[size_t(i-begin+1)*width+k]);
            std::memcpy(&value,p+l*sizeof(value),sizeof(value));
            return value;
        };
        int i = ends[l], j = i+start[l];
        while (cell(i,j) != scores[l]) ++j;
        out[l] = recover(sub,cell,m,lengths[l],i,j,band,diag[l],edge[l],false);
    }
}
}
#endif

void banded_batch(const Dataset& d, uint32_t x, const uint32_t* ys, const int* diag, int count,
                  int band, AlignDetail* out, bool* edge) {
    std::fill_n(out,count,AlignDetail{});
    std::fill_n(edge,count,false);
#ifdef __AVX2__
    uint64_t m = d.proteins[x].length;
    if (m <= UINT16_MAX && m*(2*band+1) <= 4000000)
        return lanes(d,x,ys,diag,count,band,out,edge);
#endif
    for (int l = 0; l < count; ++l)
        out[l] = banded_scalar(Pair(d,x,ys[l],true),d.proteins[x].length,d.proteins[ys[l]].length,
                               band,diag[l],edge[l]);
}
}
}
