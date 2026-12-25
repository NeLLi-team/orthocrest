#include "common.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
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

// The traceback uses only H. Prefer diagonal, then the shortest gap, then vertical.
template<class Scores, class Cell>
AlignDetail recover(const Scores& sub, Cell cell, int m, int n, int i, int j,
                    int band, int diag, bool& edge, bool trace) {
    AlignDetail a;
    if (i < 0 || j < 0) return a;
    a.score = cell(i,j);
    a.xe = i+1;
    a.ye = j+1;
    int xend = i+1, yend = j+1;
    auto mark = [&] {
        a.mask_x |= compute_footprint_mask(i+1,xend,m);
        a.mask_y |= compute_footprint_mask(j+1,yend,n);
    };
    while (int h = cell(i,j)) {
        if (band && std::abs(j-i-diag) >= band-3) edge = true;
        if (h == cell(i-1,j-1)+sub(i,j)) {
            a.raw_score += sub.raw(i,j);
            ++a.aligned_len;
            a.identical += sub.same(i,j);
            if (trace) a.trace.emplace_back(i,j);
            --i;
            --j;
        } else {
            mark();
            for (int k = 1; ; ++k) {
                int cost = GAP_OPEN+k*GAP_EXT;
                if (cell(i-k,j) == h+cost) i -= k;
                else if (cell(i,j-k) == h+cost) j -= k;
                else continue;
                a.raw_score -= cost;
                break;
            }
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

template<class Scores>
AlignDetail scalar(const Scores& sub, int m, int n, int band, int diag, bool& edge, bool trace) {
    if (!m || !n) return {};
    int width = band ? 2*band+1 : n, pitch = width+2;
    auto left = [=](int i) { return band ? i+diag-band : 0; };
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
            int* prev = row-pitch+(band != 0);
            int e = 0, from = left(i);
            #pragma GCC unroll 2
            for (int k = 0; k < width; ++k) {
                int j = from+k;
                f[k] = std::max(prev[k]-first_gap,f[k+(band!=0)]-GAP_EXT);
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
    return recover(sub,cell,m,n,bi,bj,band,diag,edge,trace);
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
    bool edge = false;
    return scalar(Pair(d,x,y,bias),d.proteins[x].length,d.proteins[y].length,0,0,edge,trace);
}

ProfileHit align_seq_to_profile(const Dataset& d, uint32_t pid, const Profile& prof, uint64_t db, bool trace) {
    auto& p = d.proteins[pid];
    bool edge = false;
    auto a = scalar(Columns{d.seq_pool.data()+p.offset,prof},p.length,prof.length,0,0,edge,trace);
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
struct V { __m256i v; };
struct Table {
    alignas(16) int8_t row[21][32];
    Table() {
        for (int a = 0; a < 21; ++a)
            for (int b = 0; b < 32; ++b) row[a][b] = b < 21 ? 4*BLOSUM62[a][b]+2 : -128;
    }
};

// Each lane follows one target. Shift the targets by their seed diagonals
// before scoring so a band moves right by exactly one column per row.
template<bool Banded, bool Trace>
void lanes(const Dataset& d, uint32_t x, const uint32_t* ys, const int* diag, int count,
           int band, const int* cut, AlignDetail* out, bool* edge) {
    static const Table table;
    const auto& q = d.proteins[x];
    int m = q.length, width = 2*band+1;
    if (!Banded) {
        width = 0;
        for (int l = 0; l < count; ++l) width = std::max(width,int(d.proteins[ys[l]].length));
    }
    if (!m || !width) return;
    int cols = Banded ? m+width-1 : width, pitch = width+2;
    thread_local std::vector<V> storage;
    size_t work = size_t(pitch)*(Trace ? m+1 : 2);
    size_t size = size_t(cols)*21 + pitch + work;
    if (storage.size() < size) storage.resize(size);
    auto profile = storage.data(), f = profile+21*cols, h = f+pitch;
    uint32_t offset[16]{};
    int lengths[16]{}, start[16]{};
    for (int l = 0; l < count; ++l) {
        const auto& p = d.proteins[ys[l]];
        offset[l] = p.offset;
        lengths[l] = p.length;
        start[l] = Banded ? diag[l]-band : 0;
    }
    for (int k = 0; k < cols; ++k) {
        alignas(16) uint8_t aa[16];
        alignas(16) int8_t c[16];
        for (int l = 0; l < 16; ++l) {
            int j = k+start[l];
            if (unsigned(j) < unsigned(lengths[l])) {
                aa[l] = d.seq_pool[offset[l]+j];
                c[l] = d.comp_bias_pool[offset[l]+j];
            } else { aa[l] = 31; c[l] = 0; }
        }
        __m128i key = _mm_load_si128((const __m128i*)aa);
        __m128i high = _mm_cmpgt_epi8(key,_mm_set1_epi8(15));
        auto cy = _mm256_cvtepi8_epi16(_mm_load_si128((const __m128i*)c));
        cy = _mm256_add_epi16(cy,_mm256_slli_epi16(cy,7));
        for (int a = 0; a < 21; ++a) {
            auto r = (const __m128i*)table.row[a];
            auto s = _mm_blendv_epi8(_mm_shuffle_epi8(r[0],key),_mm_shuffle_epi8(r[1],key),high);
            profile[a*cols+k].v = _mm256_add_epi16(_mm256_slli_epi16(_mm256_cvtepi8_epi16(s),7),cy);
        }
    }
    const auto zero = _mm256_setzero_si256();
    const auto open = _mm256_set1_epi16(first_gap), ext = _mm256_set1_epi16(GAP_EXT);
    std::fill_n(f,2*pitch,V{zero});
    auto best = zero, end = zero;
    V *prev = h+1, *row = prev+pitch;
    int i = 0;
    if constexpr (!Trace) {
        // Fuse two query rows in the exhaustive screen. The intermediate
        // horizontal scores and both gap states stay in registers.
        for (; i+1 < m; i += 2) {
            auto p = profile+cols*d.seq_pool[q.offset+i];
            auto r = profile+cols*d.seq_pool[q.offset+i+1];
            auto b = _mm256_set1_epi16(129*d.comp_bias_pool[q.offset+i]);
            auto c = _mm256_set1_epi16(129*d.comp_bias_pool[q.offset+i+1]);
            auto e1 = zero, e2 = zero, last = zero;
            row[-1].v = zero;
            #pragma GCC unroll 2
            for (int k = 0; k < width; ++k) {
                auto s1 = _mm256_srai_epi16(_mm256_add_epi16(p[k].v,b),9);
                auto s2 = _mm256_srai_epi16(_mm256_add_epi16(r[k].v,c),9);
                auto d1 = _mm256_adds_epi16(prev[k-1].v,s1);
                auto d2 = _mm256_adds_epi16(last,s2);
                auto v = f[k].v;
                last = _mm256_max_epi16(e1,_mm256_max_epi16(d1,v));
                auto gap = _mm256_subs_epu16(last,open);
                v = _mm256_max_epi16(gap,_mm256_subs_epu16(v,ext));
                e1 = _mm256_max_epi16(gap,_mm256_subs_epu16(e1,ext));
                auto value = _mm256_max_epi16(e2,_mm256_max_epi16(d2,v));
                gap = _mm256_subs_epu16(value,open);
                f[k].v = _mm256_max_epi16(gap,_mm256_subs_epu16(v,ext));
                e2 = _mm256_max_epi16(gap,_mm256_subs_epu16(e2,ext));
                row[k].v = value;
                best = _mm256_max_epi16(best,_mm256_max_epi16(last,value));
            }
            std::swap(prev,row);
        }
    }
    for (; i < m; ++i) {
        int a = d.seq_pool[q.offset+i], c = d.comp_bias_pool[q.offset+i];
        auto cx = _mm256_set1_epi16(129*c);
        auto p = profile+a*cols+(Banded ? i : 0);
        auto e = zero, high = zero;
        row[-1].v = row[width].v = zero;
        #pragma GCC unroll 2
        for (int k = 0; k < width; ++k) {
            // For |b| < 128, floor((129*b+256)/512) rounds b/4 away from
            // zero at ties. Each local correction is bounded by 2*(11-(-4)).
            auto s = _mm256_srai_epi16(_mm256_add_epi16(p[k].v,cx),9);
            auto match = _mm256_adds_epi16(prev[k-1+Banded].v,s);
            auto v = f[k+Banded].v;
            auto value = _mm256_max_epi16(e,_mm256_max_epi16(match,v));
            auto opened = _mm256_subs_epu16(value,open);
            f[k].v = _mm256_max_epi16(opened,_mm256_subs_epu16(v,ext));
            row[k].v = value;
            e = _mm256_max_epi16(opened,_mm256_subs_epu16(e,ext));
            high = _mm256_max_epi16(value,high);
        }
        if (Trace) {
            end = _mm256_blendv_epi8(end,_mm256_set1_epi16(i),_mm256_cmpgt_epi16(high,best));
            prev = row;
            if (i+1 < m) row += pitch;
        } else std::swap(prev,row);
        best = _mm256_max_epi16(best,high);
    }
    alignas(32) uint16_t scores[16], ends[16];
    _mm256_store_si256((__m256i*)scores,best);
    _mm256_store_si256((__m256i*)ends,end);
    for (int l = 0; l < count; ++l) {
        out[l].score = scores[l];
        if (!scores[l] || (!Trace && scores[l] < INT16_MAX)) continue;
        if (!Banded && Trace && scores[l] < cut[l] && scores[l] < INT16_MAX) continue;
        Pair sub(d,x,ys[l],true);
        if (scores[l] == INT16_MAX) {
            out[l] = scalar(sub,m,lengths[l],band,Banded ? diag[l] : 0,edge[l],false);
            continue;
        }
        auto cell = [&](int i, int j) -> int {
            int k = j-(Banded ? i : 0)-start[l];
            if (i < 0 || k < 0 || k >= width) return 0;
            int16_t value;
            auto p = reinterpret_cast<const char*>(&h[size_t(i+1)*pitch+k+1]);
            std::memcpy(&value,p+l*sizeof(value),sizeof(value));
            return value;
        };
        int i = ends[l], j = Banded ? i+start[l] : 0;
        while (cell(i,j) != scores[l]) ++j;
        out[l] = recover(sub,cell,m,lengths[l],i,j,band,Banded ? diag[l] : 0,edge[l],false);
    }
}
}
#endif

void score_batch(const Dataset& d, uint32_t x, const uint32_t* ys, const int* diag, int count,
                 int band, const int* cut, AlignDetail* out, bool* edge) {
    std::fill_n(out,count,AlignDetail{});
    std::fill_n(edge,count,false);
#ifdef __AVX2__
    uint64_t m = d.proteins[x].length, n = 2*band+1;
    if (!band) for (int l = 0; l < count; ++l) n = std::max<uint64_t>(n,d.proteins[ys[l]].length);
    if (m <= UINT16_MAX && (!cut || m*n <= 2000000)) {
        if (band) return lanes<true,true>(d,x,ys,diag,count,band,cut,out,edge);
        if (cut) return lanes<false,true>(d,x,ys,diag,count,band,cut,out,edge);
        return lanes<false,false>(d,x,ys,diag,count,band,cut,out,edge);
    }
#else
    (void)cut;
#endif
    for (int l = 0; l < count; ++l)
        out[l] = scalar(Pair(d,x,ys[l],true),d.proteins[x].length,d.proteins[ys[l]].length,
                        band,band ? diag[l] : 0,edge[l],false);
}
}
}
