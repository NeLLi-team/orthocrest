#include "common.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <omp.h>
#include <random>
#include <tuple>

using namespace orthocrest;
namespace orthocrest::detail {
void banded_batch(const Dataset&, uint32_t, const uint32_t*, const int*, int, int, AlignDetail*, bool*);
std::vector<Aln> seeded_search(const Dataset&, int, SearchStats&);
}

namespace {
std::mt19937 gen(18459);
std::string random_seq(int n) {
    std::string s;
    while (n--) s += decode_aa(gen() % 20);
    return s;
}

struct Archive {
    std::string path = "tests/stage1-input-"+std::to_string(uint64_t(omp_get_wtime()*1e9))+".tmp";
    std::ofstream stream{path, std::ios::binary | std::ios::noreplace};
    void add(std::string file, std::string data, char type = '0') {
        char h[512]{};
        file.copy(h, 100);
        std::snprintf(h + 124, 12, "%011o", unsigned(data.size()));
        h[156] = type;
        std::memcpy(h + 257, "ustar", 5);
        std::memset(h + 148, ' ', 8);
        int sum = 0;
        for (unsigned char c : h) sum += c;
        std::snprintf(h + 148, 7, "%06o", sum);
        stream.write(h, 512) << data << std::string((512 - data.size() % 512) % 512, '\0');
    }
    Dataset read(int threads = 4) {
        stream << std::string(1024, '\0');
        stream.close();
        double seconds = -1;
        auto d = load_proteome_tar(path, threads, &seconds);
        assert(seconds >= 0);
        return d;
    }
    ~Archive() { std::remove(path.c_str()); }
};

void parser_test() {
    Archive ar;
    std::string name(110, 'c');
    ar.add("skip.faa", "", '5');
    ar.add("other", "junk");
    ar.add("long", name + ".faa" + '\0', 'L');
    ar.add("stub", ">k\nARND\n");
    ar.add("a.faa", ">z comment\r\na rN*\r\nd \t\r\n>e\r\n>a\tmore\nArNd\n>u\nBZJUOX?\n");
    ar.add("meta", "14 path=b.faa\n", 'x');
    ar.add("stub", ">b\nAAAAAAAAAAAA\n>c\nARNDCQEGHILKMFPSTWYV\n");
    auto d = ar.read();
    assert((d.species_names == std::vector<std::string>{"a.faa", "b.faa", name + ".faa"}));
    assert((d.species_offsets == std::vector<uint32_t>{0,4,6,7}));
    assert((d.unique_reps == std::vector<uint32_t>{0,1,2,4,5,6}));
    assert(d.proteins[0].name == "a" && d.proteins[1].length == 0 && d.proteins[3].rep_id == 0);
    assert(d.proteins[0].flags & 1);
    assert(d.rep_rank[3] == UINT32_MAX && d.rep_rank[6] == 5 && d.total_residues == 51);
    assert(d.proteins[4].info_length == 0 && d.proteins[5].info_length == 20);
    assert(d.interval_self_score(0, 0, 4) == 21 && d.proteins[0].self_score == 21);
    for (int i = 0; i < 7; ++i) assert(d.seq_pool[d.proteins[2].offset+i] == 20);
    for (int i = 0; i < 20; ++i) assert(d.seq_pool[d.proteins[5].offset+i] == i);
    for (int i = 0; i < 20; ++i) {
        double value = 0;
        for (int j = 0; j < 20; ++j) {
            value += AA_BG_FREQ[j]*BLOSUM62[i][j];
            if (j != i) value -= BLOSUM62[i][j]/19.0;
        }
        assert(std::lround(2*value) == d.comp_bias_pool[d.proteins[5].offset+i]);
    }
    for (const auto& p : d.proteins)
        for (uint32_t i = 0; i < SEQ_PAD; ++i) {
            auto j = p.offset + p.length + i;
            assert(!d.seq_pool[j] && !d.mask_pool[j] && !d.comp_bias_pool[j]);
        }
    std::cout << "Archive, residues, masking, padding and deduplication passed\n";
}

int reference(const Dataset& d, int x, int y, bool bias = true) {
    const auto &a = d.proteins[x], &b = d.proteins[y];
    std::vector<int> h(b.length+1), f(b.length+1, -100);
    int best = 0;
    for (uint32_t i = 0; i < a.length; ++i) {
        int prev = 0, e = -100;
        for (uint32_t j = 1; j <= b.length; ++j) {
            int u = a.offset+i, v = b.offset+j-1;
            int s = BLOSUM62[d.seq_pool[u]][d.seq_pool[v]];
            if (bias) s += std::lround((d.comp_bias_pool[u]+d.comp_bias_pool[v])/4.0);
            e = std::max(h[j-1]-12, e-1);
            f[j] = std::max(h[j]-12, f[j]-1);
            int z = std::max({0, prev+s, e, f[j]});
            prev = h[j];
            h[j] = z;
            best = std::max(best, z);
        }
    }
    return best;
}

void same(const AlignDetail& a, const AlignDetail& b) {
    assert(std::tie(a.score,a.raw_score,a.xb,a.xe,a.yb,a.ye,a.aligned_len,a.identical,a.mask_x,a.mask_y)
        == std::tie(b.score,b.raw_score,b.xb,b.xe,b.yb,b.ye,b.aligned_len,b.identical,b.mask_x,b.mask_y));
}

// Independent row-major oracle. On ties choose the first endpoint, a diagonal
// before a gap, then the shortest gap (vertical first).
template<class Score>
AlignDetail oracle(int m, int n, Score sub) {
    std::vector<int> matrix(size_t(m+1)*(n+1)), f(n+1);
    auto h = [&](int i, int j) -> int& { return matrix[size_t(i)*(n+1)+j]; };
    AlignDetail r;
    for (int i = 1; i <= m; ++i) {
        int e = 0;
        for (int j = 1; j <= n; ++j) {
            e = std::max(h(i,j-1)-12,e-1);
            f[j] = std::max(h(i-1,j)-12,f[j]-1);
            int s = h(i,j) = std::max({0,h(i-1,j-1)+sub(i-1,j-1),e,f[j]});
            if (s > r.score) { r.score = s; r.xe = i; r.ye = j; }
        }
    }
    int i = r.xe, j = r.ye;
    while (int s = h(i,j)) {
        if (s == h(i-1,j-1)+sub(i-1,j-1)) {
            --i;
            --j;
            r.trace.emplace_back(i,j);
            r.mask_x |= compute_footprint_mask(i,i+1,m);
            r.mask_y |= compute_footprint_mask(j,j+1,n);
        } else {
            for (int k = 1; ; ++k) {
                assert(k <= std::max(i,j));
                if (i >= k && h(i-k,j) == s+11+k) { i -= k; break; }
                if (j >= k && h(i,j-k) == s+11+k) { j -= k; break; }
            }
        }
    }
    r.xb = i;
    r.yb = j;
    r.aligned_len = r.trace.size();
    std::reverse(r.trace.begin(),r.trace.end());
    return r;
}

void kernel_test() {
    Archive ar;
    std::string data;
    for (int g = 0; g < 128; ++g) {
        auto q = random_seq(12+gen()%135);
        for (int k = 0; k <= 16; ++k) {
            auto s = (k && k%2 == 0) ? random_seq(1+gen()%146) : q;
            if (k%2) {
                for (auto& c : s) if (gen()%4 == 0) c = decode_aa(gen()%21);
                s.insert(gen()%s.size(), random_seq(gen()%25));
            }
            data += ">" + std::to_string(10000+17*g+k) + "\n" + s + "\n";
        }
    }
    auto q = random_seq(250);
    ar.add("a.faa", data + ">zz0\n" + q + "\n>zz1\n" + q.substr(0,130) + random_seq(65) +
           q.substr(130) + "\n>zz2\n" + std::string(3100,'W') + "\n>zz3\n" + std::string(3100,'W') + "\n");
    auto d = ar.read();
    uint32_t ys[16]{};
    int diag[16]{};
    bool edge[16]{};
    AlignDetail band[16], exact[16];
    for (uint32_t x = 0; x < 2176; x += 17) {
        for (int k = 0; k < 16; ++k) {
            ys[k] = x+1+k;
            auto& a = exact[k] = align_pair_exact(d,x,ys[k],true,true);
            diag[k] = int(a.yb)-int(a.xb);
        }
        detail::banded_batch(d,x,ys,diag,16,48,band,edge);
        for (int k = 0; k < 16; ++k) {
            int y = ys[k];
            const auto& a = exact[k];
            assert(a.score == reference(d,x,y) && a.trace.size() == a.aligned_len);
            auto truth = oracle(d.proteins[x].length,d.proteins[y].length,[&](int i, int j) {
                auto u = d.proteins[x].offset+i, v = d.proteins[y].offset+j;
                return BLOSUM62[d.seq_pool[u]][d.seq_pool[v]]+
                       int(std::lround((d.comp_bias_pool[u]+d.comp_bias_pool[v])/4.0));
            });
            assert(truth.trace == a.trace && truth.mask_x == a.mask_x && truth.mask_y == a.mask_y);
            auto no_trace = align_pair_exact(d,x,y,true,false);
            assert(no_trace.trace.empty());
            same(a,no_trace);
            assert(align_pair_exact(d,x,y,false,false).score == reference(d,x,y,false));
            int raw = 0, px = a.xb, py = a.yb;
            for (auto [u,v] : a.trace) {
                assert(int(u) >= px && int(v) >= py);
                if (int(u) > px) raw -= 11+int(u)-px;
                if (int(v) > py) raw -= 11+int(v)-py;
                raw += BLOSUM62[d.seq_pool[d.proteins[x].offset+u]][d.seq_pool[d.proteins[y].offset+v]];
                px = u+1;
                py = v+1;
            }
            assert(raw == a.raw_score && px == int(a.xe) && py == int(a.ye));
            same(a,band[k]);
            auto b = align_pair_exact(d,y,x,true,false);
            std::swap(b.xb,b.yb); std::swap(b.xe,b.ye); std::swap(b.mask_x,b.mask_y);
            same(a,b);
        }
    }
    ys[0] = 2177;
    diag[0] = 47;
    detail::banded_batch(d,2176,ys,diag,1,48,band,edge);
    assert(edge[0]);
    detail::banded_batch(d,2176,ys,diag,1,96,band,edge);
    same(band[0],align_pair_exact(d,2176,ys[0],true,false));
    std::fill(d.comp_bias_pool.begin(), d.comp_bias_pool.end(), 0);
    ys[0] = 2179;
    diag[0] = 0;
    detail::banded_batch(d,2178,ys,diag,1,48,band,edge);
    assert(band[0].score == 34100 && band[0].identical == 3100);
    for (bool trace : {false,true}) same(band[0],align_pair_exact(d,2178,ys[0],true,trace));
    std::cout << "2048 scalar/full/banded comparisons, symmetry, widening and overflow passed\n";
}

void profile_test() {
    Archive ar;
    std::string s = "ARNDCQEGHILKMFPSTWYV";
    ar.add("a.faa", ">a\n"+s+"\n");
    auto d = ar.read();
    Profile p;
    s.insert(10, "WW");
    p.length = s.size();
    for (char c : s) for (int j = 0; j < 21; ++j) p.scores.push_back(BLOSUM62[encode_aa(c)][j]);
    for (bool trace : {true,false}) {
        auto h = align_seq_to_profile(d,0,p,1000,trace);
        assert(h.score == d.proteins[0].self_score-13 && h.aligned_len == 20);
        assert(h.seq_beg == 0 && h.seq_end == 20 && h.prof_beg == 0 && h.prof_end == 22);
        assert(h.seq_mask == UINT64_MAX && h.evalue == compute_evalue(h.score,p.length,1000));
        if (trace) {
            assert(h.prof_to_seq.size() == 22 && h.prof_to_seq[10] == -1 && h.prof_to_seq[11] == -1);
            assert(h.prof_to_seq[12] == 10 && h.prof_to_seq[21] == 19);
        } else assert(h.prof_to_seq.empty());
    }
    std::cout << "Profile score, intervals, footprint and column mapping passed\n";
}

void profile_comparisons() {
    std::mt19937 rng(1837);
    Archive ar;
    std::string data;
    for (int i = 0; i < 96; ++i) {
        std::string seq(i < 32 ? i : 33+rng()%330,'X');
        for (auto& c : seq) c = decode_aa(rng()%21);
        data += ">"+std::to_string(100+i)+"\n"+seq+"\n";
    }
    ar.add("test.faa",data);
    auto d = ar.read();
    for (int k = 0; k < 384; ++k) {
        const auto& q = d.proteins[k%96];
        Profile p;
        p.length = k < 96 ? 95-k : rng()%450;
        p.scores.resize(p.length*AA_ALPHABET);
        for (auto& s : p.scores) s = k == 191 ? 2000 : int(rng()%14)-8;
        auto r = oracle(q.length,p.length,[&](int i, int j) {
            return p.scores[j*AA_ALPHABET+d.seq_pool[q.offset+i]];
        });
        for (bool trace : {false,true}) {
            auto hit = align_seq_to_profile(d,q.id,p,100000,trace);
            assert(hit.score == r.score && hit.aligned_len == r.aligned_len && hit.seq_mask == r.mask_x);
            assert(hit.seq_beg == r.xb && hit.seq_end == r.xe && hit.prof_beg == r.yb && hit.prof_end == r.ye);
            assert(hit.evalue == compute_evalue(r.score,p.length,100000));
            std::vector<int32_t> map(trace ? p.length : 0,-1);
            if (trace) for (auto [i,j] : r.trace) map[j] = i;
            assert(hit.prof_to_seq == map);
        }
    }
    std::cout << "384 profile comparisons against scalar oracle, with and without trace, passed\n";
}

void closure_test() {
    Archive ar;
    std::string a, z;
    // These sequences have disjoint reduced alphabets and favorable substitutions.
    for (int i = 0; i < 40; ++i) { a += "IVDRAY"; z += "LMEQSH"; }
    ar.add("a.faa",">a\n"+a+"\n");
    ar.add("b.faa",">b\n"+a.substr(0,120)+z.substr(120)+"\n");
    ar.add("z.faa",">z\n"+z+"\n");
    auto d = ar.read();
    SearchStats stats;
    auto hits = detail::seeded_search(d,4,stats);
    assert(stats.candidates_scored == 3 && hits.size() == 3);
    assert(hits[1].x == 0 && hits[1].y == 2 && hits[1].score == reference(d,0,2));
    Archive chain;
    std::string middle;
    for (int k = 0; k < 20; ++k) middle += "GPHKMQCVRAFD";
    chain.add("a.faa",">a\n"+a+"\n");
    chain.add("b.faa",">b\n"+a.substr(0,120)+middle+"\n");
    chain.add("c.faa",">c\n"+z.substr(0,120)+middle+"\n");
    chain.add("d.faa",">d\n"+z+"\n");
    d = chain.read();
    hits = detail::seeded_search(d,1,stats);
    assert(hits.size() == 6 && hits[2].x == 0 && hits[2].y == 3 && hits[2].score == reference(d,0,3));
    std::cout << "Two- and three-hop recovery without a direct seed passed\n";
}

void check_record(const Dataset& d, const Aln& h, const AlignDetail& a) {
    auto& p = d.proteins[h.x];
    auto& q = d.proteins[h.y];
    assert(h.x < h.y && h.score == a.score && h.raw_score == a.raw_score && h.aligned_len == a.aligned_len);
    assert(h.xb == a.xb && h.xe == a.xe && h.yb == a.yb && h.ye == a.ye && h.identical == a.identical);
    assert(h.mask_x == a.mask_x && h.mask_y == a.mask_y);
    assert(h.dist == compute_aln_distance(a.raw_score,d.interval_self_score(h.x,a.xb,a.xe),
                                         d.interval_self_score(h.y,a.yb,a.ye),a.aligned_len));
    assert(h.evalue <= 10 && h.evalue == std::max(compute_evalue(h.score,p.length,d.species_residues[q.species]),
                                                    compute_evalue(h.score,q.length,d.species_residues[p.species])));
}

void exhaustive_test() {
    Archive ar;
    std::mt19937 rng(113);
    for (int s = 0; s < 3; ++s) {
        std::string data;
        for (int k = 0; k < 35; ++k) {
            std::string seq;
            for (int i = 0; i < 3*k; ++i) seq += decode_aa(rng()%21);
            if (k == 34) seq += "ARNDCQEGHILKMFPSTWYVARNDCQEGHILKMFPSTWYVARNDCQEGHILKMFPSTWYV";
            data += ">"+std::to_string(100+s*35+k)+"\n"+seq+"\n";
        }
        ar.add(std::to_string(s)+".faa",data);
    }
    auto d = ar.read();
    auto hits = run_stage1_search(d,4);
    size_t idx = 0;
    for (auto x : d.unique_reps) for (auto y : d.unique_reps) if (x < y) {
        auto& p = d.proteins[x];
        auto& q = d.proteins[y];
        int score = reference(d,x,y);
        if (score < 22 || compute_evalue(score,p.length,d.species_residues[q.species]) > 10 ||
            compute_evalue(score,q.length,d.species_residues[p.species]) > 10) continue;
        assert(idx < hits.size() && hits[idx].x == x && hits[idx].y == y && hits[idx].score == score);
        check_record(d,hits[idx++],align_pair_exact(d,x,y,true,false));
    }
    assert(hits.size() == idx);
    std::cout << "Exhaustive screen and all retained fields match the reference, " << idx << " hits\n";
}

void indel_test() {
    Archive ar;
    std::string data;
    std::mt19937 rng(717);
    for (int gap : {27,38,57,81}) {
        std::string seq;
        for (int i = 0; i < 425; ++i) seq += decode_aa(rng()%20);
        auto label = ">"+std::to_string(gap);
        data += label+"a\n"+seq+"\n"+label+"b\n"+seq.substr(0,215)+std::string(gap,'P')+seq.substr(215)+"\n";
    }
    ar.add("indels.faa",data);
    auto d = ar.read();
    SearchStats st;
    auto hits = detail::seeded_search(d,4,st);
    int checked = 0;
    for (auto& h : hits) if (h.x/2 == h.y/2) {
        check_record(d,h,align_pair_exact(d,h.x,h.y,true,true));
        ++checked;
    }
    assert(checked == 4);
    std::cout << "Seeded alignments across long insertions match exact records\n";
}

void search_test() {
    Archive ar;
    std::vector<std::string> families;
    for (int i = 0; i < 50; ++i) families.push_back(random_seq(130+gen()%80));
    for (int sp = 0; sp < 8; ++sp) {
        std::string data;
        for (int f = 0; f < 50; ++f) {
            auto s = families[f];
            for (auto& c : s) if (gen()%100 < 26) c = decode_aa(gen()%20);
            s.insert(gen()%s.size(), random_seq(gen()%13));
            data += ">" + std::to_string(sp*100+f) + "\n" + s + "\n";
        }
        ar.add(std::to_string(sp)+".faa",data);
    }
    auto d = ar.read();
    SearchStats e, b;
    auto exact = run_stage1_search(d,1,&e);
    auto seeded = detail::seeded_search(d,1,b);
    assert(e.exhaustive && e.candidates_scored == 79800 && !b.exhaustive && b.seed_pairs_checked);
    for (const auto* hits : {&exact,&seeded}) {
        std::pair<uint32_t,uint32_t> prev{};
        for (auto& h : *hits) {
            auto key = std::pair{h.x,h.y};
            assert(prev < key && h.x < h.y && h.score >= 22 && h.evalue <= 10 && std::isfinite(h.dist));
            prev = key;
        }
    }
    auto best = [&](const auto& hits) {
        std::vector<std::pair<int,int>> v(400*8);
        for (auto& h : hits) for (auto [x,y] : {std::pair{h.x,h.y},std::pair{h.y,h.x}}) {
            if (d.proteins[x].species == d.proteins[y].species) continue;
            auto& k = v[x*8+d.proteins[y].species];
            if (h.score > k.first) k = {h.score,y};
        }
        return v;
    };
    auto truth = best(exact), found = best(seeded);
    int correct = 0, total = 0;
    for (size_t i = 0; i < truth.size(); ++i) if (truth[i].first) {
        ++total;
        correct += truth[i].second == found[i].second;
    }
    assert(total >= 2750 && correct*100 >= total*98);
    std::cout << "400 proteins, seeded best-per-species recall " << correct << "/" << total
              << " (" << correct*100.0/total << "%)\n";
    for (int t : {4,16}) {
        auto compare = [](const auto& a, const auto& b) {
            assert(a.size() == b.size() && std::memcmp(a.data(),b.data(),a.size()*sizeof(Aln)) == 0);
        };
        compare(exact,run_stage1_search(d,t));
        compare(seeded,detail::seeded_search(d,t,b));
    }
    std::cout << "Exhaustive and seeded records byte-identical at 1, 4 and 16 threads\n";
}

void speed_test(int repeats) {
    auto a = random_seq(512), b = a;
    for (auto& c : b) if (gen()%2) c = decode_aa(gen()%20);
    b.insert(167,random_seq(25));
    Archive ar;
    ar.add("a.faa",">a\n"+a+"\n>b\n"+b+"\n");
    auto d = ar.read();
    Profile p;
    p.length = b.size();
    for (char c : b) for (int j = 0; j < 21; ++j) p.scores.push_back(BLOSUM62[encode_aa(c)][j]);
    for (bool trace : {false,true}) {
        int64_t sum = 0;
        double start = omp_get_wtime();
        for (int k = 0; k < repeats; ++k) {
            auto h = align_seq_to_profile(d,0,p,100000,trace);
            sum += h.score+h.aligned_len+h.prof_to_seq.size();
        }
        double mid = omp_get_wtime();
        for (int k = 0; k < repeats; ++k) {
            auto h = align_pair_exact(d,0,1,true,trace);
            sum += h.score+h.aligned_len+h.trace.size();
        }
        double end = omp_get_wtime();
        std::cout << repeats << " calls 512x537 trace=" << trace << " profile " << mid-start
                  << " s pair " << end-mid << " s checksum " << sum << "\n";
    }
}

// 12 species with lineage-specific insertions, tandem repeats, shared domains,
// 40 copies per species in some families, and isolated distant pairs.
void clustered(int per_species, int threads) {
    constexpr int species = 12, copies = 40;
    const int multi = std::max(1,per_species/160)*copies;
    const int remote = std::max(3,per_species/6);
    assert(per_species >= multi+remote);
    std::mt19937 rng(217930);
    std::discrete_distribution<int> bg(AA_BG_FREQ,AA_BG_FREQ+20);
    std::string pool;
    for (int i = 0; i < 65536; ++i) pool += decode_aa(bg(rng));
    auto residue = [&] { return pool[rng()%pool.size()]; };
    auto draw = [&](int n) {
        std::string s(n,' ');
        for (auto& c : s) c = residue();
        return s;
    };
    auto change = [&](std::string& seq, unsigned rate) {
        for (auto& c : seq) if (rng()%100 < rate) c = residue();
    };
    std::vector<std::string> root(per_species);
    std::string domain;
    for (int k = 0; k < per_species; ++k) {
        if (k < multi) {
            if (k%copies == 0) {
                auto unit = draw(34);
                domain = draw(85+rng()%450)+unit+unit+unit+draw(35);
            }
            root[k] = domain;
            change(root[k],20);
        } else root[k] = draw(100+rng()%830);
    }
    Archive ar;
    for (int s = 0; s < species; ++s) {
        std::string data;
        for (int k = 0; k < per_species; ++k) {
            std::string seq;
            if (k >= multi && k < multi+remote) {
                if (s%2 == 0) root[k] = draw(400);
                seq = root[k];
                if (s%2) {
                    std::array<int,400> order;
                    std::iota(order.begin(),order.end(),0);
                    std::shuffle(order.begin(),order.end(),rng);
                    for (int i = 4*(22+3*(k%3)); i < 400; ++i) {
                        auto& c = seq[order[i]];
                        char alt;
                        bool conservative = rng()%100 < 35 && c != 'P';
                        do alt = residue(); while (alt == c ||
                            (conservative && BLOSUM62[encode_aa(c)][encode_aa(alt)] < 0));
                        c = alt;
                    }
                }
            } else {
                seq = root[k];
                change(seq,k < multi ? 12+s%6 : 15+k%28);
                if (rng()%3 == 0) seq.insert(rng()%seq.size(),draw(rng()%62));
            }
            data += ">"+std::to_string(100000000+s*per_species+k)+"\n"+seq+"\n";
        }
        ar.add(std::to_string(10+s)+".faa",data);
    }
    auto d = ar.read(threads);
    assert(d.unique_reps.size() == d.proteins.size());
    SearchStats st;
    auto hits = detail::seeded_search(d,threads,st);
    int found[3]{}, total[3]{}, within = 0, across = 0, matching = 0;
    for (int k = multi; k < multi+remote; ++k) total[k%3] += species/2;
    for (auto& h : hits) {
        int i = h.x%per_species, j = h.y%per_species;
        int a = h.x/per_species, b = h.y/per_species;
        if (i < multi && i/copies == j/copies) {
            if (a == b) ++within;
            else { ++across; matching += i == j; }
        } else if (i == j && i >= multi && i < multi+remote && a%2 == 0 && b == a+1) ++found[i%3];
    }
    int expected = species*(species-1)/2*multi;
    std::cout << d.unique_reps.size() << " clustered proteins, " << d.total_residues << " residues, "
              << st.seed_pairs_checked << " seed checks, " << st.candidates_scored << " candidates, "
              << hits.size() << " hits, index " << st.index_s << " filter " << st.filter_s
              << " align " << st.align_s << " closure " << st.closure_s << " total "
              << st.index_s+st.filter_s+st.align_s+st.closure_s << " s\n";
    std::cout << "40-copy pairs within species " << within << "/" << species*multi*(copies-1)/2
              << ", across " << across << "/" << expected*copies << ", matching copies "
              << matching << "/" << expected << "\n";
    for (int i = 0; i < 3; ++i)
        std::cout << 22+3*i << "% identity pairs " << found[i] << "/" << total[i] << std::endl;
    if (per_species == 100) {
        assert(within*100 >= 95*species*multi*(copies-1)/2);
        assert(across*100 >= 60*expected*copies && matching == expected);
        for (int i = 0; i < 3; ++i) assert(found[i]*100 >= (35+10*i)*total[i]);
        for (size_t k = 0; k < hits.size(); ++k) {
            auto& h = hits[k];
            assert(h.x < h.y && h.evalue <= 10);
            if (k) assert(std::tie(hits[k-1].x,hits[k-1].y) < std::tie(h.x,h.y));
        }
        for (int t : {1,16}) {
            auto rerun = detail::seeded_search(d,t,st);
            assert(hits.size() == rerun.size() && std::memcmp(hits.data(),rerun.data(),hits.size()*sizeof(Aln)) == 0);
        }
        std::cout << "Clustered records byte-identical at 1, 4 and 16 threads\n";
    }
}

void benchmark(int count, int length) {
    Archive ar;
    const int species = 12, families = (count+species-1)/species;
    std::discrete_distribution<int> bg(AA_BG_FREQ,AA_BG_FREQ+20);
    std::array<char,65536> pool;
    for (auto& c : pool) c = decode_aa(bg(gen));
    auto residue = [&] { return pool[gen() % pool.size()]; };
    std::vector<std::string> ancestor(families);
    for (auto& seq : ancestor) {
        seq.resize(length/2+gen()%length);
        for (auto& c : seq) c = residue();
    }
    for (int s = 0; s < species; ++s) {
        std::string data;
        for (int f = 0; f < families && s*families+f < count; ++f) {
            auto seq = ancestor[f];
            for (auto& c : seq) if (int(gen()%100) < 12+f%24) c = residue();
            if (f%3 == 0) seq.insert(gen()%seq.size(),random_seq(gen()%32));
            data += ">" + std::to_string(s*families+f) + "\n" + seq + "\n";
        }
        ar.add(std::to_string(s)+".faa",data);
    }
    SearchStats stats;
    double start = omp_get_wtime();
    auto d = ar.read(16);
    stats.parse_s = omp_get_wtime()-start;
    std::cerr << d.unique_reps.size() << " proteins, " << d.total_residues << " residues, parse "
              << stats.parse_s << " s\n";
    auto hits = run_stage1_search(d,16,&stats);
    double elapsed = omp_get_wtime()-start;
    std::vector<int> id;
    for (auto& p : d.proteins) id.push_back(std::stoi(p.name));
    std::vector<int> best(count*species,-1);
    for (size_t i = 0; i < hits.size(); ++i) {
        auto& h = hits[i];
        for (auto [x,y] : {std::pair{h.x,h.y},std::pair{h.y,h.x}}) {
            int& b = best[x*species+id[y]/families];
            if (b < 0 || h.score > hits[b].score) b = i;
        }
    }
    int total = 0, correct = 0;
    for (int x = 0; x < count; ++x) for (int s = 0; s < species; ++s) {
        int target = s*families+id[x]%families;
        if (target == id[x] || target >= count) continue;
        ++total;
        int b = best[x*species+s];
        if (b >= 0 && id[hits[b].x ^ hits[b].y ^ x] == target) ++correct;
    }
    std::cout << stats.total_dp_cells << " cells, " << stats.seed_pairs_checked << " seed checks, "
              << stats.candidates_scored << " candidates, " << hits.size() << " hits\n"
              << "Known family best hits " << correct << "/" << total << " (" << 100.0*correct/total << "%)\n"
              << "index " << stats.index_s << " filter " << stats.filter_s << " align " << stats.align_s
              << " closure " << stats.closure_s << " total " << elapsed << " s\n";
}
}

int main(int argc, char** argv) {
    if (argc == 4 && std::string(argv[1]) == "clustered") {
        clustered(std::stoi(argv[2]),std::stoi(argv[3]));
        return 0;
    }
    if (argc == 2) {
        speed_test(std::stoi(argv[1]));
        return 0;
    }
    if (argc == 3) {
        benchmark(std::stoi(argv[1]),std::stoi(argv[2]));
        return 0;
    }
    parser_test();
    kernel_test();
    profile_test();
    profile_comparisons();
    closure_test();
    exhaustive_test();
    indel_test();
    search_test();
    clustered(100,4);
}
