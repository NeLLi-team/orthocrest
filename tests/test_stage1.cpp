#include "common.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <omp.h>
#include <random>
#include <tuple>

using namespace orthocrest;
namespace orthocrest::detail {
void score_batch(const Dataset&, uint32_t, const uint32_t*, const int*, int, int, const int*, AlignDetail*, bool*);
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
    int diag[16]{}, cut[16]{};
    bool edge[16]{};
    AlignDetail full[16], band[16], screen[16], exact[16];
    for (uint32_t x = 0; x < 2176; x += 17) {
        for (int k = 0; k < 16; ++k) {
            ys[k] = x+1+k;
            auto& a = exact[k] = align_pair_exact(d,x,ys[k],true,true);
            diag[k] = int(a.yb)-int(a.xb);
        }
        detail::score_batch(d,x,ys,diag,16,0,nullptr,screen,edge);
        detail::score_batch(d,x,ys,diag,16,0,cut,full,edge);
        detail::score_batch(d,x,ys,diag,16,48,cut,band,edge);
        for (int k = 0; k < 16; ++k) {
            int y = ys[k];
            const auto& a = exact[k];
            assert(a.score == reference(d,x,y) && a.trace.size() == a.aligned_len);
            assert(a.score == screen[k].score);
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
            same(a,full[k]);
            same(a,band[k]);
            auto b = align_pair_exact(d,y,x,true,false);
            std::swap(b.xb,b.yb); std::swap(b.xe,b.ye); std::swap(b.mask_x,b.mask_y);
            same(a,b);
        }
    }
    ys[0] = 2177;
    diag[0] = 47;
    detail::score_batch(d,2176,ys,diag,1,48,cut,band,edge);
    assert(edge[0]);
    detail::score_batch(d,2176,ys,diag,1,96,cut,band,edge);
    same(band[0],align_pair_exact(d,2176,ys[0],true,false));
    std::fill(d.comp_bias_pool.begin(), d.comp_bias_pool.end(), 0);
    ys[0] = 2179;
    diag[0] = 0;
    detail::score_batch(d,2178,ys,diag,1,0,nullptr,screen,edge);
    assert(screen[0].score == 34100);
    for (int width : {0,48}) {
        detail::score_batch(d,2178,ys,diag,1,width,cut,band,edge);
        assert(band[0].score == 34100 && band[0].identical == 3100);
    }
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
    std::cout << "Transitive recovery without a direct seed passed\n";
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
            assert(prev < key && h.x < h.y && h.score >= 22 && h.evalue <= 20 && std::isfinite(h.dist));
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
    if (argc == 3) {
        benchmark(std::stoi(argv[1]),std::stoi(argv[2]));
        return 0;
    }
    parser_test();
    kernel_test();
    profile_test();
    closure_test();
    search_test();
}
