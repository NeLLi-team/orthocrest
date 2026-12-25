// Command line: <proteomes.tar> <out.tsv> <threads>
#include "common.hpp"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace {
using namespace orthocrest;

// Groups are numbered by their smallest protein name; every protein is written once.
void write_groups(const Dataset& ds, const std::vector<uint32_t>& label, const std::string& path) {
    std::vector<std::vector<const Protein*>> groups;
    for (auto& p : ds.proteins) {
        if (label[p.id] >= groups.size()) groups.resize(label[p.id]+1);
        groups[label[p.id]].push_back(&p);
    }
    auto by_name = [](const Protein* a, const Protein* b) { return a->name != b->name ? a->name < b->name : a->id < b->id; };
    for (auto& g : groups) std::sort(g.begin(),g.end(),by_name);
    std::sort(groups.begin(),groups.end(),[&](auto& a, auto& b) { return by_name(a[0],b[0]); });
    const int width = std::max<int>(6,int(std::to_string(groups.size()).size()));
    std::ofstream out(path,std::ios::binary);
    for (size_t k = 0; k < groups.size(); ++k) {
        auto number = std::to_string(k+1);
        number.insert(0,size_t(width)-number.size(),'0');
        for (auto p : groups[k]) out << "OG" << number << '\t' << p->name << '\n';
    }
    if (!out.flush()) throw std::runtime_error("Cannot write "+path);
}
}

int main(int argc, char** argv) {
    int threads = 0;
    if (argc == 4) {
        auto end = argv[3]+std::strlen(argv[3]);
        if (std::from_chars(argv[3],end,threads).ptr != end) threads = 0;
    }
    if (threads < 1) {
        std::fprintf(stderr,"Usage: %s <proteomes.tar> <out.tsv> <threads>\n",argv[0]);
        return 2;
    }
    try {
        auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
        const double start = now();
        SearchStats stats;
        auto ds = load_proteome_tar(argv[1],threads,&stats.parse_s);
        std::fprintf(stderr,"input: %zu proteins, %zu species, %.2f s\n",ds.proteins.size(),ds.species_names.size(),stats.parse_s);
        double mark = now();
        auto alignments = run_stage1_search(ds,threads,&stats);
        std::fprintf(stderr,"search: %zu alignments, %s, %.2f s\n",alignments.size(),stats.exhaustive ? "exhaustive" : "seeded",now()-mark);
        mark = now();
        auto label = infer_orthogroups(ds,alignments,threads);
        std::fprintf(stderr,"groups: %u, %.2f s\n",label.empty() ? 0 : 1+*std::max_element(label.begin(),label.end()),now()-mark);
        write_groups(ds,label,argv[2]);
        std::fprintf(stderr,"total: %.2f s\n",now()-start);
    } catch (const std::exception& error) {
        std::fprintf(stderr,"orthocrest: %s\n",error.what());
        return 1;
    }
}
