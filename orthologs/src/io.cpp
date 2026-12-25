#include "common.hpp"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <omp.h>
#include <stdexcept>
#include <string_view>
#include <unordered_map>

namespace orthocrest {
namespace {
using View = std::string_view;

std::string pax_path(View s) {
    while (!s.empty()) {
        size_t n = 0;
        auto [p, ec] = std::from_chars(s.data(), s.data()+s.size(), n);
        size_t start = p-s.data()+1;
        if (ec != std::errc{} || n <= start || n > s.size() || *p != ' ' || s[n-1] != '\n')
            throw std::runtime_error("Invalid extended archive header");
        auto entry = s.substr(start, n-start-1);
        if (entry.starts_with("path=")) return std::string(entry.substr(5));
        s.remove_prefix(n);
    }
    return {};
}

struct File {
    std::string name;
    std::streamoff start;
    size_t size;
};

std::vector<File> directory(std::ifstream& in) {
    in.seekg(0, std::ios::end);
    std::streamoff end = in.tellg();
    in.seekg(0);
    std::vector<File> files;
    std::string path;
    char h[512];
    while (in.read(h, sizeof h) && h[0]) {
        size_t bytes = 0;
        auto field = View(h+124,12);
        auto first = field.find_first_not_of(' ');
        if (first != View::npos && field[first]) {
            auto [p, ec] = std::from_chars(field.data()+first, field.end(), bytes, 8);
            if (ec != std::errc{} || (p != field.end() && *p && *p != ' '))
                throw std::runtime_error("Invalid archive size");
        }
        std::streamoff start = in.tellg();
        if (bytes > size_t(end-start)) throw std::runtime_error("Truncated archive member");
        char type = h[156];
        if (type == 'L' || type == 'x') {
            std::string data(bytes, '\0');
            if (!in.read(data.data(), bytes)) throw std::runtime_error("Truncated archive header");
            auto next = type == 'L' ? data.substr(0,data.find_first_of("\0\n",0,2)) : pax_path(data);
            if (!next.empty()) path = std::move(next);
        } else {
            if (path.empty()) {
                path = View(h,100).substr(0,View(h,100).find('\0'));
                if (View(h+257,6) == View("ustar\0",6) && h[345])
                    path = std::string(View(h+345,155).substr(0,View(h+345,155).find('\0'))) + "/" + path;
            }
            if ((!type || type == '0') && path.ends_with(".faa"))
                files.push_back({path.substr(path.rfind('/')+1), start, bytes});
            path.clear();
        }
        in.seekg(start + std::streamoff((bytes+511) & ~size_t(511)));
    }
    std::stable_sort(files.begin(), files.end(), [](auto& a, auto& b) { return a.name < b.name; });
    return files;
}

struct Record { std::string name, seq; };

void append_species(Dataset& d, const File& file, View data) {
    std::vector<Record> records;
    constexpr View spaces = " \t\r\v\f";
    while (!data.empty()) {
        auto n = data.find('\n');
        auto line = data.substr(0,n);
        data.remove_prefix(n == View::npos ? data.size() : n+1);
        if (line.starts_with('>')) {
            size_t start = line.find_first_not_of(spaces,1);
            if (start == View::npos) throw std::runtime_error("Missing protein identifier");
            auto name = line.substr(start);
            records.push_back({std::string(name.substr(0,name.find_first_of(spaces))), {}});
        } else if (!records.empty()) {
            for (unsigned char c : line)
                if (c > ' ' && c != '*') records.back().seq.push_back(char(encode_aa(c)));
        }
    }
    std::stable_sort(records.begin(), records.end(), [](auto& a, auto& b) { return a.name < b.name; });
    if (d.species_names.size() > UINT16_MAX) throw std::length_error("Too many species");
    d.species_names.push_back(file.name);
    d.species_residues.push_back(0);
    std::unordered_map<View,uint32_t> seen;
    for (auto& r : records) {
        if (d.seq_pool.size()+r.seq.size()+SEQ_PAD > UINT32_MAX || r.seq.size() > INT32_MAX/11)
            throw std::length_error("Sequence pool exceeds addressable range");
        auto& p = d.proteins.emplace_back();
        p.name = std::move(r.name);
        p.id = d.proteins.size()-1;
        p.species = d.species_names.size()-1;
        p.length = r.seq.size();
        p.offset = d.seq_pool.size();
        p.prefix_offset = d.self_prefix_pool.size();
        d.seq_pool.insert(d.seq_pool.end(),r.seq.begin(),r.seq.end());
        d.seq_pool.resize(d.seq_pool.size()+SEQ_PAD);
        d.self_prefix_pool.resize(d.self_prefix_pool.size()+p.length+1);
        d.total_residues += p.length;
        d.species_residues.back() += p.length;
        auto [it, inserted] = seen.emplace(r.seq,p.id);
        p.rep_id = it->second;
        d.rep_rank.push_back(inserted ? uint32_t(d.unique_reps.size()) : UINT32_MAX);
        if (inserted) d.unique_reps.push_back(p.id);
        else d.proteins[p.rep_id].flags |= 1;
    }
    d.species_offsets.push_back(d.proteins.size());
}

void annotate(Dataset& d, int threads) {
    d.mask_pool.resize(d.seq_pool.size());
    d.comp_bias_pool.resize(d.seq_pool.size());
    double bg[20]{}, entropy[13]{};
    for (int a = 0; a < 20; ++a)
        for (int b = 0; b < 20; ++b) bg[a] += AA_BG_FREQ[b]*BLOSUM62[a][b];
    for (int i = 1; i <= 12; ++i) entropy[i] = -(i/12.0)*std::log2(i/12.0);
    #pragma omp parallel for schedule(dynamic,32) num_threads(threads)
    for (auto& p : d.proteins) {
        auto seq = d.seq_pool.data()+p.offset;
        auto mask = d.mask_pool.data()+p.offset;
        auto prefix = d.self_prefix_pool.data()+p.prefix_offset;
        int n = p.length, count[21]{};
        double h = 0;
        // Windowed-entropy mask is the union of complete low-entropy windows.
        for (int i = 0; i < n; ++i) {
            if (i >= 12) {
                int k = count[seq[i-12]]--;
                h += entropy[k-1]-entropy[k];
            }
            int k = ++count[seq[i]];
            h += entropy[k]-entropy[k-1];
            if (i >= 11 && h < 2.2) std::fill_n(mask+i-11,12,1);
        }
        for (int i = 0; i < n; ++i) {
            int a = seq[i];
            auto row = BLOSUM62[a];
            prefix[i+1] = prefix[i]+row[a];
            if (!mask[i] && a != AA_UNKNOWN) {
                ++p.info_length;
                p.info_self_score += row[a];
            }
            if (a == AA_UNKNOWN || n < 2) continue;
            int l = std::max(0,i-20), r = std::min(n,i+21), sum = -row[a];
            for (int j = l; j < r; ++j) sum += row[seq[j]];
            double bias = bg[a]-double(sum)/(r-l-1);
            d.comp_bias_pool[p.offset+i] = int8_t(std::clamp(std::lround(2*bias),-120L,120L));
        }
        p.self_score = prefix[n];
    }
}
}

Dataset load_proteome_tar(const std::string& tar_path, int threads, double* parse_s) {
    double start = omp_get_wtime();
    std::ifstream in(tar_path,std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open proteome archive");
    auto files = directory(in);
    Dataset d;
    d.species_offsets.push_back(0);
    in.clear();
    for (const auto& f : files) {
        std::string data(f.size,'\0');
        if (!in.seekg(f.start).read(data.data(),f.size)) throw std::runtime_error("Cannot read proteome");
        append_species(d,f,data);
    }
    annotate(d,std::max(1,threads));
    if (parse_s) *parse_s = omp_get_wtime()-start;
    return d;
}
}
