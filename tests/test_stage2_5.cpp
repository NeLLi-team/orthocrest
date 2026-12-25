// Checks of stages 2-5: exact comparisons on small constructed inputs, then accuracy, thread
// independence and speed on simulated proteomes with known orthogroups. Stage 1 supplies the
// alignments. Usage: test_stage2_5 [part of a test name]
#include "stages25.hpp"
#include <bit>
#include <cfenv>
#include <cstdio>
#include <cstring>
#include <map>
#include <omp.h>
#include <random>
#include <set>
#include <string_view>
#include <tuple>

using namespace orthocrest;
using namespace orthocrest::s25;

namespace {
int checks = 0, failures = 0;
#define CHECK(ok) check(bool(ok),#ok,__LINE__)
void check(bool ok, const char* what, int line) {
    ++checks;
    if (ok) return;
    ++failures;
    std::printf("  FAILED line %d: %s\n",line,what);
}

// Keep the larger error. A NaN counts as larger than everything.
void raise(double& worst, double error) { if (!(error <= worst)) worst = error; }

struct Random {
    std::mt19937_64 engine;
    explicit Random(uint64_t seed) : engine(seed) {}
    double unit() { return double(engine()>>11)*0x1p-53; }
    double in(double a, double b) { return a+(b-a)*unit(); }
    uint32_t below(size_t n) { return uint32_t(engine()%n); }
    double exponential() { return -std::log(1-unit()); }
    double normal() { return std::sqrt(2*exponential())*std::cos(6.283185307179586*unit()); }
    double gamma(double a) {  // mean a, by rejection
        if (a < 1) return gamma(a+1)*std::pow(1-unit(),1/a);
        const double d = a-1/3.0, c = 1/std::sqrt(9*d);
        for (;;) {
            const double x = normal(), v = std::pow(1+c*x,3);
            if (v > 0 && std::log(1-unit()) < 0.5*x*x+d-d*v+d*std::log(v)) return d*v;
        }
    }
};

// ---- sequences and proteomes ----------------------------------------------------------------
using Sequence = std::vector<uint8_t>;
// Residue that replaces `parent` under the substitution matrix, or a background residue.
uint8_t draw(Random& rng, uint8_t parent = AA_UNKNOWN) {
    static const auto cumulative = [] {
        std::array<std::array<double,20>,21> t{};
        for (int b = 0; b < 21; ++b) {
            double sum = 0;
            for (int a = 0; a < 20; ++a) t[b][a] = sum += AA_BG_FREQ[a]*(b < 20 ? std::exp(.3176*BLOSUM62[b][a]) : 1);
            for (auto& x : t[b]) x /= sum;
        }
        return t;
    }();
    const double u = rng.unit();
    uint8_t a = 0;
    while (a < 19 && u > cumulative[parent][a]) ++a;
    return a;
}
Sequence random_sequence(Random& rng, int n) {
    Sequence s(n);
    for (auto& a : s) a = draw(rng);
    return s;
}
Sequence evolve(Random& rng, Sequence s, double time) {
    for (auto& a : s) for (double t = rng.exponential(); t < time; t += rng.exponential()) a = draw(rng,a);
    return s;
}

struct Named { uint32_t species; std::string name; Sequence seq; int family = 0, ancestry = 0; };
struct World {
    std::vector<Named> genes;
    void add(uint32_t species, const std::string& name, Sequence seq) { genes.push_back({species,name,std::move(seq)}); }
};
// Species tree with unit root age: ((0,1),2) against ((3,4),5). Side 1 can duplicate at age 0.7.
void add_family(World& w, Random& rng, const std::string& name, const Sequence& root, double rate, bool duplicate = false) {
    auto leaf = [&](uint32_t s, const std::string& tag, const Sequence& from, double t) {
        w.add(s,name+tag+"_s"+std::to_string(s),evolve(rng,from,t*rate));
    };
    auto half = [&](uint32_t s, const std::string& tag, const Sequence& top, double age) {
        auto outer = evolve(rng,top,(age-0.6)*rate), inner = evolve(rng,outer,0.3*rate);
        leaf(s,tag,inner,0.3);
        leaf(s+1,tag,inner,0.3);
        leaf(s+2,tag,outer,0.6);
    };
    if (duplicate) {
        auto stem = evolve(rng,root,0.3*rate);
        half(0,"a",stem,0.7);
        half(0,"b",stem,0.7);
    } else half(0,"",root,1);
    half(3,"",root,1);
}

// Sorts the genes, so gene i is protein i.
Dataset make_dataset(World& w, uint32_t species) {
    std::stable_sort(w.genes.begin(),w.genes.end(),[](auto& a, auto& b) { return std::tie(a.species,a.name) < std::tie(b.species,b.name); });
    Dataset d;
    d.species_residues.assign(species,0);
    d.species_offsets.assign(species+1,0);
    for (uint32_t s = 0; s < species; ++s) d.species_names.push_back("s"+std::to_string(s));
    std::map<std::pair<uint32_t,std::string_view>,uint32_t> seen;
    for (auto& g : w.genes) {
        Protein p;
        p.id = uint32_t(d.proteins.size());
        p.species = uint16_t(g.species);
        p.name = g.name;
        p.length = p.info_length = uint32_t(g.seq.size());
        p.offset = uint32_t(d.seq_pool.size());
        p.prefix_offset = uint32_t(d.self_prefix_pool.size());
        const std::string_view bytes(reinterpret_cast<const char*>(g.seq.data()),g.seq.size());
        p.rep_id = seen.emplace(std::pair{g.species,bytes},p.id).first->second;
        d.rep_rank.push_back(p.rep_id == p.id ? uint32_t(d.unique_reps.size()) : UINT32_MAX);
        if (p.rep_id == p.id) d.unique_reps.push_back(p.id);
        d.self_prefix_pool.push_back(0);
        for (auto a : g.seq) d.self_prefix_pool.push_back(p.self_score += BLOSUM62[a][a]);
        p.info_self_score = p.self_score;
        d.seq_pool.insert(d.seq_pool.end(),g.seq.begin(),g.seq.end());
        d.seq_pool.resize(d.seq_pool.size()+SEQ_PAD);
        d.species_residues[g.species] += p.length;
        d.total_residues += p.length;
        ++d.species_offsets[g.species+1];
        d.proteins.push_back(p);
    }
    std::partial_sum(d.species_offsets.begin(),d.species_offsets.end(),d.species_offsets.begin());
    d.mask_pool.assign(d.seq_pool.size(),0);
    d.comp_bias_pool.assign(d.seq_pool.size(),0);
    return d;
}

using Names = std::set<std::set<std::string>>;
Names named_groups(const Dataset& d, const std::vector<uint32_t>& label, const std::string& prefix = "") {
    std::map<uint32_t,std::set<std::string>> groups;
    for (auto& p : d.proteins) if (p.name.starts_with(prefix)) groups[label[p.id]].insert(p.name);
    Names out;
    for (auto& [k,members] : groups) out.insert(members);
    return out;
}

// ---- trees ----------------------------------------------------------------------------------
Tree random_tree(Random& rng, uint32_t n) {
    Tree t;
    t.n = n;
    std::vector<uint32_t> open(n);
    std::iota(open.begin(),open.end(),0u);
    while (open.size() > 1) {  // join two random subtrees
        std::swap(open[rng.below(open.size())],open.back());
        const uint32_t a = open.back();
        open.pop_back();
        uint32_t& b = open[rng.below(open.size())];
        t.kid.push_back({a,b});
        b = n+uint32_t(t.kid.size())-1;
    }
    for (uint32_t v = 0; v < 2*n-1; ++v) t.len.push_back(rng.in(0.01,1));
    return t;
}
std::vector<double> path_lengths(const Tree& t) {
    auto parent = t.parents();
    std::vector<double> d(size_t(t.n)*t.n);
    for (uint32_t i = 0; i < t.n; ++i) for (uint32_t j = 0; j < t.n; ++j) for (uint32_t a = i, b = j; a != b;) {
        uint32_t& low = a < b ? a : b;  // parents have larger ids than children
        d[size_t(i)*t.n+j] += t.len[low];
        low = parent[low];
    }
    return d;
}

void test_neighbor_joining() {
    Random rng(1);
    double worst = 0;
    for (int trial = 0; trial < 200; ++trial) {
        uint32_t n = 2+rng.below(40);
        auto d = path_lengths(random_tree(rng,n));
        for (bool weighted : {false,true}) {
            auto back = path_lengths(join_neighbors(n,d,weighted ? d : std::vector<double>{}));
            for (size_t k = 0; k < d.size(); ++k) raise(worst,std::abs(d[k]-back[k]));
        }
    }
    std::printf("  largest path-length error over 400 trees: %.2g\n",worst);
    CHECK(worst < 1e-9);
}


// Six species: ((0,1),2) against ((3,4),5). The root has age 1, and distances equal ages.
double split_age(uint32_t a, uint32_t b) {
    if (a == b) return 0;
    return a/3 != b/3 ? 1 : a%3 == 2 || b%3 == 2 ? 0.6 : 0.3;
}
// Edge above the species on one side of a root.
uint32_t edge_between(const Tree& t, const std::set<uint32_t>& species) {
    const Walk w(t);
    for (uint32_t v = 0; v+1 < w.N; ++v) if (v != t.kid.back()[1]) {
        const auto from = w.leaf.begin()+w.lo[v];
        const auto inside = std::count_if(from,from+w.count[v],[&](uint32_t s) { return species.contains(s); });
        if ((inside == w.count[v] && w.count[v] == species.size()) || (!inside && w.count[v]+species.size() == w.n)) return v;
    }
    return kNone;
}
Calibration six_species() {
    Calibration cal;
    cal.S = 6;
    for (uint32_t a = 0; a < 6; ++a) for (uint32_t b = 0; b < 6; ++b) cal.D.push_back(split_age(a,b));
    cal.join_species();
    const Walk w(cal.unrooted);
    for (uint32_t v = 0; v < 10; ++v) cal.roots.push_back({9,w.length(v)/2});
    const uint32_t root = edge_between(cal.unrooted,{0,1,2});
    cal.roots[root].score = 0;
    cal.set_root(root);
    return cal;
}

// The likelihoods of all copy-number patterns sum to 1, and an open species without a copy
// stands for any number.
void test_copy_numbers() {
    Random rng(2);
    SpeciesTree t;
    t.kid = {{0,1},{3,2}};
    History h;
    h.S = 3;
    for (int v = 0; v < 5; ++v) { h.lost.push_back(rng.in(0.05,0.5)); h.more.push_back(rng.in(0.05,0.6)); }
    h.prepare();
    double total = 0, worst = 0;
    std::array<uint8_t,3> n;
    for (n[0] = 0; n[0] < kCopies; ++n[0]) for (n[1] = 0; n[1] < kCopies; ++n[1]) {
        double sum = 0;
        for (n[2] = 0; n[2] < kCopies; ++n[2]) sum += std::exp(-h.cost(t,n.data(),nullptr));
        total += sum;
        n[2] = 0;
        const uint64_t open = 4;
        raise(worst,std::abs(sum-std::exp(-h.cost(t,n.data(),&open))));
    }
    std::printf("  sum of all pattern probabilities - 1: %.2g, largest gap for an open species: %.2g\n",total-1,worst);
    CHECK(std::abs(total-1) < 1e-9);
    CHECK(worst < 1e-9);
}

// A gene of copy 1 descends from a duplication of the given age. It evolves `pace` times as fast.
struct Leaf { uint32_t species; int copy; };
std::vector<std::vector<uint32_t>> cut_family(const std::vector<Leaf>& leaf, double duplication, double pace, double error, Random& rng,
                                              const Calibration& cal, double (*age_of)(uint32_t,uint32_t) = split_age) {
    const uint32_t n = uint32_t(leaf.size());
    std::vector<double> d(size_t(n)*n);
    for (uint32_t i = 0; i < n; ++i) for (uint32_t j = 0; j < i; ++j) {
        const double age = std::max(age_of(leaf[i].species,leaf[j].species),leaf[i].copy != leaf[j].copy ? duplication : 0);
        double length = age;
        for (auto k : {i,j}) if (leaf[k].copy) length += (pace-1)*std::min(age,duplication)/2;
        d[size_t(i)*n+j] = d[size_t(j)*n+i] = length*(1+error*rng.normal());
    }
    GeneTree g;
    g.columns = 400;
    g.size.assign(n,1);
    for (uint32_t i = 0; i < n; ++i) {  // rates from the nearest gene in every other species, as in stage 2
        std::vector<double> ratio;
        for (uint32_t s = 0; s < cal.S; ++s) {
            double near = 9;
            for (uint32_t j = 0; j < n; ++j) if (leaf[j].species == s) near = std::min(near,d[size_t(i)*n+j]);
            if (s != leaf[i].species && near < 9) ratio.push_back(near/split_age(s,leaf[i].species));
        }
        g.rate.push_back(quantile(ratio,0.4));
        g.species.push_back(leaf[i].species);
    }
    g.tree = join_neighbors(n,d);
    g.geo = measure(g.tree,d);
    std::fill(g.tree.err.begin(),g.tree.err.end(),0.02);
    const auto label = cut_tree(g,cal);
    std::vector<std::vector<uint32_t>> groups(1+*std::max_element(label.begin(),label.end()));
    for (uint32_t i = 0; i < n; ++i) groups[label[i]].push_back(i);
    return groups;
}

void test_cuts() {
    Random rng(3);
    auto cal = six_species();
    std::vector<Leaf> single, twice, clade;
    for (uint32_t s = 0; s < 6; ++s) {
        single.push_back({s,0});
        for (int copy = 0; copy < 2; ++copy) {
            twice.push_back({s,copy});
            if (s < 3 || !copy) clade.push_back({s,copy});
        }
    }
    auto doubled = cal;  // species 0 to 2 share a genome duplication
    doubled.history.more[cal.species.lca[0*11+2]] = 0.5;
    doubled.history.prepare();
    // The copies of a duplication before the root form the two right groups.
    auto right = [](const std::vector<std::vector<uint32_t>>& old) {
        return old.size() == 2 && old[0].size() == 6 && old[1].size() == 6 &&
               std::all_of(old[0].begin(),old[0].end(),[&](uint32_t i) { return i%2 == old[0][0]%2; });
    };
    int whole = 0, apart = 0, together = 0, uneven = 0, same = 0;
    const int trials = 200;
    for (int trial = 0; trial < trials; ++trial) {
        whole += cut_family(single,0,1,0.03,rng,cal).size() == 1;
        apart += right(cut_family(twice,1.7,1,0.03,rng,cal));
        together += cut_family(clade,0.8,1,0.03,rng,cal).size() == 1;      // after the root, in one clade
        uneven += cut_family(clade,0.8,2.5,0.03,rng,doubled).size() == 1;  // the same, and one copy evolves faster
    }
    std::printf("  right: %d of %d families without duplicates, %d with old, %d with recent, %d with recent uneven duplicates\n",whole,trials,apart,together,uneven);
    CHECK(whole >= 198 && apart >= 198 && together >= 198 && uneven >= 190);

    // Genes that follow another possible root, between species 2 and all others. This only
    // disturbs the cuts if the species root counts as certain.
    auto other = [](uint32_t a, uint32_t b) { return a == b ? 0.0 : a == 2 || b == 2 ? 1.0 : a/3 != b/3 ? 0.85 : split_age(a,b); };
    auto doubtful = cal;
    doubtful.roots[edge_between(cal.unrooted,{2})].score = kRootGap/2;
    doubtful.set_root(cal.root_edge);
    int certain = 0, open = 0;
    for (int trial = 0; trial < trials; ++trial) {
        certain += right(cut_family(twice,1.7,1,0.03,rng,cal,other));
        open += right(cut_family(twice,1.7,1,0.03,rng,doubtful,other));
    }
    std::printf("  right with genes that follow another root: %d if the species root is certain, %d if it is doubtful\n",certain,open);
    CHECK(open >= 180 && certain < 20);

    // Neither the order of the leaves nor the arbitrary root of the tree matters. The family has
    // an odd number of genes, because mirror images would tie.
    twice.pop_back();
    for (int trial = 0; trial < trials; ++trial) {
        std::vector<uint32_t> order(twice.size());
        std::iota(order.begin(),order.end(),0u);
        for (size_t i = order.size(); i > 1; --i) std::swap(order[i-1],order[rng.below(i)]);
        std::vector<Leaf> moved;
        for (auto i : order) moved.push_back(twice[i]);
        Random unused(0);
        const double age = rng.in(0.6,1.6);  // often a close call
        std::set<std::set<uint32_t>> a, b;
        for (auto& g : cut_family(twice,age,1.3,0,unused,cal)) a.insert({g.begin(),g.end()});
        for (auto& g : cut_family(moved,age,1.3,0,unused,cal)) {
            std::set<uint32_t> back;
            for (auto i : g) back.insert(order[i]);
            b.insert(back);
        }
        same += a == b;
    }
    CHECK(same == trials);
}

// Average linkage with a size limit: groups respect the limit, and no two groups that could
// still merge are left.
void test_linkage() {
    Random rng(4);
    size_t merged = 0;
    for (int trial = 0; trial < 200; ++trial) {
        const uint32_t n = 2+rng.below(40);
        std::vector<std::map<uint32_t,double>> sum(n);
        std::vector<double> size;
        for (uint32_t i = 0; i < n; ++i) size.push_back(1+rng.below(4));
        for (uint32_t i = 0; i < n; ++i) for (uint32_t j = 0; j < i; ++j) if (rng.unit() < 0.4) sum[i][j] = sum[j][i] = rng.unit()*size[i]*size[j];
        const auto label = link_averages(sum,size,0.3,12).labels();
        const uint32_t groups = 1+*std::max_element(label.begin(),label.end());
        std::vector<double> total(groups), link(size_t(groups)*groups);
        for (uint32_t i = 0; i < n; ++i) {
            total[label[i]] += size[i];
            for (auto [j,s] : sum[i]) link[size_t(label[i])*groups+label[j]] += s;
        }
        for (uint32_t a = 0; a < groups; ++a) {
            CHECK(total[a] <= 12);
            for (uint32_t b = 0; b < a; ++b) CHECK(total[a]+total[b] > 12 || link[size_t(a)*groups+b] < 0.3*total[a]*total[b]);
        }
        merged += n-groups;
    }
    CHECK(merged > 1000);
}

// ---- profile alignment ----------------------------------------------------------------------
int textbook_score(const Dataset& d, const Protein& p, const Profile& prof) {
    const int m = int(p.length), n = int(prof.length);
    std::vector<int> h(n+1), e(n+1,-1000000);
    int best = 0;
    for (int i = 1; i <= m; ++i) {
        int corner = 0, f = -1000000;
        for (int j = 1; j <= n; ++j) {
            e[j] = std::max(h[j]-GAP_OPEN,e[j])-GAP_EXT;
            f = std::max(h[j-1]-GAP_OPEN,f)-GAP_EXT;
            const int match = corner+prof.scores[size_t(j-1)*AA_ALPHABET+d.seq_pool[p.offset+uint32_t(i-1)]];
            corner = h[j];
            h[j] = std::max({0,match,e[j],f});
            best = std::max(best,h[j]);
        }
    }
    return best;
}
void test_profile_alignment() {
    Random rng(5);
    World w;
    const auto root = random_sequence(rng,200);
    for (uint32_t i = 0; i < 75; ++i) {  // relatives with random flanks, and unrelated proteins
        auto s = random_sequence(rng,int(rng.below(60)));
        if (i%5) {
            const auto part = evolve(rng,Sequence(root.begin()+rng.below(60),root.end()-rng.below(60)),rng.in(0.1,1.5));
            s.insert(s.end(),part.begin(),part.end());
            if (i%3 == 0) s.erase(s.begin()+ptrdiff_t(s.size()/2),s.begin()+ptrdiff_t(s.size()/2+1+rng.below(12)));
        }
        const auto tail = random_sequence(rng,1+int(rng.below(60)));
        s.insert(s.end(),tail.begin(),tail.end());
        w.add(i%3,"p"+std::to_string(100+i),s);
    }
    const auto d = make_dataset(w,3);
    const Context c(d,{},4);
    std::vector<uint32_t> members(c.R);
    std::iota(members.begin(),members.end(),0u);
    const auto prof = build_profile(c,members,1,nullptr);
    CHECK(prof.length > 100);
    std::vector<Band> bands;
    std::vector<int> want;
    const auto hits = align_to_profile(c,members,prof,{});
    for (uint32_t r = 0; r < c.R; ++r) {
        want.push_back(textbook_score(d,c.protein(r),prof));
        CHECK(hits[r].score == want[r]);
        int score = 0, last = -1, column = -1;  // the path must earn the score
        Band around;
        for (int k = 0; k < int(hits[r].prof_to_seq.size()); ++k) if (const int at = hits[r].prof_to_seq[size_t(k)]; at >= 0) {
            score += prof.scores[size_t(k)*AA_ALPHABET+d.seq_pool[c.protein(r).offset+uint32_t(at)]];
            for (const int gap : {last < 0 ? 0 : at-last-1, column < 0 ? 0 : k-column-1}) if (gap) score -= GAP_OPEN+gap*GAP_EXT;
            around = around.empty() ? Band{k-at,k-at} : Band{std::min(around.low,k-at),std::max(around.high,k-at)};
            last = at;
            column = k;
        }
        CHECK(score == want[r]);
        bands.push_back(around);
    }
    const auto banded = align_to_profile(c,members,prof,bands);  // the narrowest bands that hold the paths
    for (uint32_t r = 0; r < c.R; ++r) CHECK(banded[r].score == want[r]);

    // A short match near the end of a long profile needs more than a signed 16-bit column.
    Profile long_profile;
    long_profile.length = 33000;
    long_profile.scores.assign(size_t(long_profile.length)*AA_ALPHABET,-4);
    for (size_t k = long_profile.length-10; k < long_profile.length; ++k)
        std::fill_n(&long_profile.scores[k*AA_ALPHABET],AA_ALPHABET,5);
    const auto late = align_to_profile(c,{members.data(),1},long_profile,{});
    CHECK(late[0].score == 50 && late[0].prof_end == long_profile.length && late[0].aligned_len == 10);

    World conserved;
    conserved.add(0,"long",random_sequence(rng,3300));
    const auto seq = make_dataset(conserved,1);
    Profile strong;
    strong.length = 3300;
    strong.scores.assign(size_t(strong.length)*AA_ALPHABET,10);
    const auto high = align_to_profile(Context(seq,{},1),{members.data(),1},strong,{});
    CHECK(high[0].score == 33000 && high[0].aligned_len == 3300);
}


// ---- stages 2-4 on constructed proteomes ------------------------------------------------------
std::vector<uint32_t> groups_of(const Dataset& d, int threads = 4) { return infer_orthogroups(d,run_stage1_search(d,threads),threads); }

void add_background(World& w, Random& rng, int families) {
    for (int f = 0; f < families; ++f)
        add_family(w,rng,"bg"+std::to_string(100+f),random_sequence(rng,150+int(rng.below(120))),rng.in(0.25,0.6));
}

void test_bridge(int second) {
    Random rng(4);
    World w;
    add_background(w,rng,12);
    auto a = random_sequence(rng,180), b = random_sequence(rng,second);
    for (uint32_t s = 0; s < 5; ++s) {
        w.add(s,"dom_A"+std::to_string(s),evolve(rng,a,0.35));
        w.add(s,"dom_B"+std::to_string(s),evolve(rng,b,0.35));
    }
    auto fused = evolve(rng,a,0.35), tail = evolve(rng,b,0.35);
    fused.insert(fused.end(),tail.begin(),tail.end());
    w.add(5,"dom_AB5",fused);
    const auto d = make_dataset(w,6);
    const auto hits = run_stage1_search(d,4);
    Context c(d,hits,4);
    auto cal = calibrate(c);
    auto graph = build_graph(c,cal);
    std::set<char> kinds;
    for (auto [x,y,weight] : graph.links) for (auto [p,q] : {std::pair{x,y},std::pair{y,x}})
        if (c.protein(p).name == "dom_AB5") kinds.insert(c.protein(q).name[4]);
    CHECK(kinds.size() == 1);
    auto groups = named_groups(d,infer_orthogroups(d,hits,4),"dom_");
    CHECK(groups.size() == 2);
    for (auto& g : groups) {
        std::set<char> pure;
        for (auto& name : g) if (name != "dom_AB5") pure.insert(name[4]);
        CHECK(pure.size() == 1);
    }
}
// Unrelated A and B in species 0, and their exact fusion in species 1. B is no near-best hit of
// the fusion, so only the veto of the bridge test keeps it out of the gene tree of A.
void test_exact_fusion() {
    Random rng(9);
    World w;
    add_background(w,rng,12);
    auto a = random_sequence(rng,160), b = random_sequence(rng,96), fused = a;
    fused.insert(fused.end(),b.begin(),b.end());
    w.add(0,"dom_A",a);
    w.add(0,"dom_B",b);
    w.add(1,"dom_AB",fused);
    const auto d = make_dataset(w,6);
    CHECK(named_groups(d,groups_of(d),"dom_") == Names({{"dom_A","dom_AB"},{"dom_B"}}));
}
void test_bridges() {
    test_bridge(160);  // both parts are near-best hits of the fused protein
    test_bridge(95);   // only the longer part is
    test_exact_fusion();
}

Aln full_hit(uint32_t x, uint32_t y, float dist) {  // covers both proteins completely
    Aln a;
    a.x = x;
    a.y = y;
    a.score = a.raw_score = 500;
    a.evalue = 1e-30f;
    a.dist = dist;
    a.aligned_len = 200;
    a.mask_x = a.mask_y = ~0ULL;
    return a;
}

// One protein in each of species A to D. A-D is unknown, and A-C and B-D are inflated.
void test_species_distances() {
    Random rng(8);
    World w;
    for (uint32_t s = 0; s < 4; ++s) w.add(s,"p"+std::to_string(s),random_sequence(rng,200));
    auto d = make_dataset(w,4);
    std::vector<Aln> hits;
    for (auto [x,y,dist] : {std::tuple{0u,1u,0.1f},{0u,2u,1.0f},{1u,2u,0.1f},{1u,3u,1.0f},{2u,3u,0.1f}})
        hits.push_back(full_hit(x,y,dist));
    auto cal = calibrate(Context(d,hits,1));
    CHECK(std::abs(cal.D[2]-1) < 1e-6);    // measured distances stay
    CHECK(std::abs(cal.D[3]-0.3) < 1e-6);  // the unknown one takes the path A-B-C-D
}

// Leaf clades against plain average linkage that recomputes every mean age from the pairs.
void test_young_clades() {
    Random rng(10);
    int merged = 0;
    for (int trial = 0; trial < 100; ++trial) {
        const uint32_t n = 2+rng.below(15);
        World w;
        for (uint32_t i = 0; i < n; ++i) w.add(0,"p"+std::to_string(100+i),random_sequence(rng,30));
        auto d = make_dataset(w,1);
        std::vector<Aln> hits;
        std::vector<double> age(size_t(n)*n,2);
        for (uint32_t i = 0; i < n; ++i) for (uint32_t j = i+1; j < n; ++j) if (rng.unit() < 0.8) {
            hits.push_back(full_hit(i,j,float(rng.in(0,1))));
            age[i*n+j] = age[j*n+i] = hits.back().dist;
        }
        Calibration cal;
        cal.rho.assign(n,1);
        cal.species.reach = {0.5};  // so ages equal distances
        std::vector<uint32_t> members(n);
        std::iota(members.begin(),members.end(),0u);
        std::vector<std::vector<uint32_t>> found, plain;
        young_clades(Context(d,hits,1),cal,members,found);
        for (auto i : members) plain.push_back({i});
        for (;;) {
            double low = 0.5;
            size_t a = 0, b = 0;
            for (size_t q = 1; q < plain.size(); ++q) for (size_t p = 0; p < q; ++p) {
                double sum = 0;
                for (auto i : plain[p]) for (auto j : plain[q]) sum += age[i*n+j];
                sum /= double(plain[p].size()*plain[q].size());
                if (sum <= low) { low = sum; a = p; b = q; }
            }
            if (a == b) break;
            plain[a].insert(plain[a].end(),plain[b].begin(),plain[b].end());
            plain.erase(plain.begin()+ptrdiff_t(b));
            ++merged;
        }
        for (auto& g : plain) std::sort(g.begin(),g.end());
        std::sort(plain.begin(),plain.end());
        std::sort(found.begin(),found.end());
        CHECK(found == plain);
    }
    CHECK(merged > 300);
}

// A hub with far more neighbors than a column may keep, next to a separate dense cluster.
void test_flow() {
    std::vector<std::vector<std::pair<uint32_t,float>>> adj(5010);
    auto link = [&](uint32_t a, uint32_t b, float w) { adj[a].push_back({b,w}); adj[b].push_back({a,w}); };
    for (uint32_t i = 1; i < 5000; ++i) link(0,i,1);
    for (uint32_t i = 5000; i < 5010; ++i) for (uint32_t j = i+1; j < 5010; ++j) link(i,j,1);
    link(4999,5000,0.01f);
    auto label = flow_clusters(adj,1.5,4);
    CHECK(std::count(label.begin(),label.end(),label[5005]) == 10);
    CHECK(label == flow_clusters(adj,1.5,1));
}

void test_duplications() {
    Random rng(5);
    World w;
    add_background(w,rng,20);
    auto ancestor = random_sequence(rng,320);
    add_family(w,rng,"old_x",evolve(rng,ancestor,0.45),0.45);
    add_family(w,rng,"old_y",evolve(rng,ancestor,0.45),0.45);
    add_family(w,rng,"wgd_",random_sequence(rng,320),0.45,true);
    const auto d = make_dataset(w,6);
    const auto label = groups_of(d);
    auto old = named_groups(d,label,"old_");
    CHECK(old.size() == 2);
    CHECK(old.contains(*named_groups(d,std::vector<uint32_t>(d.proteins.size()),"old_x").begin()));
    CHECK(old.contains(*named_groups(d,std::vector<uint32_t>(d.proteins.size()),"old_y").begin()));
    auto recent = named_groups(d,label,"wgd_");
    CHECK(recent.size() == 1 && recent.begin()->size() == 9);
    CHECK(named_groups(d,label,"bg").size() == 20);

    // With no substitutions, internal edges have neither length nor sampling error.
    World identical;
    for (uint32_t i = 0; i < 6; ++i) identical.add(i,"p"+std::to_string(i),ancestor);
    const auto same = make_dataset(identical,6);
    std::feclearexcept(FE_ALL_EXCEPT);
    const auto groups = groups_of(same,1);
    CHECK(!std::fetestexcept(FE_INVALID | FE_DIVBYZERO));
    CHECK(std::count(groups.begin(),groups.end(),groups.front()) == 6);
}

// Stage 5 alone: hand it a partition in which chosen proteins were left over.
void test_rescue() {
    Random rng(7);
    World w;
    add_background(w,rng,14);
    const auto root = random_sequence(rng,260);
    add_family(w,rng,"dup__",root,0.4,true);  // copies a and b in species 0-2, one copy in 3-5
    w.add(4,"orphan",random_sequence(rng,200));
    Sequence clade;
    for (auto& g : w.genes) {
        if (g.name == "bg104_s3") g.seq = {g.seq.begin()+40,g.seq.begin()+110};  // a fragment
        if (g.name == "bg105_s1") clade = g.seq;
    }
    for (auto tag : {"x","y"}) w.add(1,std::string("bg105_s1")+tag,evolve(rng,clade,0.05));
    const auto d = make_dataset(w,6);
    const auto hits = run_stage1_search(d,4);
    const Context c(d,hits,4);
    const auto cal = calibrate(c);
    auto rank = [&](const std::string& name) {
        for (uint32_t r = 0; r < c.R; ++r) if (c.protein(r).name == name) return r;
        std::abort();
    };
    // Groups follow the first five letters. Leftover groups come from the same gene tree or from another one.
    auto run = [&](const std::vector<std::vector<std::string>>& leftovers, bool same_tree) {
        s25::Partition part;
        std::map<std::string,uint32_t> id;
        for (uint32_t r = 0; r < c.R; ++r) {
            const uint32_t k = id.emplace(c.protein(r).name.substr(0,5),uint32_t(id.size())).first->second;
            part.group.push_back(k);
            part.unit.push_back(k);
        }
        uint32_t next = uint32_t(id.size());
        for (auto& names : leftovers) {
            for (auto& name : names) {
                part.group[rank(name)] = next;
                if (!same_tree) part.unit[rank(name)] = next;
            }
            ++next;
        }
        rescue(c,cal,build_graph(c,cal),part);
        return part.group;
    };
    auto together = [&](const std::vector<uint32_t>& group, const char* a, const char* b) { return group[rank(a)] == group[rank(b)]; };
    for (bool same_tree : {false,true}) {
        const auto group = run({{"dup__a_s0"},{"dup___s5"},{"bg103_s4"},{"bg104_s3"},{"bg105_s1","bg105_s1x","bg105_s1y"},{"bg106_s0","bg107_s0"}},same_tree);
        CHECK(together(group,"dup___s5","dup___s4"));  // its species is missing in the group
        CHECK(together(group,"bg103_s4","bg103_s1"));
        CHECK(together(group,"bg104_s3","bg104_s1"));
        // A paralog is present: accepted unless a gene tree already separated the two.
        CHECK(together(group,"dup__a_s0","dup__b_s0") == !same_tree);
        for (auto name : {"bg105_s1","bg105_s1x","bg105_s1y"}) CHECK(together(group,name,"bg105_s2"));  // moves as a whole
        CHECK(!together(group,"bg106_s0","bg106_s1") && !together(group,"bg107_s0","bg107_s1"));         // members disagree
        for (auto name : {"bg103_s4","dup___s4","bg106_s1"}) CHECK(!together(group,"orphan",name));
    }
}

void test_rescue_evidence() {
    Random rng(72);
    World w;
    const auto root = random_sequence(rng,300);
    w.add(0,"a",root);
    w.add(0,"b",evolve(rng,root,0.35));
    w.add(1,"c",root);
    w.add(2,"d",root);
    const Sequence fragment(root.begin(),root.begin()+100);
    auto mosaic = random_sequence(rng,85);
    mosaic.insert(mosaic.end(),fragment.begin(),fragment.end());
    w.add(3,"mosaic",mosaic);
    w.add(4,"fragment",fragment);
    const auto d = make_dataset(w,5);
    auto hits = run_stage1_search(d,4);
    const Context c(d,hits,4);
    auto cal = calibrate(c);
    cal.species.reach.assign(c.S,0.5);
    cal.rho.assign(c.R,1);
    cal.rho[1] = 4;  // the leftover's own high rate would make an old split look recent
    const auto pair = c.between(0,1);
    CHECK(pair != kNone);
    if (pair == kNone) return;
    for (auto [age,observed] : {std::pair{0.4f,true}, std::pair{2.0f,true}, std::pair{2.0f,false}}) {
        hits[pair].dist = age;
        hits[pair].evalue = observed ? 1e-20f : 1.0f;
        Partition part{{0,1,0,0,2,3},{0,1,0,0,2,3}};
        auto graph = build_graph(c,cal);
        rescue(c,cal,graph,part);
        CHECK((part.group[1] == 0) == (!observed || age < 1));  // a full match can fill a missing hit
        CHECK(part.group[4] != 0);  // one common domain, unrelated flank
        CHECK(part.group[5] == 0);  // same domain covers the entire fragment
        graph.veto[5] = UINT64_MAX;
        Partition rejected{{0,1,0,0,2,3},{0,1,0,0,2,3}};
        rescue(c,cal,graph,rejected);
        CHECK(rejected.group[5] != 0);
    }
}

void test_partition() {
    Random rng(6);
    World w;
    add_background(w,rng,15);
    for (int k = 0; k < 6; ++k) w.add(k,"orphan"+std::to_string(k),random_sequence(rng,120));
    const auto copy = w.genes[7];
    for (int k = 0; k < 3; ++k) w.add(copy.species,copy.name+"_copy"+std::to_string(k),copy.seq);
    for (int k = 0; k < 4; ++k) w.add(k/2,"empty"+std::to_string(k),{});
    w.add(3,"tiny",{0,1,2});
    const auto d = make_dataset(w,6);
    const auto hits = run_stage1_search(d,4);
    const auto label = infer_orthogroups(d,hits,1);
    CHECK(label.size() == d.proteins.size());
    std::vector<uint32_t> size(1+*std::max_element(label.begin(),label.end()));
    for (auto k : label) ++size[k];
    CHECK(!std::count(size.begin(),size.end(),0u));  // labels are 0..G-1
    for (auto& p : d.proteins) {
        if (p.length && p.id != p.rep_id) CHECK(label[p.id] == label[p.rep_id]);
        if (!p.length || p.name.starts_with("orphan") || p.name == "tiny") CHECK(size[label[p.id]] == 1);
    }
    for (int threads : {4,16}) CHECK(infer_orthogroups(d,hits,threads) == label);

    // Degenerate inputs: no proteins, one to three species, no alignments.
    CHECK(infer_orthogroups(Dataset{},{},4).empty());
    for (uint32_t species = 1; species <= 3; ++species) {
        World few;
        for (auto& g : w.genes) if (g.species < species) few.genes.push_back(g);
        const auto small = make_dataset(few,species);
        const auto found = run_stage1_search(small,4);
        const auto groups = infer_orthogroups(small,found,4);
        CHECK(groups.size() == small.proteins.size() && infer_orthogroups(small,found,1) == groups);
        if (species > 1) CHECK(named_groups(small,groups,"bg").size() == 15);
        CHECK(infer_orthogroups(small,{},4).size() == small.proteins.size());
    }
}

// ---- simulated evolution --------------------------------------------------------------------
// Species tree: species first, root last at age 1. `rate` and `loss` are relative.
struct Branch { int parent; double age, rate, loss = 1; };
struct Doubling { int branch; double age, keep, uneven = 0.5; };  // whole-genome duplication
struct Scenario {
    std::vector<Branch> tree;
    std::vector<Doubling> doublings;
    double divergence, spread;           // replacements per site from root to tip, SD of ln(family rate)
    double duplicated, lost;             // events per gene lineage and unit of time
    double uneven, faster[2];            // how often one copy speeds up after other duplications, and how much
    double paralogs; int most; double oldest[2];  // more gene lineages at the root: chance, limit, age range
    double fragments, fusions, loners, bursts;    // chances
    double domains, domain_age[2]; int repeats;   // domains that unrelated families share
    double length, length_spread;
    int families, smallest = 1, species_needed = 1, with_doubled = 0;
    int species() const { return int(tree.size()+1)/2; }
};
struct Lineage { Sequence aa; std::vector<float> rate; double pace = 1; };  // site rates, speed of the gene

Lineage new_gene(Random& rng, int n, double slow = 1) {
    Lineage g;
    double region = 1;
    for (int i = 0; i < n; ++i) {
        if (i%15 == 0) region = rng.in(0.4,1.6);  // conserved and variable regions
        g.aa.push_back(draw(rng));
        g.rate.push_back(float(slow*region*rng.gamma(0.8)/0.8));
    }
    return g;
}
void insert(Lineage& to, size_t at, const Lineage& part) {
    to.aa.insert(to.aa.begin()+ptrdiff_t(at),part.aa.begin(),part.aa.end());
    to.rate.insert(to.rate.begin()+ptrdiff_t(at),part.rate.begin(),part.rate.end());
}
// Replacements at site-specific rates, and one insertion or deletion per 50 replacements.
void evolve(Random& rng, Lineage& g, double time) {
    for (size_t i = 0; i < g.aa.size(); ++i)
        for (double t = rng.exponential(); t < time*g.rate[i]; t += rng.exponential()) g.aa[i] = draw(rng,g.aa[i]);
    const double events = 0.02*time*double(g.aa.size());
    for (double t = rng.exponential(); t < events && g.aa.size() > 40; t += rng.exponential()) {
        size_t at = rng.below(g.aa.size());
        for (int k = 0; k < 2; ++k) if (const size_t o = rng.below(g.aa.size()); g.rate[o] > g.rate[at]) at = o;  // at variable sites
        const size_t n = 1+size_t(3*rng.exponential());
        if (rng.unit() < 0.5) {
            const auto end = ptrdiff_t(std::min(g.aa.size(),at+n));
            g.aa.erase(g.aa.begin()+ptrdiff_t(at),g.aa.begin()+end);
            g.rate.erase(g.rate.begin()+ptrdiff_t(at),g.rate.begin()+end);
        } else {
            Lineage part;
            for (size_t k = 0; k < n; ++k) part.aa.push_back(draw(rng));
            part.rate.assign(n,1.5f);
            insert(g,at,part);
        }
    }
}

struct Simulator {
    const Scenario& s;
    std::vector<std::vector<int>> kids;
    std::vector<Lineage> domains;
    Simulator(const Scenario& scenario, uint64_t seed) : s(scenario), kids(s.tree.size()) {
        for (int v = 0; v+1 < int(s.tree.size()); ++v) kids[size_t(s.tree[size_t(v)].parent)].push_back(v);
        Random rng(seed);
        for (int k = 0; k < 40; ++k) domains.push_back(new_gene(rng,60+int(rng.below(70)),0.45));
    }
    void grow(Random& rng, Lineage& g, double time, double rate) const {
        evolve(rng,g,time*s.divergence*rate*g.pace*std::exp(0.25*rng.normal()-0.03));
    }
    void speed_up_one(Random& rng, Lineage& a, Lineage& b, double chance) const {
        if (rng.unit() < chance) (rng.unit() < 0.5 ? a : b).pace *= rng.in(s.faster[0],s.faster[1]);
    }
    // One gene on the branch above node v, from the given age downwards.
    void descend(Random& rng, Lineage g, int v, double age, double rate, int burst, World& out) const {
        const auto& b = s.tree[size_t(v)];
        const double duplicated = s.duplicated*(v == burst ? 12 : 1), events = duplicated+s.lost*b.loss;
        for (;;) {
            double next = age-rng.exponential()/events, keep = -1, uneven = s.uneven;
            for (auto& w : s.doublings) if (w.branch == v && w.age < age-1e-12 && w.age > std::max(next,b.age)) { next = w.age; keep = w.keep; uneven = w.uneven; }
            if (next <= b.age) break;
            grow(rng,g,age-next,b.rate*rate);
            age = next;
            if (rng.unit() < (keep < 0 ? duplicated/events : keep)) {
                auto other = g;
                speed_up_one(rng,g,other,uneven);
                descend(rng,std::move(other),v,age,rate,burst,out);
            } else if (keep < 0) return;  // lost
        }
        grow(rng,g,age-b.age,b.rate*rate);
        if (kids[size_t(v)].empty()) out.add(uint32_t(v),"",g.aa);
        for (int k : kids[size_t(v)]) descend(rng,g,k,b.age,rate,burst,out);
    }
    // Families that descend from one older gene. Each existed as one gene at the root.
    std::vector<World> relatives(uint64_t seed) const {
        Random rng(seed);
        int n = 1;
        while (n < s.most && rng.unit() < s.paralogs) ++n;
        const double rate = std::exp(s.spread*rng.normal()-0.3*s.spread*s.spread);
        auto root = new_gene(rng,std::clamp(int(s.length*std::exp(s.length_spread*rng.normal()-0.5*s.length_spread*s.length_spread)),60,9000));
        if (rng.unit() < s.domains) for (int kinds = 1+int(rng.below(2)); kinds--;) {
            const auto& kind = domains[size_t(40*std::pow(rng.unit(),3.5))];  // a few domains are very common
            for (int copies = 1+int(rng.below(size_t(s.repeats))); copies--;) {
                auto domain = kind;
                evolve(rng,domain,rng.in(s.domain_age[0],s.domain_age[1]));
                insert(root,rng.below(root.aa.size()+1),domain);
            }
        }
        std::vector<Lineage> gene{root};
        std::vector<double> age{s.oldest[1]};
        while (int(gene.size()) < n) {
            const size_t p = rng.below(gene.size());
            const double split = s.oldest[0]+(age[p]-s.oldest[0])*std::pow(rng.unit(),1.3);
            grow(rng,gene[p],age[p]-split,rate);
            auto other = gene[p];
            speed_up_one(rng,gene[p],other,s.uneven);
            gene.push_back(std::move(other));
            age[p] = split;
            age.push_back(split);
        }
        std::vector<World> out(gene.size());
        for (size_t i = 0; i < gene.size(); ++i) {
            grow(rng,gene[i],age[i]-1,rate);
            const double own = rate*std::exp(0.25*rng.normal());
            const int burst = rng.unit() < s.bursts ? int(rng.below(s.tree.size()-1)) : -1;
            for (int v : kids.back()) descend(rng,gene[i],v,1,own,burst,out[i]);
        }
        return out;
    }
};

World simulate(const Scenario& s, uint64_t seed) {
    const Simulator simulator(s,seed);
    const size_t species = size_t(s.species());
    World w;
    int families = 0, doubled = 0, ancestry = 0;
    for (uint64_t start = seed*1000003; families < s.families; start += 256) {
        std::vector<std::vector<World>> made(256);
        #pragma omp parallel for schedule(dynamic)
        for (size_t i = 0; i < made.size(); ++i) made[i] = simulator.relatives(start+i);
        for (auto& relatives : made) for (ancestry += 1; auto& family : relatives) {
            std::vector<int> copies(species);
            for (auto& g : family.genes) ++copies[g.species];
            const bool two = *std::max_element(copies.begin(),copies.end()) > 1;
            const auto present = std::ptrdiff_t(species)-std::count(copies.begin(),copies.end(),0);
            if (families == s.families || int(family.genes.size()) < s.smallest || present < s.species_needed) continue;
            if (s.with_doubled && (two ? doubled == s.with_doubled : families-doubled == s.families-s.with_doubled)) continue;
            doubled += two;
            for (auto& g : family.genes) { g.family = families; g.ancestry = ancestry; w.genes.push_back(std::move(g)); }
            ++families;
        }
    }
    Random rng(seed);
    const size_t n = w.genes.size();
    for (size_t i = 0; i < n; ++i) {
        auto& g = w.genes[i];
        if (rng.unit() < s.fusions) for (int tries = 0; tries < 50; ++tries) {  // append an unrelated protein
            const auto& o = w.genes[rng.below(n)];
            if (o.species != g.species || o.ancestry == g.ancestry || o.seq.size() > 0.8*double(g.seq.size())) continue;
            g.seq.insert(g.seq.end(),o.seq.begin(),o.seq.end());
            break;
        }
        if (rng.unit() < s.fragments) {
            const size_t size = std::max<size_t>(30,size_t(double(g.seq.size())*rng.in(0.2,0.8)));
            if (size < g.seq.size()) {
                const auto at = ptrdiff_t(rng.unit() < 0.5 ? rng.below(2)*(g.seq.size()-size) : rng.below(g.seq.size()-size));
                g.seq = Sequence(g.seq.begin()+at,g.seq.begin()+at+ptrdiff_t(size));
            }
        }
    }
    for (int k = int(s.loners*double(n)); k--; ++families) {
        w.add(rng.below(species),"",random_sequence(rng,60+int(rng.below(250))));
        w.genes.back().family = families;
    }
    return w;
}
// Names that do not reveal the family.
Dataset name_and_sort(World& w, const Scenario& s) {
    uint64_t id = 0;
    for (auto& g : w.genes) g.name = "p"+std::to_string(10000000+id++*2654435761ULL%9999991);
    return make_dataset(w,uint32_t(s.species()));
}

// Twelve animals. The last three are a tunicate, a fly and a worm. All three evolve fast, and the
// fly and the worm separate from the others at the root.
Scenario animals(int families) {
    return {.tree={{12,0,.35},{12,0,.38},{13,0,.58},{13,0,.58},{15,0,.38},{16,0,.42},{17,0,.40},{18,0,.60},{18,0,.72},{20,0,1.9,1.6},{21,0,1.35,1.6},{21,0,1.9,1.6},
                   {14,.01,.35},{14,.03,.58},{15,.13,.38},{16,.14,.38},{17,.25,.36},{19,.47,.36},{19,.35,.55},{20,.64,1.7},{22,.94,1.2},{22,.94,1.3},{-1,1,1}},
            .doublings={{19,.80,.30},{19,.76,.30},{18,.55,.18}}, .divergence=1.35, .spread=.5, .duplicated=.30, .lost=.35, .uneven=.5, .faster={1.5,3},
            .paralogs=.45, .most=25, .oldest={1.05,2.5}, .fragments=.07, .fusions=.01, .loners=.05, .bursts=.05,
            .domains=.40, .domain_age={.4,2}, .repeats=4, .length=560, .length_spread=.75, .families=families};
}
// Four yeasts that share a whole-genome duplication, and two that split off before it. One copy
// of every pair evolves two to three times as fast.
Scenario yeasts(double paralogs) {
    return {.tree={{6,0,1.0},{6,0,1.15},{7,0,1.0},{8,0,1.1},{9,0,1.0},{9,0,1.05},{7,.60,1},{8,.70,1},{10,.80,1},{10,.86,1},{-1,1,1}},
            .doublings={{8,.88,.75,1}}, .divergence=.35, .spread=.4, .duplicated=.06, .lost=.22, .uneven=.5, .faster={2,3},
            .paralogs=paralogs, .most=6, .oldest={1.05,2.5}, .fragments=.01, .fusions=0, .loners=0, .bursts=0,
            .domains=.15, .domain_age={1,4}, .repeats=1, .length=400, .length_spread=.5, .families=400, .smallest=4, .species_needed=4, .with_doubled=240};
}
// A few families of twelve vertebrates, with most genes missing from the sample.
Scenario vertebrates(int families) {
    return {.tree={{12,0,.6},{12,0,.6},{13,0,1.},{13,0,1.},{15,0,.65},{16,0,.7},{17,0,.65},{18,0,.9},{20,0,1.0},{19,0,1.15},{19,0,1.1},{21,0,.8},
                   {14,.06,.6},{14,.05,1},{15,.2,.65},{16,.22,.65},{17,.37,.65},{18,.72,.65},{22,.8,.65},{20,.3,1.05},{21,.55,1.1},{22,.88,1},{-1,1,1}},
            .doublings={{20,.72,.15}}, .divergence=.52, .spread=.5, .duplicated=.12, .lost=.75, .uneven=.5, .faster={1.5,3},
            .paralogs=.6, .most=5, .oldest={1.1,2.2}, .fragments=.03, .fusions=0, .loners=0, .bursts=.03,
            .domains=.2, .domain_age={1,4}, .repeats=1, .length=400, .length_spread=.5, .families=families, .smallest=2};
}

// ---- accuracy and speed on simulated proteomes ----------------------------------------------
constexpr int kThreads = 16;
// Results of version 1 on the same sets: F1, F1 and recall of the families with 15 or more genes;
// recall and F1; mean precision and recall.
constexpr double kOldAnimals[] = {0.7382,0.7692,0.6661};
constexpr double kOldYeasts[][2] = {{0.6543,0.7881},{0.6334,0.7682}};  // few and many older paralogs
constexpr double kOldTiny[] = {0.7910,0.9206};

// Every true family of at least `smallest` genes counts with its gene pairs, divided by its size less one.
struct Score { double precision, recall, f1; int families = 0, exact = 0, split = 0; };
Score score(const World& w, const std::vector<uint32_t>& label, int smallest = 2) {
    std::map<int,std::map<uint32_t,double>> family;
    std::map<uint32_t,double> size;
    for (size_t i = 0; i < label.size(); ++i) { ++family[w.genes[i].family][label[i]]; ++size[label[i]]; }
    double right = 0, joined = 0, wanted = 0;
    Score s{};
    for (auto& [id,parts] : family) {
        double n = 0;
        for (auto [k,m] : parts) n += m;
        if (n < smallest) continue;
        for (auto [k,m] : parts) {
            right += m*(m-1)/2/(n-1);
            joined += (m*(m-1)/2+m*(size[k]-m))/(n-1);
        }
        wanted += n/2;
        ++s.families;
        s.split += parts.size() > 1;
        s.exact += parts.size() == 1 && size[parts.begin()->first] == n;
    }
    s.precision = right/joined;
    s.recall = right/wanted;
    s.f1 = 2*right/(joined+wanted);
    return s;
}
void print(const char* what, const Score& s) {
    std::printf("  %s: precision %.3f, recall %.3f, F1 %.4f, %d of %d families exact, %d split\n",what,s.precision,s.recall,s.f1,s.exact,s.families,s.split);
}

// Stages 2-5 one by one, so that a test can look at every result.
struct Stages {
    Context c;
    Calibration cal;
    Graph graph;
    Partition before, after;  // stage 5
    double elapsed;
    Stages(const Dataset& d, const std::vector<Aln>& hits) : c(d,hits,kThreads) {
        const double start = seconds();
        cal = calibrate(c);
        graph = build_graph(c,cal);
        before = after = resolve_groups(c,cal,graph);
        rescue(c,cal,graph,after);
        elapsed = seconds()-start;
    }
    std::vector<uint32_t> labels() const {
        std::vector<uint32_t> out;
        for (auto& p : c.ds.proteins) out.push_back(after.group[c.ds.rep_rank[p.rep_id]]);
        return out;
    }
};
// Lead of the root that separates these species from all others over the best other root.
double root_lead(const Calibration& cal, const std::set<uint32_t>& species) {
    const uint32_t edge = edge_between(cal.unrooted,species);
    double other = INFINITY;
    for (uint32_t v = 0; v < cal.roots.size(); ++v) if (v != edge) other = std::min(other,cal.roots[v].score);
    return edge == kNone ? -INFINITY : other-cal.roots[edge].score;
}

// The species root of further samples of all three kinds. Fly and worm evolve fast, and the sea
// squirt splits off shortly after the animal root.
void test_species_root() {
    const struct { const char* name; Scenario s; std::set<uint32_t> side; } kinds[] = {
        {"animals",animals(800),{10,11}}, {"yeasts",yeasts(0.25),{4,5}}, {"vertebrates",vertebrates(400),{8,9,10,11}}};
    for (auto& [name,s,side] : kinds) {
        int first = 0, possible = 0;
        const int sets = 6;
        for (int seed = 11; seed < 11+sets; ++seed) {
            auto w = simulate(s,uint64_t(seed));
            const auto d = name_and_sort(w,s);
            const auto hits = run_stage1_search(d,kThreads);
            const double lead = root_lead(calibrate(Context(d,hits,kThreads)),side);
            first += lead > 0;
            possible += lead > -kRootGap;
        }
        std::printf("  %s: the true root is best in %d of %d sets, and in the vote in %d\n",name,first,sets,possible);
        CHECK(possible == sets && first > sets/2);
    }
}

void test_animals() {
    const auto s = animals(800);
    auto w = simulate(s,1);
    const auto d = name_and_sort(w,s);
    const auto hits = run_stage1_search(d,kThreads);
    const Stages run(d,hits);
    const auto label = run.labels();
    const auto all = score(w,label), large = score(w,label,15);
    std::printf("  %zu proteins; version 1 had F1 %.4f, and %.4f with recall %.3f for the large families\n",d.proteins.size(),kOldAnimals[0],kOldAnimals[1],kOldAnimals[2]);
    print("all families",all);
    print("15 or more genes",large);
    CHECK(all.f1 > kOldAnimals[0]+0.07);
    CHECK(large.f1 > kOldAnimals[1]+0.09);
    CHECK(large.recall > kOldAnimals[2]+0.13);

    CHECK(root_lead(run.cal,{10,11}) > -kRootGap);  // the true root takes part in the vote

    // Stage 5 moves most leftovers to a group of their own family.
    std::map<uint32_t,std::map<int,int>> members;
    for (uint32_t r = 0; r < run.c.R; ++r) ++members[run.before.group[r]][w.genes[d.unique_reps[r]].family];
    int moved = 0, right = 0;
    for (uint32_t r = 0; r < run.c.R; ++r) if (run.after.group[r] != run.before.group[r]) {
        const auto& target = members[run.after.group[r]];
        const auto most = std::max_element(target.begin(),target.end(),[](auto& a, auto& b) { return a.second < b.second; });
        ++moved;
        right += most->first == w.genes[d.unique_reps[r]].family;
    }
    std::printf("  stage 5 moved %d proteins, %d of them to their own family\n",moved,right);
    CHECK(moved > 100 && right > 0.75*moved);

    for (int threads : {1,4}) {
        const auto other = infer_orthogroups(d,hits,threads);
        CHECK(other == infer_orthogroups(d,hits,kThreads));
    }
}

void test_yeasts(double old_paralogs, double recall, double precision, const double (&before)[2]) {
    const auto s = yeasts(old_paralogs);
    auto w = simulate(s,1);
    const auto d = name_and_sort(w,s);
    const auto hits = run_stage1_search(d,kThreads);
    const Stages run(d,hits);
    const auto label = run.labels();
    const auto all = score(w,label);
    std::printf("  %zu proteins; version 1 had recall %.3f and F1 %.4f\n",d.proteins.size(),before[0],before[1]);
    print("all families",all);
    CHECK(all.recall >= recall && all.precision >= precision);
    CHECK(root_lead(run.cal,{4,5}) > kRootGap);  // the only possible root

    // The learned rates must explain the ohnologs by duplications above the four yeasts, not by
    // older duplications and losses in the other two species.
    const auto& cal = run.cal;
    const uint32_t doubled_branch = cal.species.lca[0*11+3], other_branch = cal.species.lca[4*11+5];
    std::printf("  learned: duplication %.2f above the four yeasts, loss %.2f above the other two, older paralogs %.2f\n",
                cal.history.more[doubled_branch],cal.history.lost[other_branch],cal.history.old);
    CHECK(cal.history.more[doubled_branch] > 0.25 && cal.history.lost[other_branch] < 0.15);

    struct Family { std::set<uint32_t> groups; std::map<uint32_t,int> copies; };
    std::map<int,Family> family;
    std::map<uint32_t,std::map<int,std::set<int>>> group;  // families of every ancestry
    std::map<int,std::set<int>> related;
    for (auto& p : d.proteins) {
        const auto& g = w.genes[p.id];
        family[g.family].groups.insert(label[p.id]);
        ++family[g.family].copies[g.species];
        group[label[p.id]][g.ancestry].insert(g.family);
        related[g.ancestry].insert(g.family);
    }
    int doubled = 0, whole = 0, paralogs = 0, fused = 0;
    for (auto& [id,f] : family) if (std::any_of(f.copies.begin(),f.copies.end(),[](auto& x) { return x.second > 1; })) {
        ++doubled;
        whole += f.groups.size() == 1;
    }
    for (auto& [id,families] : related) paralogs += int(families.size())-1;
    for (auto& [id,ancestries] : group) for (auto& [a,families] : ancestries) fused += int(families.size())-1;
    std::printf("  %d of %d families with ohnologs stay whole, %d of %d older duplications are fused\n",whole,doubled,fused,paralogs);
    CHECK(doubled == s.with_doubled);
    CHECK(paralogs >= 25 && fused <= std::max(3.0,0.1*paralogs));
}
void test_yeast_ohnologs() {
    test_yeasts(0.1,0.95,0.97,kOldYeasts[0]);
    test_yeasts(0.4,0.78,0.97,kOldYeasts[1]);  // many older paralogs, so a fast copy often looks like one
}

void test_tiny_sets() {
    // Species distances of a large sample are the reference.
    const auto many = vertebrates(1500);
    auto w = simulate(many,99);
    const auto d = name_and_sort(w,many);
    const Stages reference(d,run_stage1_search(d,kThreads));
    const auto s = vertebrates(35);
    double precision = 0, recall = 0, squares = 0, lowest = INFINITY, highest = 0;
    size_t proteins = 0;
    const int sets = 24;
    for (int seed = 1; seed <= sets; ++seed) {
        auto small = simulate(s,uint64_t(seed));
        const auto data = name_and_sort(small,s);
        const Stages run(data,run_stage1_search(data,kThreads));
        const auto all = score(small,run.labels());
        proteins += data.proteins.size();
        precision += all.precision/sets;
        recall += all.recall/sets;
        const double scale = run.cal.D_root/reference.cal.D_root;
        lowest = std::min(lowest,scale);
        highest = std::max(highest,scale);
        for (uint32_t a = 0; a < 12; ++a) for (uint32_t b = 0; b < a; ++b)
            squares += std::pow(std::log(run.cal.D[a*12+b]/reference.cal.D[a*12+b]/scale),2)/(66*sets);
    }
    std::printf("  %d sets of %zu proteins on average; version 1 had precision %.3f and recall %.3f\n",sets,proteins/sets,kOldTiny[0],kOldTiny[1]);
    std::printf("  precision %.3f, recall %.3f\n",precision,recall);
    std::printf("  distance across the root: %.2f to %.2f times that of %zu proteins; other distances differ by %.0f%%\n",lowest,highest,d.proteins.size(),100*std::sqrt(squares));
    CHECK(precision > kOldTiny[0]+0.03 && recall > 0.90);
    CHECK(lowest > 0.6 && highest < 1.7);
    CHECK(std::sqrt(squares) < 0.25);
}

// About 240,000 proteins with common domains, plus families that expanded to about a thousand genes.
void test_speed() {
    const auto s = animals(13000);
    auto w = simulate(s,1);
    auto huge = animals(3);
    huge.duplicated = 4.5;
    huge.lost = huge.uneven = huge.paralogs = huge.loners = 0;
    huge.smallest = 700;
    auto more = simulate(huge,2);
    for (auto& g : more.genes) { g.family += 1000000; g.ancestry += 1000000; w.genes.push_back(std::move(g)); }
    const auto d = name_and_sort(w,s);
    double clock = seconds();
    const auto hits = run_stage1_search(d,kThreads);
    const double search = seconds()-clock;
    const Stages run(d,hits);
    size_t hub = 0;
    for (uint32_t r = 0; r < run.c.R; ++r) hub = std::max(hub,run.c.hits(r).size());
    std::map<uint32_t,int> unit;
    for (auto u : run.before.unit) ++unit[u];
    int largest = 0;
    for (auto [u,n] : unit) largest = std::max(largest,n);
    std::printf("  %zu proteins, %zu alignments (%.1f s); most alignments of one protein %zu, largest gene tree %d leaves\n",d.proteins.size(),hits.size(),search,hub,largest);
    std::printf("  stages 2-5: %.1f s\n",run.elapsed);
    print("all families",score(w,run.labels()));
    CHECK(d.proteins.size() > 200000 && hub >= 1000 && largest >= 500);
    CHECK(run.elapsed < 25);
}
}

int main(int argc, char** argv) {
    const std::pair<const char*,void(*)()> tests[] = {
        {"neighbor joining",test_neighbor_joining}, {"copy numbers",test_copy_numbers}, {"cuts",test_cuts},
        {"linkage",test_linkage}, {"profile alignment",test_profile_alignment}, {"species distances",test_species_distances},
        {"young clades",test_young_clades}, {"flow",test_flow}, {"bridges",test_bridges}, {"duplications",test_duplications},
        {"rescue",test_rescue}, {"rescue evidence",test_rescue_evidence}, {"partition",test_partition}, {"species root",test_species_root},
        {"animals",test_animals}, {"yeasts",test_yeast_ohnologs},
        {"tiny sets",test_tiny_sets}, {"speed",test_speed}};
    for (auto [name,run] : tests) if (argc < 2 || std::strstr(name,argv[1])) {
        std::printf("%s\n",name);
        std::fflush(stdout);
        run();
        std::fflush(stdout);
    }
    std::printf("%d checks, %d failed\n",checks,failures);
    return failures > 0;
}
