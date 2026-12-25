// Self-contained checks of stages 2-5. The stage 1 kernels are replaced by the small reference
// implementations below, so this file links only against calibrate, graph, tree_dp and rescue.
#include "stages25.hpp"
#include <bit>
#include <cstdio>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <tuple>

namespace orthocrest {
const int8_t BLOSUM62[21][21] = {
    { 4,-1,-2,-2, 0,-1,-1, 0,-2,-1,-1,-1,-1,-2,-1, 1, 0,-3,-2, 0,-1}, {-1, 5, 0,-2,-3, 1, 0,-2, 0,-3,-2, 2,-1,-3,-2,-1,-1,-3,-2,-3,-1},
    {-2, 0, 6, 1,-3, 0, 0, 0, 1,-3,-3, 0,-2,-3,-2, 1, 0,-4,-2,-3,-1}, {-2,-2, 1, 6,-3, 0, 2,-1,-1,-3,-4,-1,-3,-3,-1, 0,-1,-4,-3,-3,-1},
    { 0,-3,-3,-3, 9,-3,-4,-3,-3,-1,-1,-3,-1,-2,-3,-1,-1,-2,-2,-1,-1}, {-1, 1, 0, 0,-3, 5, 2,-2, 0,-3,-2, 1, 0,-3,-1, 0,-1,-2,-1,-2,-1},
    {-1, 0, 0, 2,-4, 2, 5,-2, 0,-3,-3, 1,-2,-3,-1, 0,-1,-3,-2,-2,-1}, { 0,-2, 0,-1,-3,-2,-2, 6,-2,-4,-4,-2,-3,-3,-2, 0,-2,-2,-3,-3,-1},
    {-2, 0, 1,-1,-3, 0, 0,-2, 8,-3,-3,-1,-2,-1,-2,-1,-2,-2, 2,-3,-1}, {-1,-3,-3,-3,-1,-3,-3,-4,-3, 4, 2,-3, 1, 0,-3,-2,-1,-3,-1, 3,-1},
    {-1,-2,-3,-4,-1,-2,-3,-4,-3, 2, 4,-2, 2, 0,-3,-2,-1,-2,-1, 1,-1}, {-1, 2, 0,-1,-3, 1, 1,-2,-1,-3,-2, 5,-1,-3,-1, 0,-1,-3,-2,-2,-1},
    {-1,-1,-2,-3,-1, 0,-2,-3,-2, 1, 2,-1, 5, 0,-2,-1,-1,-1,-1, 1,-1}, {-2,-3,-3,-3,-2,-3,-3,-3,-1, 0, 0,-3, 0, 6,-4,-2,-2, 1, 3,-1,-1},
    {-1,-2,-2,-1,-3,-1,-1,-2,-2,-3,-3,-1,-2,-4, 7,-1,-1,-4,-3,-2,-1}, { 1,-1, 1, 0,-1, 0, 0, 0,-1,-2,-2, 0,-1,-2,-1, 4, 1,-3,-2,-2,-1},
    { 0,-1, 0,-1,-1,-1,-1,-2,-2,-1,-1,-1,-1,-2,-1, 1, 5,-2,-2, 0,-1}, {-3,-3,-4,-4,-2,-2,-3,-2,-2,-3,-2,-3,-1, 1,-4,-3,-2,11, 2,-3,-1},
    {-2,-2,-2,-3,-2,-1,-2,-3, 2,-1,-1,-2,-1, 3,-3,-2,-2, 2, 7,-1,-1}, { 0,-3,-3,-3,-1,-2,-2,-3,-3, 3, 1,-2, 1,-1,-2,-2, 0,-3,-1, 4,-1},
    {-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1}};
const double AA_BG_FREQ[20] = {.07805,.05129,.04487,.05364,.01925,.04264,.06295,.07377,.02199,.05142,
                               .09019,.05744,.02243,.03856,.05203,.07120,.05841,.01330,.03216,.06441};

float compute_evalue(int32_t score, uint32_t m, uint64_t db) { return float(.041*m*double(db)*std::exp(-.267*score)); }
float compute_aln_distance(int32_t s, int32_t sx, int32_t sy, uint32_t len) {
    double base = -.52*len, top = .5*(double(sx)+sy)-base;
    return float(-std::log(std::clamp(top > 0 ? (s-base)/top : 1e-4,1e-4,1.0)));
}
uint64_t compute_footprint_mask(uint32_t beg, uint32_t end, uint32_t n) {
    uint64_t mask = 0;
    for (uint64_t b = 0; b < 64; ++b) if (b*n < 64ULL*end && (b+1)*n > 64ULL*beg) mask |= 1ULL<<b;
    return mask;
}

// Textbook local alignment with affine gaps and an explicit traceback.
template<class Score>
AlignDetail local_align(int m, int n, Score sub) {
    struct Cell { int h = 0, e = -1000000, f = -1000000; };
    std::vector<Cell> t(size_t(m+1)*(n+1));
    auto at = [&](int i, int j) -> Cell& { return t[size_t(i)*(n+1)+j]; };
    int best = 0, i = 0, j = 0;
    for (int a = 1; a <= m; ++a) for (int b = 1; b <= n; ++b) {
        Cell& c = at(a,b);
        c.e = std::max(at(a,b-1).h-12,at(a,b-1).e-1);
        c.f = std::max(at(a-1,b).h-12,at(a-1,b).f-1);
        c.h = std::max({0,at(a-1,b-1).h+sub(a-1,b-1),c.e,c.f});
        if (c.h > best) { best = c.h; i = a; j = b; }
    }
    AlignDetail out;
    out.score = out.raw_score = best;
    out.xe = i;
    out.ye = j;
    for (int state = 0; state || at(i,j).h > 0;) {
        if (state == 1) { state = at(i,j).e == at(i,j-1).e-1; --j; }
        else if (state == 2) { state = at(i,j).f == at(i-1,j).f-1 ? 2 : 0; --i; }
        else if (at(i,j).h == at(i-1,j-1).h+sub(i-1,j-1)) {
            --i, --j;
            out.trace.push_back({i,j});
            out.mask_x |= compute_footprint_mask(i,i+1,m);
            out.mask_y |= compute_footprint_mask(j,j+1,n);
        } else state = at(i,j).h == at(i,j).e ? 1 : 2;
    }
    out.xb = i;
    out.yb = j;
    out.aligned_len = out.trace.size();
    std::reverse(out.trace.begin(),out.trace.end());
    return out;
}
AlignDetail align_pair_exact(const Dataset& d, uint32_t x, uint32_t y, bool, bool) {
    auto a = &d.seq_pool[d.proteins[x].offset], b = &d.seq_pool[d.proteins[y].offset];
    auto out = local_align(d.proteins[x].length,d.proteins[y].length,[&](int i, int j) { return int(BLOSUM62[a[i]][b[j]]); });
    for (auto [i,j] : out.trace) out.identical += a[i] == b[j];
    return out;
}
ProfileHit align_seq_to_profile(const Dataset& d, uint32_t pid, const Profile& p, uint64_t db, bool) {
    auto a = &d.seq_pool[d.proteins[pid].offset];
    auto r = local_align(d.proteins[pid].length,p.length,[&](int i, int j) { return int(p.scores[j*AA_ALPHABET+a[i]]); });
    ProfileHit hit{r.score,compute_evalue(r.score,p.length,db),r.xb,r.xe,r.yb,r.ye,r.aligned_len,r.mask_x,
                   std::vector<int32_t>(p.length,-1)};
    for (auto [i,j] : r.trace) hit.prof_to_seq[j] = i;
    return hit;
}
}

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
    uint32_t below(uint32_t n) { return uint32_t(engine()%n); }
};

// ---- simulated proteomes ------------------------------------------------------------------
using Sequence = std::vector<uint8_t>;
uint8_t draw(Random& rng, const uint8_t* parent) {  // residue given the parent residue, or background
    std::array<double,20> p;
    double total = 0;
    for (int a = 0; a < 20; ++a) total += p[a] = AA_BG_FREQ[a]*(parent ? std::exp(.3176*BLOSUM62[*parent][a]) : 1);
    double u = rng.unit()*total;
    int a = 0;
    while (a < 19 && (u -= p[a]) > 0) ++a;
    return uint8_t(a);
}
Sequence random_sequence(Random& rng, int n) {
    Sequence s(n);
    for (auto& a : s) a = draw(rng,nullptr);
    return s;
}
Sequence evolve(Random& rng, Sequence s, double time) {
    for (auto& a : s) for (double t = -std::log(1-rng.unit()); t < time; t -= std::log(1-rng.unit())) a = draw(rng,&a);
    return s;
}

struct Named { uint32_t species; std::string name; Sequence seq; };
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

Dataset make_dataset(World w, uint32_t species) {
    std::stable_sort(w.genes.begin(),w.genes.end(),[](auto& a, auto& b) { return std::tie(a.species,a.name) < std::tie(b.species,b.name); });
    Dataset d;
    std::map<std::pair<uint32_t,Sequence>,uint32_t> seen;
    d.species_residues.assign(species,0);
    d.species_offsets.assign(species+1,0);
    for (uint32_t s = 0; s < species; ++s) d.species_names.push_back("s"+std::to_string(s)+".faa");
    for (auto& g : w.genes) {
        Protein p;
        p.id = d.proteins.size();
        p.species = uint16_t(g.species);
        p.name = g.name;
        p.length = g.seq.size();
        p.offset = d.seq_pool.size();
        p.rep_id = seen.emplace(std::pair{g.species,g.seq},p.id).first->second;
        d.rep_rank.push_back(p.rep_id == p.id ? uint32_t(d.unique_reps.size()) : UINT32_MAX);
        if (p.rep_id == p.id) d.unique_reps.push_back(p.id);
        d.seq_pool.insert(d.seq_pool.end(),g.seq.begin(),g.seq.end());
        d.seq_pool.resize(d.seq_pool.size()+SEQ_PAD);
        d.species_residues[g.species] += p.length;
        d.total_residues += p.length;
        ++d.species_offsets[g.species+1];
        d.proteins.push_back(p);
    }
    std::partial_sum(d.species_offsets.begin(),d.species_offsets.end(),d.species_offsets.begin());
    d.mask_pool.assign(d.seq_pool.size(),0);
    return d;
}

std::vector<Aln> search_all(const Dataset& d) {
    std::vector<std::vector<Aln>> rows(d.unique_reps.size());
    #pragma omp parallel for schedule(dynamic)
    for (size_t i = 0; i < d.unique_reps.size(); ++i) for (size_t j = i+1; j < d.unique_reps.size(); ++j) {
        const auto &x = d.proteins[d.unique_reps[i]], &y = d.proteins[d.unique_reps[j]];
        auto r = align_pair_exact(d,x.id,y.id,true,true);
        float e = std::max(compute_evalue(r.score,x.length,d.species_residues[y.species]),
                           compute_evalue(r.score,y.length,d.species_residues[x.species]));
        if (e > 10) continue;
        int self_x = 0, self_y = 0;
        for (auto k = r.xb; k < r.xe; ++k) self_x += BLOSUM62[d.seq_pool[x.offset+k]][d.seq_pool[x.offset+k]];
        for (auto k = r.yb; k < r.ye; ++k) self_y += BLOSUM62[d.seq_pool[y.offset+k]][d.seq_pool[y.offset+k]];
        rows[i].push_back({x.id,y.id,r.score,r.raw_score,e,compute_aln_distance(r.raw_score,self_x,self_y,r.aligned_len),
                           uint16_t(r.xb),uint16_t(r.xe),uint16_t(r.yb),uint16_t(r.ye),uint16_t(r.aligned_len),
                           uint16_t(r.identical),r.mask_x,r.mask_y});
    }
    std::vector<Aln> all;
    for (auto& r : rows) all.insert(all.end(),r.begin(),r.end());
    return all;
}

using Names = std::set<std::set<std::string>>;
Names named_groups(const Dataset& d, const std::vector<uint32_t>& label, const std::string& prefix = "") {
    std::map<uint32_t,std::set<std::string>> groups;
    for (auto& p : d.proteins) if (p.name.starts_with(prefix)) groups[label[p.id]].insert(p.name);
    Names out;
    for (auto& [k,members] : groups) out.insert(members);
    return out;
}

// ---- trees --------------------------------------------------------------------------------
// Join random pairs of the given subtrees until one is left.
uint32_t join_randomly(Tree& t, Random& rng, std::vector<uint32_t> nodes) {
    while (nodes.size() > 1) {
        std::swap(nodes[rng.below(nodes.size())],nodes.back());
        uint32_t a = nodes.back();
        nodes.pop_back();
        uint32_t& b = nodes[rng.below(nodes.size())];
        t.kid.push_back({a,b});
        b = t.n+uint32_t(t.kid.size())-1;
    }
    return nodes[0];
}
Tree random_tree(Random& rng, uint32_t n) {
    Tree t;
    t.n = n;
    std::vector<uint32_t> leaves(n);
    std::iota(leaves.begin(),leaves.end(),0u);
    join_randomly(t,rng,leaves);
    for (uint32_t v = 0; v < 2*n-1; ++v) {
        t.len.push_back(rng.in(0.01,1));
        t.err.push_back(rng.in(0.01,0.5));
    }
    if (n > 1) t.err[t.kid.back()[0]] = t.err[t.kid.back()[1]];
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

// Independent evaluation of the root-and-cut objective: every root edge, every subset of cut
// edges, all heights and species sets recomputed from the leaves by definition.
struct Exhaustive {
    const GeneTree& g;
    const Calibration& cal;
    const std::vector<double>& d;
    uint32_t n;
    struct Node { uint32_t leaves = 0; int l = -1, r = -1; double err = 1, fixed = 0, clock = 0; };
    std::vector<Node> node;  // rooted tree, children before parents, root is the final entry
    std::vector<std::vector<std::pair<uint32_t,uint32_t>>> adjacent;  // unrooted: neighbor, edge owner

    double mean(uint32_t a, uint32_t b) const {
        double sum = 0;
        for (uint32_t i = 0; i < n; ++i) for (uint32_t j = 0; j < n; ++j) if ((a>>i&1) && (b>>j&1)) sum += d[i*n+j];
        return sum/(std::popcount(a)*std::popcount(b));
    }
    double median_rate(uint32_t set) const {
        std::vector<double> v;
        for (uint32_t i = 0; i < n; ++i) if (set>>i&1) v.push_back(g.rate[i]);
        std::sort(v.begin(),v.end());
        return (v[(v.size()-1)/2]+v[v.size()/2])/2;
    }
    double proteins(uint32_t set) const {
        double sum = 0;
        for (uint32_t i = 0; i < n; ++i) if (set>>i&1) sum += g.size[i];
        return sum;
    }
    // Set the costs of a node whose two parts reach the heights left and right.
    void weigh(Node& x, double left, double right) const {
        uint32_t a = node[x.l].leaves, b = node[x.r].leaves;
        double low = std::max(0.0,std::min(left,right));
        double age = cal.log_odds(2*low,std::min(median_rate(a),median_rate(b)),g.columns);
        x.fixed = std::min(1.5,std::max(-1.5,age))+join_threshold(proteins(a),proteins(b));
        left = std::max(left,0.02);
        right = std::max(right,0.02);
        x.clock = std::pow(std::log(left/right),2)/2/cal.age_variance(left+right,g.columns);
    }
    // Does a species of root sides `sides` occur among both leaf sets?
    bool share_species(uint32_t a, uint32_t b, int sides) const {
        for (uint32_t i = 0; i < n; ++i) for (uint32_t j = 0; j < n; ++j)
            if ((a>>i&1) && (b>>j&1) && g.species[i] == g.species[j] && (cal.side[g.species[i]]&sides)) return true;
        return false;
    }
    double depth(uint32_t v, uint32_t from) const {  // mean height of v above the leaves away from `from`
        if (v < n) return 0;
        uint32_t part[2]{}, outside = side(from,v);
        int k = 0;
        for (auto [u,edge] : adjacent[v]) if (u != from) part[k++] = side(u,v);
        double ab = mean(part[0],part[1]), ao = mean(part[0],outside), bo = mean(part[1],outside);
        double na = std::popcount(part[0]), nb = std::popcount(part[1]);
        return (na*(ab+ao-bo)/2+nb*(ab+bo-ao)/2)/(na+nb);
    }
    uint32_t side(uint32_t v, uint32_t from) const {  // leaves reached from v without crossing to `from`
        if (v < n) return 1u<<v;
        uint32_t set = 0;
        for (auto [u,edge] : adjacent[v]) if (u != from) set |= side(u,v);
        return set;
    }
    int hang(uint32_t v, uint32_t from, uint32_t edge) {
        Node x;
        x.leaves = side(v,from);
        x.err = g.tree.err[edge];
        if (v >= n) {
            int part[2]{}, k = 0;
            for (auto [u,e] : adjacent[v]) if (u != from) part[k++] = hang(u,v,e);
            x.l = part[0];
            x.r = part[1];
            uint32_t a = node[x.l].leaves, b = node[x.r].leaves, o = ((1u<<n)-1)&~x.leaves;
            weigh(x,(mean(a,b)+mean(a,o)-mean(b,o))/2,(mean(a,b)+mean(b,o)-mean(a,o))/2);
        }
        node.push_back(x);
        return int(node.size())-1;
    }
    double cost_of(uint32_t cuts, std::vector<uint32_t>& group) const {
        double cost = 0;
        std::vector<int> state(node.size());
        std::vector<uint32_t> open(node.size());  // leaves of the group that reaches each node
        group.clear();
        for (size_t v = 0; v < node.size(); ++v) {
            const auto& x = node[v];
            const bool root = v+1 == node.size(), cut = root || (cuts>>v&1);
            cost += x.clock;
            if (x.l < 0) {
                state[v] = cal.side[g.species[std::countr_zero(x.leaves)]];
                open[v] = x.leaves;
            } else if (state[x.l] && state[x.r]) {
                int a = state[x.l], b = state[x.r];
                double err = 1;
                if (a == 3) err *= node[x.l].err;
                if (b == 3) err *= node[x.r].err;
                bool shared = share_species(node[x.l].leaves,node[x.r].leaves,a&b);
                cost += x.fixed+side_log_ratio(a,b,shared,cal.q,err);
                state[v] = a|b;
                open[v] = open[x.l]|open[x.r];
            } else if (state[x.l] || state[x.r]) {
                state[v] = state[x.l]|state[x.r];
                open[v] = open[x.l]|open[x.r];
                if (!cut) cost -= std::log(0.1*x.err);
            }
            if (cut && state[v]) {
                group.push_back(open[v]);
                state[v] = 0;
                open[v] = 0;
            }
        }
        std::sort(group.begin(),group.end());
        return cost;
    }
    // Smallest cost and all partitions that reach it.
    std::pair<double,std::set<std::vector<uint32_t>>> solve() {
        const Tree& t = g.tree;
        adjacent.assign(2*n-1,{});
        auto parent = t.parents();
        const uint32_t top = t.root();
        for (uint32_t v = 0; v < top; ++v) if (parent[v] != top) {
            adjacent[v].push_back({parent[v],v});
            adjacent[parent[v]].push_back({v,v});
        }
        auto [p,q] = t.kid.back();
        adjacent[p].push_back({q,p});
        adjacent[q].push_back({p,p});
        double best = std::numeric_limits<double>::infinity();
        std::set<std::vector<uint32_t>> winners;
        std::vector<uint32_t> group;
        for (uint32_t v = 0; v < top; ++v) for (auto [u,edge] : adjacent[v]) if (edge == v) {
            node.clear();
            Node root;
            root.l = hang(v,u,edge);
            root.r = hang(u,v,edge);
            uint32_t a = node[root.l].leaves, b = node[root.r].leaves;
            double span = mean(a,b), low = std::max(0.0,depth(v,u)), high = span-std::max(0.0,depth(u,v));
            double h = low <= high ? std::clamp(span/2,low,high) : std::clamp((low+high)/2,0.0,span);
            weigh(root,h,span-h);
            node.push_back(root);
            for (uint32_t cuts = 0; cuts < 1u<<(2*n-2); ++cuts) {
                double cost = cost_of(cuts,group);
                if (cost < best-1e-9) winners.clear();
                if (cost < best+1e-9) winners.insert(group);
                best = std::min(best,cost);
            }
        }
        return {best,winners};
    }
};

Calibration two_sided(uint32_t species) {
    Calibration cal;
    cal.S = species;
    for (uint32_t s = 0; s < species; ++s) cal.side.push_back(s < species/2 ? 1 : 2);
    return cal;
}

void test_tree_search() {
    Random rng(2);
    auto cal = two_sided(4);
    int trials = 0, split = 0, joined = 0, odd = 0;
    double worst = 0;
    for (uint32_t n = 2; n <= 8; ++n) for (int trial = 0; trial < (n == 8 ? 12 : 40); ++trial, ++trials) {
        GeneTree g;
        g.tree = random_tree(rng,n);
        for (auto& l : g.tree.len) l *= 0.6;
        auto d = path_lengths(g.tree);
        for (uint32_t i = 0; i < n; ++i) for (uint32_t j = 0; j < i; ++j) d[i*n+j] = d[j*n+i] *= rng.in(0.7,1.3);
        g.geo = measure(g.tree,d);
        g.columns = 300;
        for (uint32_t i = 0; i < n; ++i) {
            g.species.push_back(rng.below(4));
            g.rate.push_back(rng.in(0.6,1.8));
            g.size.push_back(1+rng.below(4));
        }
        auto cut = cut_tree(g,cal);
        auto [best,winners] = Exhaustive{g,cal,d,n,{},{}}.solve();
        raise(worst,std::abs(best-cut.cost));
        std::map<uint32_t,uint32_t> sets;
        for (uint32_t i = 0; i < n; ++i) sets[cut.group[i]] |= 1u<<i;
        CHECK(sets.rbegin()->first+1 == sets.size());  // group numbers have no gaps
        std::vector<uint32_t> group;
        for (auto [k,set] : sets) group.push_back(set);
        std::sort(group.begin(),group.end());
        CHECK(winners.contains(group));
        (group.size() == 1 ? joined : group.size() == n ? split : odd) += 1;
    }
    std::printf("  %d trees: largest cost gap %.2g; %d one group, %d fully split, %d mixed\n",trials,worst,joined,split,odd);
    CHECK(worst < 1e-9);
    CHECK(odd > trials/4);
}

void test_color_changes() {
    Random rng(3);
    for (int trial = 0; trial < 300; ++trial) {
        const uint32_t k = 1+rng.below(7);
        std::vector<std::array<uint32_t,2>> width(k);
        Tree t;
        std::vector<uint8_t> color;
        for (auto& w : width) for (int s = 0; s < 2; ++s) {
            w[s] = 1+rng.below(5);
            color.insert(color.end(),w[s],uint8_t(s+1));
        }
        t.n = color.size();
        std::vector<uint32_t> lineages;
        uint32_t leaf = 0;
        for (auto& w : width) {
            std::vector<uint32_t> halves;
            for (auto count : w) {
                std::vector<uint32_t> leaves(count);
                std::iota(leaves.begin(),leaves.end(),leaf);
                leaf += count;
                halves.push_back(join_randomly(t,rng,leaves));
            }
            lineages.push_back(join_randomly(t,rng,halves));
        }
        join_randomly(t,rng,lineages);
        CHECK(color_changes(t,color) == k);
        for (uint32_t v = 0; v < 2*t.n-1; ++v) t.len.push_back(rng.in(0.1,1));
        CHECK(color_changes(join_neighbors(t.n,path_lengths(t)),color) == k);  // other arbitrary root
    }
}

void test_formulas() {
    Calibration cal;
    CHECK(std::abs(cal.log_odds(std::sqrt(1.5),1,300)) < 1e-9);
    CHECK(cal.log_odds(0.9,1,300) < 0 && cal.log_odds(1.6,1,300) > 0);
    const double sim = std::exp(-2.0), var = 0.04+(1-sim)/(sim*300*4);
    CHECK(std::abs(cal.log_odds(2,1,300)-std::pow(std::log(2.0),2)/(2*var)) < 1e-9);
    CHECK(std::abs(std::exp(join_threshold(4,9))-0.895/1.105*12*(1.0/3+1.0/8)) < 1e-9);
    CHECK(std::abs(std::exp(join_threshold(1,1))-0.895/1.105) < 1e-9);
    double before = 0;  // patterns of two independent pre-root lineages form a distribution
    for (int a = 1; a <= 3; ++a) for (int b = a; b <= 3; ++b) for (bool shared : {false,true}) {
        double later = a == 3 || b == 3 ? std::sqrt(0.2) : a == b ? 0.25 : 0.5;
        if (a&b) later *= shared ? 0.1 : 0.9;
        else if (shared) continue;
        before += later*std::exp(side_log_ratio(a,b,shared,0.15,0.2));
    }
    CHECK(std::abs(before-1) < 1e-9);
    CHECK(side_log_ratio(3,3,true,0.15,0.01) > side_log_ratio(3,3,true,0.15,0.5));
    CHECK(side_log_ratio(1,2,false,0.15,1) < 0 && side_log_ratio(3,3,true,0.15,0.5) > 0);
    CHECK(std::abs(side_log_ratio(1,1,true,0.15,1)-side_log_ratio(1,1,false,0.15,1)-2*std::log(9)) < 1e-9);
}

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
    auto d = make_dataset(w,6);
    auto hits = search_all(d);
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
    auto d = make_dataset(w,6);
    CHECK(named_groups(d,infer_orthogroups(d,search_all(d),4),"dom_") == Names({{"dom_A","dom_AB"},{"dom_B"}}));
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
    auto d = make_dataset(w,6);
    auto label = infer_orthogroups(d,search_all(d),4);
    auto old = named_groups(d,label,"old_");
    CHECK(old.size() == 2);
    CHECK(old.contains(*named_groups(d,std::vector<uint32_t>(d.proteins.size()),"old_x").begin()));
    CHECK(old.contains(*named_groups(d,std::vector<uint32_t>(d.proteins.size()),"old_y").begin()));
    auto recent = named_groups(d,label,"wgd_");
    CHECK(recent.size() == 1 && recent.begin()->size() == 9);
    CHECK(named_groups(d,label,"bg").size() == 20);
}

// Stage 5 alone: hand it a partition in which chosen proteins were left over.
void test_rescue() {
    Random rng(7);
    World w;
    add_background(w,rng,12);
    auto root = random_sequence(rng,260);
    add_family(w,rng,"dup_",root,0.4,true);  // copies a and b in species 0-2, one copy in 3-5
    auto old = evolve(rng,root,1.6);
    w.add(1,"old_1",evolve(rng,old,0.4));
    w.add(4,"orphan",random_sequence(rng,200));
    auto d = make_dataset(w,6);
    auto hits = search_all(d);
    Context c(d,hits,4);
    auto cal = calibrate(c);
    auto rank = [&](const std::string& name) {
        for (uint32_t r = 0; r < c.R; ++r) if (c.protein(r).name == name) return r;
        std::abort();
    };
    // Groups follow the name prefix; leftovers are alone and come from the given tree.
    auto run = [&](const std::vector<std::string>& leftovers, bool same_tree) {
        s25::Partition part;
        std::map<std::string,uint32_t> id;
        for (uint32_t r = 0; r < c.R; ++r) {
            const auto& name = c.protein(r).name;
            uint32_t k = id.emplace(name.substr(0,name.starts_with("dup") ? 3 : 5),id.size()).first->second;
            part.group.push_back(k);
            part.unit.push_back(k);
        }
        for (auto& name : leftovers) {
            part.group[rank(name)] = id.size();
            if (!same_tree) part.unit[rank(name)] = id.size();
            id.emplace("leftover "+name,id.size());
        }
        rescue(c,cal,part);
        return part.group;
    };
    auto together = [&](const std::vector<uint32_t>& group, const char* a, const char* b) { return group[rank(a)] == group[rank(b)]; };
    for (bool same_tree : {false,true}) {
        auto group = run({"dup_a_s0","dup__s5","bg103_s4"},same_tree);
        CHECK(together(group,"dup__s5","dup__s4"));           // its species is missing in the group
        CHECK(together(group,"bg103_s4","bg103_s1"));
        // A young paralog is present: accepted unless a gene tree already separated the two.
        CHECK(together(group,"dup_a_s0","dup_b_s0") == !same_tree);
        CHECK(!together(group,"orphan","bg103_s4") && !together(group,"orphan","dup__s4"));
        CHECK(!together(group,"old_1","dup__s4"));            // a paralog from before the root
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
    auto d = make_dataset(w,6);
    auto hits = search_all(d);
    auto label = infer_orthogroups(d,hits,1);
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
        auto small = make_dataset(few,species);
        auto found = search_all(small);
        auto groups = infer_orthogroups(small,found,4);
        CHECK(groups.size() == small.proteins.size() && infer_orthogroups(small,found,1) == groups);
        if (species > 1) CHECK(named_groups(small,groups,"bg").size() == 15);
        CHECK(infer_orthogroups(small,{},4).size() == small.proteins.size());
    }
}
}

int main() {
    const std::pair<const char*,void(*)()> tests[] = {
        {"neighbor joining recovers additive trees",test_neighbor_joining},
        {"root-and-cut search equals exhaustive enumeration",test_tree_search},
        {"color changes count loss-free lineages",test_color_changes},
        {"closed-form scores",test_formulas},
        {"unknown species distances follow the shortest path",test_species_distances},
        {"leaf clades equal plain average linkage",test_young_clades},
        {"flow clustering handles hubs",test_flow},
        {"bridge test separates A - AB - B",test_bridges},
        {"old duplicates split, post-root duplicates stay",test_duplications},
        {"rescue attaches leftovers to frozen groups",test_rescue},
        {"partition is complete and thread-independent",test_partition}};
    for (auto [name,run] : tests) {
        int before = failures;
        std::printf("%s\n",name);
        run();
        std::printf("  %s\n",failures == before ? "ok" : "FAILED");
    }
    std::printf("%d checks, %d failures\n",checks,failures);
    return failures != 0;
}
