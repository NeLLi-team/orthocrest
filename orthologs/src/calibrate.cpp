// Stage 2: score calibration, species tree and relative evolutionary age.
#include "stages25.hpp"
#include <bit>
#include <chrono>
#include <cstdio>
#include <limits>
#include <omp.h>
#include <stdexcept>

namespace orthocrest::s25 {
namespace {
constexpr double kInf = std::numeric_limits<double>::infinity();

// Distances level off with time, because fast sites change again and again. If the rates of the
// sites follow a gamma distribution, a path of length t shows the distance kShape ln(1+t/kShape).
constexpr double kShape = 1.2;
double straighten(double d) { return kShape*std::expm1(d/kShape); }
double saturate(double t) { return kShape*std::log1p(t/kShape); }

struct Line { double a = 0, b = 1; };
using Points = std::vector<std::array<double,2>>;

// Huber regression by iteratively reweighted least squares. Few points keep slope 1.
Line fit_line(const Points& pts) {
    Line f;
    std::vector<double> r;
    for (auto [x,y] : pts) r.push_back(y-x);
    f.a = quantile(r,0.5);
    if (pts.size() < 8) return f;
    for (int round = 0; round < 30; ++round) {
        r.clear();
        for (auto [x,y] : pts) r.push_back(std::abs(y-f.a-f.b*x));
        double knee = 1.345*1.4826*std::max(1e-6,quantile(r,0.5));
        double w = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
        for (auto [x,y] : pts) {
            double res = std::abs(y-f.a-f.b*x), u = res > knee ? knee/res : 1;
            w += u;
            sx += u*x;
            sy += u*y;
            sxx += u*x*x;
            sxy += u*x*y;
        }
        double spread = sxx-sx*sx/w;
        Line g;
        if (spread > 1e-6*w) g.b = std::clamp((sxy-sx*sy/w)/spread,0.5,1.5);
        g.a = (sy-g.b*sx)/w;
        double change = std::abs(g.a-f.a)+std::abs(g.b-f.b);
        f = g;
        if (change < 1e-9) break;
    }
    return f;
}

// Fit ln d = clique rate + species-pair distance by alternating medians. Returns the distance per
// species pair, or infinity for pairs in fewer than 3 cliques.
std::vector<double> median_polish(const Context& c, const Calibration& cal, std::span<const std::vector<uint32_t>> cliques) {
    struct Cell { uint32_t row; double v; };
    std::vector<std::vector<Cell>> column(size_t(c.S)*c.S);
    std::vector<double> row(cliques.size()), col(column.size()), buffer;
    auto pair_id = [&](uint32_t e) { return size_t(c.species(c.rank_x(e)))*c.S+c.species(c.rank_y(e)); };
    std::vector<std::vector<std::pair<uint32_t,double>>> cells(cliques.size());
    for (uint32_t f = 0; f < cliques.size(); ++f) for (auto e : cliques[f]) {
        const double v = std::log(std::max(0.005,cal.distance(c,e)));
        cells[f].push_back({uint32_t(pair_id(e)),v});
        column[pair_id(e)].push_back({f,v});
    }
    for (int round = 0; round < 25; ++round) {
        for (size_t f = 0; f < cliques.size(); ++f) {
            buffer.clear();
            for (auto [p,v] : cells[f]) buffer.push_back(v-col[p]);
            row[f] = quantile(buffer,0.5);
        }
        buffer = row;
        double center = quantile(buffer,0.5), change = 0;
        for (auto& r : row) r -= center;
        for (size_t p = 0; p < column.size(); ++p) {
            if (column[p].empty()) continue;
            buffer.clear();
            for (auto [f,v] : column[p]) buffer.push_back(v-row[f]);
            double next = quantile(buffer,0.5);
            change = std::max(change,std::abs(next-col[p]));
            col[p] = next;
        }
        if (change < 1e-4) break;
    }
    std::vector<double> out(col.size(),kInf);
    for (size_t p = 0; p < col.size(); ++p) if (column[p].size() >= 3) out[p] = std::exp(col[p]);
    return out;
}

// Where the common ancestor of two species lies on their path, as a fraction from the first one.
struct Ancestors {
    std::vector<double> fraction, weight;  // S x S
};

// If genes x and y of species s have different mutual best hits in species t, they are older
// than the split of s and t, and each pair is an outgroup for the other. The outgroup shows
// which of the two lineages evolved faster. Without such paralogs a clock is assumed.
Ancestors locate_ancestors(const Context& c, const Calibration& cal, const std::vector<uint8_t>& mutual) {
    const uint32_t S = c.S;
    std::vector<std::vector<std::vector<double>>> found(c.threads,std::vector<std::vector<double>>(size_t(S)*S));
    const uint32_t stride = c.R/60000+1;
    #pragma omp parallel for schedule(dynamic,64) num_threads(c.threads)
    for (uint32_t x = 0; x < c.R; x += stride) {
        const uint32_t s = c.species(x);
        auto& out = found[size_t(omp_get_thread_num())];
        auto partners = [&](uint32_t r) {  // mutual best hit in every other species
            std::vector<uint32_t> to(S,kNone);
            for (auto e : c.hits(r)) if (mutual[e]) to[c.species(c.partner(e,r))] = e;
            return to;
        };
        auto own = c.hits_in(x,s);
        std::vector<uint32_t> old(own.begin(),own.end());
        std::erase_if(old,[&](uint32_t e) { return !c.significant(e) || std::min(std::popcount(c.aln[e].mask_x),std::popcount(c.aln[e].mask_y)) < 45; });
        std::stable_sort(old.begin(),old.end(),[&](uint32_t e, uint32_t f) { return c.aln[e].score > c.aln[f].score; });
        const auto mine = partners(x);
        std::vector<bool> done(S);
        for (size_t k = 0; k < std::min<size_t>(old.size(),6); ++k) {
            const uint32_t y = c.partner(old[k],x);
            const auto theirs = partners(y);
            for (uint32_t t = 0; t < S; ++t) {
                if (t == s || done[t] || mine[t] == kNone || theirs[t] == kNone) continue;
                const uint32_t u = c.partner(mine[t],x), v = c.partner(theirs[t],y);
                if (u == v) continue;
                const uint32_t uy = c.between(u,y), xv = c.between(x,v), uv = c.between(u,v);
                if (uy == kNone || xv == kNone || uv == kNone) continue;
                const double near = cal.distance(c,mine[t]), pair = cal.distance(c,theirs[t]);
                const double xy = cal.distance(c,old[k]), far = cal.distance(c,uv);
                if (xy+far < 1.15*(near+pair) || near < 0.01) continue;  // the two pairs must be apart
                const double lead = (straighten(xy)+straighten(cal.distance(c,xv))-straighten(far)-straighten(cal.distance(c,uy)))/2;
                out[size_t(s)*S+t].push_back(std::clamp(0.5+lead/(2*straighten(near)),0.0,1.0));
                done[t] = true;
            }
        }
    }
    Ancestors a{std::vector<double>(size_t(S)*S,0.5),std::vector<double>(size_t(S)*S,1)};
    for (uint32_t s = 0; s < S; ++s) for (uint32_t t = s+1; t < S; ++t) {
        std::vector<double> all;
        for (auto& f : found) {
            all.insert(all.end(),f[size_t(s)*S+t].begin(),f[size_t(s)*S+t].end());
            for (double x : f[size_t(t)*S+s]) all.push_back(1-x);
        }
        if (all.empty()) continue;
        const double n = double(all.size()), clock = 4;  // the clock counts as four paralog pairs
        const double middle = (n*quantile(all,0.5)+clock*0.5)/(n+clock);
        a.fraction[size_t(s)*S+t] = middle;
        a.fraction[size_t(t)*S+s] = 1-middle;
        a.weight[size_t(s)*S+t] = a.weight[size_t(t)*S+s] = 1/(0.02/(n+clock)+0.001);
    }
    for (auto& w : a.weight) if (w == 1) w = 1/(0.02/4+0.001);
    return a;
}

// Score of the root on the edge above each node. The first part is the ancestor deviation: how
// far the common ancestor of two species lies from its expected place on their path, with the
// root at its best place on the edge. The second part is the shape of the tree. Aldous (1996)
// splits n lineages into l and r with probability n/(2 h l r), where h = 1+1/2+...+1/(n-1).
std::vector<Calibration::Root> score_roots(const Tree& t, const Ancestors& a) {
    Walk w(t);
    const uint32_t n = w.n, N = w.N;
    auto inside = [&](uint32_t v, uint32_t l) { return w.lo[v] <= w.lo[l] && w.lo[l] < w.lo[v]+w.count[v]; };
    std::vector<double> to(size_t(N)*n);  // path length from every node to every leaf
    for (uint32_t l = 0; l < n; ++l) {
        for (uint32_t v = l; v != N-1; v = w.parent[v]) to[size_t(w.parent[v])*n+l] = to[size_t(v)*n+l]+t.len[v];
        for (uint32_t v = N-1; v-- > 0;) if (!inside(v,l)) to[size_t(v)*n+l] = to[size_t(w.parent[v])*n+l]+t.len[v];
    }
    auto split = [](double l, double r) {
        double h = 0;
        for (double k = 1; k < l+r; ++k) h += 1/k;
        return std::log(2*h*l*r/(l+r));
    };
    auto shape = [&](auto& self, uint32_t e) -> double {
        if (w.leaves(e) == 1) return 0;
        const auto [l,r] = w.parts(e);
        return self(self,l)+self(self,r)+split(w.leaves(l),w.leaves(r));
    };
    std::vector<Calibration::Root> out(N-1,{kInf,0});
    for (uint32_t v = 0; v+1 < N; ++v) {
        if (v == t.kid.back()[1]) continue;  // the same edge as its sibling
        const uint32_t far = w.parent[v] == N-1 ? w.sibling[v] : w.parent[v];
        const double edge = w.length(v);
        double sum = 0, total = 0, top = 0, bottom = 0;
        std::vector<std::array<double,3>> across;  // deviation = a + b * position
        for (uint32_t i = 0; i < n; ++i) for (uint32_t j = i+1; j < n; ++j) {
            const double d = std::max(1e-9,to[size_t(i)*n+j]), want = a.fraction[size_t(i)*n+j], weight = a.weight[size_t(i)*n+j];
            const bool in = inside(v,i), jn = inside(v,j);
            total += weight;
            if (in == jn) {
                const double* from = to.data()+size_t(in ? v : far)*n;
                sum += weight*std::pow((d+from[i]-from[j])/(2*d)-want,2);
            } else {
                const double start = in ? to[size_t(v)*n+i]/d : 1-to[size_t(v)*n+j]/d, slope = (in ? 1 : -1)/d;
                across.push_back({start-want,slope,weight});
                top -= weight*slope*(start-want);
                bottom += weight*slope*slope;
            }
        }
        const double at = std::clamp(top/bottom,0.0,edge);
        for (auto [x,slope,weight] : across) sum += weight*std::pow(x+slope*at,2);
        const uint32_t up = w.above(v);
        out[v] = {3*std::log(std::sqrt(sum/total)+1e-3)+shape(shape,v)+shape(shape,up)+split(w.leaves(v),w.leaves(up)),at};
    }
    return out;
}
}

double seconds() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
void report(const char* stage, double& since) {
    const double now = seconds();
    std::fprintf(stderr,"[%s] %.2f s\n",stage,now-since);
    since = now;
}

Walk::Walk(const Tree& tree) :
    t(tree), n(t.n), N(2*n-1), parent(t.parents()), sibling(N,kNone), lo(N), count(N,1), leaf(n) {
    for (uint32_t v = n; v < N; ++v) {
        auto [a,b] = t.kid[v-n];
        count[v] = count[a]+count[b];
        sibling[a] = b;
        sibling[b] = a;
    }
    for (uint32_t v = N; v-- > n;) {
        auto [a,b] = t.kid[v-n];
        lo[a] = lo[v];
        lo[b] = lo[v]+count[a];
    }
    for (uint32_t v = 0; v < n; ++v) leaf[lo[v]] = v;
}

Context::Context(const Dataset& d, const std::vector<Aln>& a, int t) :
    ds(d), aln(a), threads(std::max(1,t)), R(d.unique_reps.size()), S(d.species_names.size()),
    first(R+1), species_rank(S+1), copies(R) {
    if (aln.size() >= kNone) throw std::length_error("too many alignments for 32-bit ids");
    for (uint32_t e = 0; e < aln.size(); ++e) {
        ++first[rank_x(e)+1];
        ++first[rank_y(e)+1];
    }
    std::partial_sum(first.begin(),first.end(),first.begin());
    incident.resize(first[R]);
    auto next = first;
    for (uint32_t e = 0; e < aln.size(); ++e) {
        incident[next[rank_x(e)]++] = e;
        incident[next[rank_y(e)]++] = e;
    }
    #pragma omp parallel for schedule(dynamic,256) num_threads(threads)
    for (uint32_t r = 0; r < R; ++r)
        std::sort(incident.begin()+first[r],incident.begin()+first[r+1],
                  [&](uint32_t e, uint32_t f) { return partner(e,r) < partner(f,r); });
    for (uint32_t r = 0; r < R; ++r) ++species_rank[species(r)+1];
    std::partial_sum(species_rank.begin(),species_rank.end(),species_rank.begin());
    for (auto& p : ds.proteins) ++copies[ds.rep_rank[p.rep_id]];
}

std::span<const uint32_t> Context::hits_in(uint32_t r, uint32_t s) const {
    auto all = hits(r);
    auto before = [&](uint32_t limit) {
        return std::partition_point(all.begin(),all.end(),[&](uint32_t e) { return partner(e,r) < limit; });
    };
    return {before(species_rank[s]), before(species_rank[s+1])};
}

uint32_t Context::between(uint32_t a, uint32_t b) const {
    auto all = hits(a);
    auto it = std::partition_point(all.begin(),all.end(),[&](uint32_t e) { return partner(e,a) < b; });
    return it != all.end() && partner(*it,a) == b ? *it : kNone;
}

std::vector<uint32_t> Tree::parents() const {
    std::vector<uint32_t> up(2*n-1,kNone);
    for (uint32_t i = 0; i < kid.size(); ++i) up[kid[i][0]] = up[kid[i][1]] = n+i;
    return up;
}

Tree join_neighbors(uint32_t n, std::vector<double> d, std::vector<double> var) {
    Tree t;
    t.n = n;
    t.len.assign(2*n-1,0);
    t.err.assign(2*n-1,0.5);
    std::vector<uint32_t> id(n);
    std::iota(id.begin(),id.end(),0u);
    std::vector<double> sum(n);
    for (uint32_t i = 0; i < n; ++i) sum[i] = std::accumulate(&d[i*size_t(n)],&d[i*size_t(n)]+n,0.0);
    for (uint32_t m = n; m > 2; --m) {
        const double k = m-2;
        double best = kInf;
        uint32_t x = 1, y = 0;
        for (uint32_t i = 1; i < m; ++i) {
            const double *row = &d[i*size_t(n)], *s = sum.data();
            double low = kInf;
            #pragma omp simd reduction(min:low)
            for (uint32_t j = 0; j < i; ++j) low = std::min(low,k*row[j]-s[j]);
            if (low-sum[i] < best) { best = low-sum[i]; x = i; }
        }
        double *dx = &d[x*size_t(n)], low = kInf;
        for (uint32_t j = 0; j < x; ++j) {
            double value = k*dx[j]-sum[j];
            if (value < low) { low = value; y = j; }
        }
        double *dy = &d[y*size_t(n)], dxy = dx[y];
        double ex = std::clamp(dxy/2+(sum[x]-sum[y])/(2*k),0.0,std::max(0.0,dxy)), ey = std::max(0.0,dxy-ex);
        t.len[id[x]] = ex;
        t.len[id[y]] = ey;
        double part = 0.5, vxy = 0;
        if (!var.empty()) {
            const double *vx = &var[x*size_t(n)], *vy = &var[y*size_t(n)];
            double excess = 0;
            for (uint32_t j = 0; j < m; ++j) if (j != x && j != y) excess += vy[j]-vx[j];
            vxy = vx[y];
            if (vxy > 0) part = std::clamp(0.5+excess/(2*k*vxy),0.0,1.0);
        }
        // Put the joined node into slot y and the final active node into slot x.
        double total = 0;
        for (uint32_t j = 0; j < m; ++j) {
            if (j == x || j == y) continue;
            double joined = part*(dx[j]-ex)+(1-part)*(dy[j]-ey);
            sum[j] += joined-dx[j]-dy[j];
            total += joined;
            dy[j] = d[j*size_t(n)+y] = joined;
            if (!var.empty())
                var[y*size_t(n)+j] = var[j*size_t(n)+y] = std::max(0.0,
                    part*var[x*size_t(n)+j]+(1-part)*var[y*size_t(n)+j]-part*(1-part)*vxy);
        }
        sum[y] = total;
        t.kid.push_back({id[x],id[y]});
        id[y] = n+uint32_t(t.kid.size())-1;
        const uint32_t end = m-1;
        if (x != end) {
            for (uint32_t j = 0; j < end; ++j) if (j != x) {
                dx[j] = d[j*size_t(n)+x] = d[end*size_t(n)+j];
                if (!var.empty()) var[x*size_t(n)+j] = var[j*size_t(n)+x] = var[end*size_t(n)+j];
            }
            sum[x] = sum[end];
            id[x] = id[end];
        }
    }
    if (n > 1) {
        t.kid.push_back({id[0],id[1]});
        t.len[id[0]] = t.len[id[1]] = std::max(0.0,d[1])/2;
    }
    return t;
}

void Calibration::join_species() {
    auto d = D;
    for (auto& x : d) x = straighten(x);
    unrooted = join_neighbors(S,d,d);
}

// Hang the species tree from the edge above `edge`.
void Calibration::set_root(uint32_t edge) {
    root_edge = edge;
    Walk w(unrooted);
    const uint32_t root = 2*S-2;
    species.up.assign(2*S-1,kNone);
    species.kid.clear();
    species.age.assign(2*S-1,0);
    species.reach.assign(S,0);
    species.side.assign(S,1);
    species.lca.assign(size_t(2*S-1)*(2*S-1),root);
    std::vector<double> len(2*S-1);
    std::vector<uint32_t> edge_of(2*S-1);          // of every node, in `unrooted`
    std::vector<std::vector<uint32_t>> below(2*S-1);
    std::vector<std::vector<double>> path(2*S-1);  // from each node to the species below it
    auto build = [&](auto& self, uint32_t e) -> uint32_t {  // directed subtree to species-tree node
        const uint32_t v = e < w.N ? e : e-w.N;
        uint32_t id = e;
        if (e >= S) {
            auto [l,r] = w.parts(e);
            uint32_t a = self(self,l), b = self(self,r);
            id = S+uint32_t(species.kid.size());
            species.kid.push_back({a,b});
        }
        len[id] = w.length(v);
        edge_of[id] = v == unrooted.kid.back()[1] ? unrooted.kid.back()[0] : v;
        return id;
    };
    const uint32_t a = build(build,edge), b = build(build,w.above(edge));
    species.kid.push_back({a,b});
    for (uint32_t s = 0; s < S; ++s) { below[s] = {s}; path[s] = {0}; }
    for (uint32_t v = S; v <= root; ++v) {
        auto [l,r] = species.kid[v-S];
        species.up[l] = species.up[r] = v;
        if (v == root) {  // split the root edge
            const double whole = len[l];
            len[l] = roots[edge].place;
            len[r] = whole-len[l];
        }
        for (auto x : {l,r}) for (size_t i = 0; i < below[x].size(); ++i) {
            below[v].push_back(below[x][i]);
            path[v].push_back(path[x][i]+len[x]);
        }
    }
    // From here on, distances are as large as they look. Two species at both ends of a path
    // from the root have about twice that path between them.
    auto height = [](double length) { return saturate(2*length)/2; };
    for (size_t i = 0; i < below[root].size(); ++i) species.reach[below[root][i]] = std::max(1e-3,height(path[root][i]));
    for (auto s : below[b]) species.side[s] = 2;
    for (uint32_t v = S; v <= root; ++v) {
        double sum = 0;
        for (size_t i = 0; i < below[v].size(); ++i) sum += height(path[v][i])/species.reach[below[v][i]];
        species.age[v] = std::min(1.0,sum/double(below[v].size()));
    }
    for (uint32_t x = 0; x <= root; ++x) for (uint32_t y = 0; y <= root; ++y) {
        uint32_t p = x, q = y;
        while (p != q) (p < q ? p : q) = species.up[std::min(p,q)];
        species.lca[size_t(x)*(2*S-1)+y] = p;
    }
    // If the root may also lie on the other side of a node, it is open which parts split first.
    double best = kInf;
    for (auto& r : roots) best = std::min(best,r.score);
    auto possible = [&](uint32_t v) { return roots[edge_of[v]].score < best+kRootGap; };
    species.doubtful.assign(2*S-1,0);
    species.part.assign(S,0);
    species.doubtful[root] = 1;
    uint32_t parts = 0;
    for (uint32_t v = root; v-- > 0;) if (species.doubtful[species.up[v]]) {
        species.doubtful[v] = v >= S && possible(v) && (possible(species.kid[v-S][0]) || possible(species.kid[v-S][1]));
        if (species.doubtful[v]) continue;
        for (auto s : below[v]) species.part[s] = uint8_t(std::min(parts,63u));
        ++parts;
    }
    double sum = 0, n = 0;
    for (auto x : below[a]) for (auto y : below[b]) { sum += D[size_t(x)*S+y]; n += 1; }
    D_root = sum/n;
    history.S = S;
    history.lost.assign(2*S-1,0.15);
    history.more.assign(2*S-1,0.2);  // high at first, or old whole-genome duplications would never show
    history.prepare();
}

double Calibration::noise(double d, double columns) const {
    d = std::max(d,1e-3);  // similarity exp(-d) is a mean over columns
    return std::min(4.0,std::expm1(d)/(d*d*std::max(1.0,columns)));
}

double Calibration::log_odds(double a, double variance) const {
    const double x = std::log(std::max(1e-6,a/root_age));
    const double late = std::max(0.0,x), early = std::max(0.0,0.4-x);
    return (late*late-early*early)/(2*variance);
}

double Calibration::age(const Context& c, uint32_t e, double rate) const {
    return distance(c,e)/(rate*(species.reach[c.species(c.rank_x(e))]+species.reach[c.species(c.rank_y(e))]));
}

double Calibration::log_odds(const Context& c, uint32_t e, double rate) const {
    return log_odds(age(c,e,rate),age_variance(distance(c,e),c.aln[e].aligned_len));
}

void History::prepare() {
    step.assign(size_t(2*S-1)*kCopies*kCopies,0);
    for (uint32_t v = 0; v+1 < 2*S-1; ++v) {
        std::array<double,kCopies> one{}, now{};  // copies left by one lineage, and by k of them
        one[0] = lost[v];
        one[1] = (1-lost[v])*(1-more[v]);
        double p = (1-lost[v])*more[v];
        for (uint32_t j = 2; j+1 < kCopies; ++j, p *= many) one[j] = p*(1-many);
        one[kCopies-1] = p;
        now[0] = 1;
        for (uint32_t k = 0; k < kCopies; ++k) {
            for (uint32_t j = 0; j < kCopies; ++j) step[(size_t(v)*kCopies+j)*kCopies+k] = now[j];
            std::array<double,kCopies> next{};
            for (uint32_t i = 0; i < kCopies; ++i) for (uint32_t j = 0; j < kCopies; ++j)
                next[std::min(i+j,kCopies-1)] += now[i]*one[j];
            now = next;
        }
    }
}

double History::cost(const SpeciesTree& t, const uint8_t* copies, const uint64_t* open) const {
    using Row = std::array<double,kCopies>;  // likelihood given the copies above each node
    std::array<Row,2*64> fixed;
    std::vector<Row> heap;
    Row* like = fixed.data();
    if (S > 64) { heap.resize(2*size_t(S)); like = heap.data(); }
    for (uint32_t v = 0; v+1 < 2*S-1; ++v) {
        const double* m = step.data()+size_t(v)*kCopies*kCopies;
        Row& out = like[v];
        if (v < S) {
            if (!copies[v] && open && (open[v/64]>>v%64&1)) out.fill(1);
            else std::copy_n(m+size_t(copies[v])*kCopies,kCopies,out.begin());
            continue;
        }
        const Row &a = like[t.kid[v-S][0]], &b = like[t.kid[v-S][1]];
        out.fill(0);
        for (uint32_t j = 0; j < kCopies; ++j) for (uint32_t k = 0; k < kCopies; ++k) out[k] += a[j]*b[j]*m[j*kCopies+k];
    }
    const auto [l,r] = t.kid.back();
    return -std::log(std::max(1e-300,like[l][1]*like[r][1]));
}

double Calibration::normalized_score(const Context& c, uint32_t e) const {
    const auto &x = c.protein(c.rank_x(e)), &y = c.protein(c.rank_y(e));
    size_t p = size_t(x.species)*S+y.species;
    double length = 0.5*std::log(double(x.length)*y.length);
    return std::min(1.5,c.aln[e].score/std::exp(alpha[p]+beta[p]*length));
}

Calibration calibrate(const Context& c) {
    const uint32_t S = c.S;
    Calibration cal;
    cal.S = S;
    cal.alpha.assign(size_t(S)*S,0);
    cal.beta.assign(size_t(S)*S,1);
    cal.D.assign(size_t(S)*S,kInf);
    cal.rho.assign(c.R,1);
    for (uint32_t s = 0; s < S; ++s) cal.D[s*S+s] = 0;
    if (!c.R) return cal;

    // Mark the best significant hit of every protein in every species.
    std::vector<uint8_t> top(2*c.aln.size()), mutual(c.aln.size());
    #pragma omp parallel for schedule(dynamic,256) num_threads(c.threads)
    for (uint32_t r = 0; r < c.R; ++r) {
        uint32_t best = kNone;
        auto close = [&] { if (best != kNone) top[c.slot(best,r)] = 1; };
        for (auto e : c.hits(r)) {
            if (!c.significant(e)) continue;
            if (best != kNone && c.species(c.partner(best,r)) != c.species(c.partner(e,r))) {
                close();
                best = kNone;
            }
            if (best == kNone || c.aln[e].score > c.aln[best].score) best = e;
        }
        close();
    }
    std::vector<Points> points(size_t(S)*S);
    std::vector<std::vector<double>> direct(points.size());
    Points pool;
    for (uint32_t e = 0; e < c.aln.size(); ++e) {
        const auto& a = c.aln[e];
        const auto &x = c.protein(c.rank_x(e)), &y = c.protein(c.rank_y(e));
        if (!top[2*size_t(e)] || !top[2*size_t(e)+1] || x.species == y.species) continue;
        if (std::min(std::popcount(a.mask_x),std::popcount(a.mask_y)) < 45) continue;  // 70% of 64 bins
        mutual[e] = 1;
        size_t p = size_t(x.species)*S+y.species;
        points[p].push_back({0.5*std::log(double(x.length)*y.length),std::log(double(a.score))});
        direct[p].push_back(std::max(0.005,cal.distance(c,e)));
        pool.push_back(points[p].back());
    }

    // Length model per species pair, shrunk toward the pooled fit.
    if (size_t step = pool.size()/100000+1; step > 1) {
        size_t n = 0;
        for (size_t i = 0; i < pool.size(); i += step) pool[n++] = pool[i];
        pool.resize(n);
    }
    Line common = pool.empty() ? Line{std::log(2.0),1.0} : fit_line(pool);
    #pragma omp parallel for schedule(dynamic) num_threads(c.threads)
    for (uint32_t a = 0; a < S; ++a) for (uint32_t b = a+1; b < S; ++b) {
        size_t p = size_t(a)*S+b, n = points[p].size();
        Line f = n ? fit_line(points[p]) : common;
        double w = 50.0/(double(n)+50);
        cal.alpha[p] = cal.alpha[size_t(b)*S+a] = (1-w)*f.a+w*common.a;
        cal.beta[p] = cal.beta[size_t(b)*S+a] = (1-w)*f.b+w*common.b;
    }

    // Species distances from cliques of mutual best hits, one member per species.
    std::vector<std::vector<uint32_t>> cliques;
    std::vector<bool> used(c.R);
    for (uint32_t r = 0; r < c.R; ++r) {
        if (used[r]) continue;
        std::vector<uint32_t> members{r}, pairs;
        for (auto e : c.hits(r)) {
            uint32_t y = c.partner(e,r);
            if (!mutual[e] || used[y]) continue;
            size_t before = pairs.size();
            pairs.push_back(e);
            for (size_t i = 1; i < members.size(); ++i) {
                uint32_t f = c.between(members[i],y);
                if (f == kNone || !mutual[f]) { pairs.resize(before); break; }
                pairs.push_back(f);
            }
            if (pairs.size() > before) members.push_back(y);
        }
        if (members.size() < 3) continue;
        for (auto m : members) used[m] = true;
        cliques.push_back(std::move(pairs));
    }
    if (size_t step = cliques.size()/20000+1; step > 1) {
        size_t n = 0;
        for (size_t i = 0; i < cliques.size(); i += step) std::swap(cliques[n++],cliques[i]);
        cliques.resize(n);
    }
    std::vector<double> polished(points.size(),kInf);
    if (cliques.size() >= 10) polished = median_polish(c,cal,cliques);
    double widest = 0;
    for (uint32_t a = 0; a < S; ++a) for (uint32_t b = a+1; b < S; ++b) {
        size_t p = size_t(a)*S+b;
        double d = polished[p] < kInf ? polished[p] : direct[p].empty() ? kInf : quantile(direct[p],0.5);
        cal.D[p] = cal.D[size_t(b)*S+a] = d;
        if (d < kInf) widest = std::max(widest,d);
    }
    // Pairs without evidence take the shortest path through other species.
    if (widest > 0 && std::count(cal.D.begin(),cal.D.end(),kInf)) {
        auto path = cal.D;
        for (uint32_t k = 0; k < S; ++k) for (uint32_t a = 0; a < S; ++a) for (uint32_t b = 0; b < S; ++b)
            path[a*S+b] = std::min(path[a*S+b],path[a*S+k]+path[k*S+b]);
        for (size_t p = 0; p < path.size(); ++p) if (cal.D[p] == kInf) cal.D[p] = path[p];
    }
    for (auto& d : cal.D) if (d == kInf) d = widest > 0 ? 1.5*widest : 1;

    for (uint32_t a = 0; a < S && S > 1; ++a) {
        uint32_t near = a ? 0 : 1;
        for (uint32_t b = 0; b < S; ++b) if (b != a && cal.D[a*S+b] < cal.D[a*S+near]) near = b;
        cal.alpha[a*S+a] = cal.alpha[a*S+near];
        cal.beta[a*S+a] = cal.beta[a*S+near];
    }
    if (S == 1) cal.alpha[0] = common.a;

    cal.join_species();
    if (S > 1) {
        cal.roots = score_roots(cal.unrooted,locate_ancestors(c,cal,mutual));
        const auto best = std::min_element(cal.roots.begin(),cal.roots.end(),[](auto& x, auto& y) { return x.score < y.score; });
        cal.set_root(uint32_t(best-cal.roots.begin()));
    } else {
        cal.species.up = {kNone};
        cal.species.age = {0};
        cal.species.reach = {0.5};
        cal.species.side = {1};
        cal.species.lca = {0};
        cal.species.doubtful = {1};
        cal.species.part = {0};
    }

    #pragma omp parallel for schedule(dynamic,256) num_threads(c.threads)
    for (uint32_t r = 0; r < c.R; ++r) {
        std::vector<double> ratio;
        uint32_t own = c.species(r);
        for (auto e : c.hits(r)) {
            uint32_t other = c.species(c.partner(e,r));
            if (top[c.slot(e,r)] && other != own) ratio.push_back(cal.distance(c,e)/cal.D[own*S+other]);
        }
        if (!ratio.empty()) cal.rho[r] = std::clamp(quantile(ratio,0.40),0.25,4.0);
    }
    return cal;
}

}  // namespace orthocrest::s25
