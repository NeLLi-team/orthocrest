// Stage 2: score calibration, species tree and relative evolutionary age.
#include "stages25.hpp"
#include <bit>
#include <limits>
#include <stdexcept>

namespace orthocrest::s25 {
namespace {
constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kLnMu = 0.4054651081081644;  // ln 1.5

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

// Fit ln d = clique rate + species-pair distance by alternating medians.
// Returns the pair term per species pair, or infinity for pairs seen in fewer than 3 cliques.
std::vector<double> median_polish(const Context& c, const std::vector<std::vector<uint32_t>>& cliques) {
    struct Cell { uint32_t row; double v; };
    std::vector<std::vector<Cell>> column(size_t(c.S)*c.S);
    std::vector<double> row(cliques.size()), col(column.size()), buffer;
    auto pair_id = [&](uint32_t e) { return size_t(c.species(c.rank_x(e)))*c.S+c.species(c.rank_y(e)); };
    auto value = [&](uint32_t e) { return std::log(std::max(0.005f,c.aln[e].dist)); };
    for (uint32_t f = 0; f < cliques.size(); ++f)
        for (auto e : cliques[f]) column[pair_id(e)].push_back({f,value(e)});
    for (int round = 0; round < 25; ++round) {
        for (size_t f = 0; f < cliques.size(); ++f) {
            buffer.clear();
            for (auto e : cliques[f]) buffer.push_back(value(e)-col[pair_id(e)]);
            row[f] = quantile(buffer,0.5);
        }
        buffer = row;
        double center = quantile(buffer,0.5), change = 0;
        for (size_t p = 0; p < column.size(); ++p) {
            if (column[p].empty()) continue;
            buffer.clear();
            for (auto [f,v] : column[p]) buffer.push_back(v-row[f]+center);
            double next = quantile(buffer,0.5);
            change = std::max(change,std::abs(next-col[p]));
            col[p] = next;
        }
        if (change < 1e-6) break;
    }
    for (size_t p = 0; p < col.size(); ++p) col[p] = column[p].size() < 3 ? kInf : std::exp(col[p]);
    return col;
}

// Smallest root-to-tip variance with the root placed freely on the edge above each node.
std::vector<double> root_variances(const Tree& t) {
    const uint32_t root = t.root();
    auto parent = t.parents();
    std::vector<double> depth(root+1), var(root);
    for (uint32_t v = root; v-- > 0;) depth[v] = depth[parent[v]]+t.len[v];
    for (uint32_t v = 0; v < root; ++v) {
        std::vector<bool> above(root+1);
        for (uint32_t u = v; u != kNone; u = parent[u]) above[u] = true;
        double n[2]{}, sum[2]{}, square[2]{};
        for (uint32_t l = 0; l < t.n; ++l) {
            uint32_t u = l;
            while (!above[u]) u = parent[u];
            double d = depth[v]+depth[l]-2*depth[u];
            bool outside = u != v;
            n[outside] += 1;
            sum[outside] += d;
            square[outside] += d*d;
        }
        double edge = t.len[v];
        if (parent[v] == root) edge = t.len[t.kid.back()[0]]+t.len[t.kid.back()[1]];
        double m0 = sum[0]/n[0], m1 = sum[1]/n[1], at = std::clamp((m1-m0)/2,0.0,edge);
        double gap = m0-m1+2*at, within = square[0]-n[0]*m0*m0+square[1]-n[1]*m1*m1;
        var[v] = std::max(0.0,within+n[0]*n[1]/t.n*gap*gap)/t.n;
    }
    return var;
}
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

void Calibration::set_root(uint32_t node) {
    auto parent = species.parents();
    double sum = 0, n = 0;
    for (uint32_t s = 0; s < S; ++s) {
        uint32_t u = s;
        while (u != node && u != kNone) u = parent[u];
        side[s] = u == node ? 1 : 2;
    }
    for (uint32_t a = 0; a < S; ++a) for (uint32_t b = 0; b < S; ++b) if (side[a] < side[b]) {
        sum += D[a*S+b];
        n += 1;
    }
    D_root = sum/n;
}

double Calibration::age_variance(double d, double columns) const {
    double sim = std::exp(-d);
    return sigma_rate*sigma_rate+(1-sim)/std::max(1e-6,sim*columns*d*d);
}

double Calibration::log_odds(double d, double rate, double columns) const {
    double a = std::log(std::max(1e-6,d/(D_root*rate)));
    double late = std::max(0.0,a), early = std::max(0.0,kLnMu-a);
    return (late*late-early*early)/(2*age_variance(d,columns));
}

double Calibration::age(const Context& c, uint32_t e) const {
    return c.aln[e].dist/(D_root*std::max(rho[c.rank_x(e)],rho[c.rank_y(e)]));
}

double Calibration::log_odds(const Context& c, uint32_t e) const {
    return log_odds(c.aln[e].dist,std::max(rho[c.rank_x(e)],rho[c.rank_y(e)]),c.aln[e].aligned_len);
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
    cal.side.assign(S,1);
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
        direct[p].push_back(std::max(0.005f,a.dist));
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
    if (cliques.size() >= 10) polished = median_polish(c,cliques);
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

    cal.species = join_neighbors(S,cal.D);
    if (S > 1) {
        cal.root_variance = root_variances(cal.species);
        auto& var = cal.root_variance;
        cal.set_root(uint32_t(std::min_element(var.begin(),var.end())-var.begin()));
    }

    #pragma omp parallel for schedule(dynamic,256) num_threads(c.threads)
    for (uint32_t r = 0; r < c.R; ++r) {
        std::vector<double> ratio;
        uint32_t own = c.species(r);
        for (auto e : c.hits(r)) {
            uint32_t other = c.species(c.partner(e,r));
            if (top[c.slot(e,r)] && other != own) ratio.push_back(c.aln[e].dist/cal.D[own*S+other]);
        }
        if (!ratio.empty()) cal.rho[r] = std::clamp(quantile(ratio,0.40),0.25,4.0);
    }
    return cal;
}

}  // namespace orthocrest::s25
