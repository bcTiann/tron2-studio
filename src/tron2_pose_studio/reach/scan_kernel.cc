// Optional CPU kernels for offline scans. No controller or transport dependencies.
#include <algorithm>
#include <cmath>
#include <mujoco/mujoco.h>

namespace {
constexpr int N = 7;
using Vec = double[N];
using Matrix = double[N][N];
struct V {
    double x, y, z;
    V operator+(V b) const { return {x + b.x, y + b.y, z + b.z}; }
    V operator-(V b) const { return {x - b.x, y - b.y, z - b.z}; }
    V operator*(double s) const { return {s * x, s * y, s * z}; }
    double dot(V b) const { return x * b.x + y * b.y + z * b.z; }
    V cross(V b) const { return {y * b.z - z * b.y, z * b.x - x * b.z, x * b.y - y * b.x}; }
};
V vec(const double *p) { return {p[0], p[1], p[2]}; }
V local(const double *R, V p) { return vec(R) * p.x + vec(R + 3) * p.y + vec(R + 6) * p.z; }

// Solve a strictly convex box QP in the moving joints. Each step solves
// the free block by Cholesky, then adds a blocking bound or drops a bound
// with the wrong multiplier sign. Defer numerical failures to Mink.
bool step(const Matrix &H, const Vec &b, const Vec &lo, const Vec &hi, Vec &x) {
    int active[N] = {};
    for (int pass = 0; pass < 40; ++pass) {
        int f[N], n = 0;
        for (int j = 0; j < N; ++j)
            if (!active[j])
                f[n++] = j;
        Matrix L;
        Vec y;
        for (int i = 0; i < n; ++i) {
            int k = f[i];
            double v = b[k];
            for (int j = 0; j < N; ++j)
                if (active[j])
                    v -= H[k][j] * x[j];
            for (int j = 0; j <= i; ++j) {
                double s = H[k][f[j]];
                for (int l = 0; l < j; ++l)
                    s -= L[i][l] * L[j][l];
                if (i == j) {
                    if (!(s > 0))
                        return false;
                    L[i][i] = std::sqrt(s);
                } else {
                    L[i][j] = s / L[j][j];
                    v -= L[i][j] * y[j];
                }
            }
            y[i] = v / L[i][i];
        }
        double alpha = 1;
        int hit = -1, side = 0;
        for (int i = n - 1; i >= 0; --i) {
            int k = f[i];
            for (int j = i + 1; j < n; ++j)
                y[i] -= L[j][i] * y[j];
            y[i] /= L[i][i];
            if (!std::isfinite(y[i]))
                return false;
            if (y[i] < lo[k] || y[i] > hi[k]) {
                bool up = y[i] > hi[k];
                double frac = ((up ? hi[k] : lo[k]) - x[k]) / (y[i] - x[k]);
                if (frac <= alpha) {
                    alpha = frac;
                    hit = k;
                    side = up ? 1 : -1;
                }
            }
        }
        for (int i = 0; i < n; ++i) {
            int k = f[i];
            x[k] = std::clamp(x[k] + alpha * (y[i] - x[k]), lo[k], hi[k]);
        }
        if (hit >= 0) {
            active[hit] = side;
            x[hit] = side > 0 ? hi[hit] : lo[hit];
            continue;
        }
        double worst = 1e-12;
        int drop = -1;
        for (int i = 0; i < N; ++i)
            if (active[i]) {
                double g = -b[i];
                for (int j = 0; j < N; ++j)
                    g += H[i][j] * x[j];
                if (active[i] * g > worst) {
                    worst = active[i] * g;
                    drop = i;
                }
            }
        if (drop < 0)
            return true;
        active[drop] = 0;
    }
    return false;
}

// The box optimum is either feasible or the constrained minimum lies on
// one of the four wrist edges. Eliminate roll on each feasible edge and
// solve the remaining box QP, shifting its origin to a feasible point.
bool coupled(const Matrix &H, const Vec &b, const Vec &lo, const Vec &hi, const double *q, double budget,
             Vec &x) {
    if (!step(H, b, lo, hi, x))
        return false;
    if (std::abs(q[5] + x[5]) + std::abs(q[6] + x[6]) <= budget)
        return true;
    double best = INFINITY;
    for (double p : {-1., 1.})
        for (double r : {-1., 1.}) {
            double a = std::max({0., p * q[5] + std::min(p * lo[5], p * hi[5]),
                                 budget - r * q[6] - std::max(r * lo[6], r * hi[6])});
            double z = std::min({budget, p * q[5] + std::max(p * lo[5], p * hi[5]),
                                 budget - r * q[6] - std::min(r * lo[6], r * hi[6])});
            if (a > z)
                continue;
            // delta = origin + [I_5, (p,-r)] * y, y[6] is an unused dummy.
            double u = p * a - q[5], v = r * (budget - a) - q[6];
            Matrix A = {};
            Vec g = {}, l = {}, h = {}, y = {};
            for (int i = 0; i < 5; ++i) {
                for (int j = 0; j < 5; ++j)
                    A[i][j] = H[i][j];
                A[i][5] = A[5][i] = p * H[i][5] - r * H[i][6];
                g[i] = b[i] - u * H[i][5] - v * H[i][6];
                l[i] = lo[i];
                h[i] = hi[i];
            }
            A[5][5] = H[5][5] + H[6][6] - 2 * p * r * H[5][6];
            A[6][6] = 1;
            g[5] = p * (b[5] - u * H[5][5] - v * H[5][6]) - r * (b[6] - u * H[6][5] - v * H[6][6]);
            h[5] = z - a;
            if (!step(A, g, l, h, y))
                return false;
            y[6] = v - r * y[5];
            y[5] = u + p * y[5];
            double cost = 0;
            for (int i = 0; i < N; ++i) {
                cost -= b[i] * y[i];
                for (int j = 0; j < N; ++j)
                    cost += .5 * y[i] * H[i][j] * y[j];
            }
            if (cost < best) {
                best = cost;
                std::copy_n(y, N, x);
            }
        }
    return std::isfinite(best);
}

// The 7-DOF reduction of the FrameTask + PostureTask normal equations.
// v,w are body-frame log coordinates. The upper-right block of the inverse
// SE(3) left Jacobian is the directional derivative of SO(3) J^-1 along v.
int refine(const mjModel *m, mjData *d, int first, int site, const double *goal, V target, const double *seed,
           double *q, double budget = INFINITY) {
    std::copy_n(seed, N, q);
    for (int it = 0; it <= 32; ++it) {
        std::copy_n(q, N, d->qpos + first);
        mj_kinematics(m, d);
        const double *R = d->site_xmat + 9 * site;
        V pos = vec(d->site_xpos + 3 * site), delta = target - pos;
        double rel[9], quat[4], rot[3];
        mju_mulMatTMat(rel, R, goal, 3, 3, 3);
        if (delta.dot(delta) <= 1e-8 && rel[0] + rel[4] + rel[8] >= 1 + 2 * std::cos(0.02 * mjPI / 180))
            return 1;
        // Near misses are sensitive to QP solver tolerances. Let the
        // reference solver decide these seeds from the original start.
        if (it == 32)
            return delta.dot(delta) < 2.5e-7 && rel[0] + rel[4] + rel[8] > 2.99999 ? -1 : 0;
        mju_mat2Quat(quat, rel);
        mju_quat2Vel(rot, quat, 1.);
        V w = vec(rot);
        double u = w.dot(w), a = 1. / 12 + u / 720 + u * u / 30240, da = 1. / 360 + u / 7560;
        if (u > 1e-4) {
            double h = std::sqrt(u) * 0.5, s = std::sin(h), r = h * std::cos(h) / s;
            a = (1 - r) / u;
            da = (h * h / (s * s) + r - 2) / (u * u);
        }
        auto inv = [&](V p) {
            V t = w.cross(p);
            return p - t * 0.5 + w.cross(t) * a;
        };
        V v = inv(local(R, delta)), lin[N], ang[N];
        constexpr double weight = 0.215 * 0.215;
        double reg = 1.1e-6 + 0.001 * (v.dot(v) + weight * u);
        Vec b, lo, hi, dq = {};
        Matrix H;
        for (int i = 0; i < N; ++i) {
            int j = first + i;
            V axis = vec(d->xaxis + 3 * j);
            V p = local(R, axis.cross(pos - vec(d->xanchor + 3 * j))), t = local(R, axis);
            if (u < 1e-10) {
                lin[i] = p;
                ang[i] = t;
            } else {
                V vt = v.cross(t), wt = w.cross(t);
                lin[i] = inv(p) - vt * 0.5 + (w.cross(vt) + v.cross(wt)) * a + w.cross(wt) * (da * w.dot(v));
                ang[i] = inv(t);
            }
            lo[i] = m->jnt_range[2 * j] - q[i];
            hi[i] = m->jnt_range[2 * j + 1] - q[i];
            b[i] = lin[i].dot(v) + weight * ang[i].dot(w) + 1e-6 * (seed[i] - q[i]);
            for (int k = 0; k <= i; ++k)
                H[i][k] = H[k][i] = lin[i].dot(lin[k]) + weight * ang[i].dot(ang[k]);
            H[i][i] += reg;
        }
        if (!coupled(H, b, lo, hi, q, budget, dq))
            return -1;
        double change = 0;
        for (int i = 0; i < N; ++i) {
            const double *bound = m->jnt_range + 2 * (first + i);
            double value = std::clamp(q[i] + dq[i], bound[0], bound[1]);
            change = std::max(change, std::abs(value - q[i]));
            q[i] = value;
        }
        if (change < 1e-8)
            break;
    }
    return 0;
}
} // namespace

extern "C" int scan_version() { return mj_version() == mjVERSION_HEADER ? mjVERSION_HEADER : -1; }
extern "C" void scan_ik(const mjModel *m, mjData *d, int first, int site, const double *goal,
                        const double *target, const double *seeds, int count, double *out, int *status) {
    for (int i = 0; i < count; ++i)
        status[i] = refine(m, d, first, site, goal, vec(target), seeds + N * i, out + N * i);
}
extern "C" void scan_coupled_ik(const mjModel *m, mjData *d, int first, int site, const double *goal,
                                const double *target, const double *seeds, int count, double *out,
                                int *status, double budget) {
    for (int i = 0; i < count; ++i)
        status[i] = refine(m, d, first, site, goal, vec(target), seeds + N * i, out + N * i, budget);
}
extern "C" void scan_fk(const mjModel *m, mjData *d, int first, int site, const double *q, int count,
                        double *points) {
    for (int i = 0; i < count; ++i) {
        std::copy_n(q + N * i, N, d->qpos + first);
        mj_kinematics(m, d);
        std::copy_n(d->site_xpos + 3 * site, 3, points + 3 * i);
    }
}

// Rigid model only. Kinematics populates geom poses; skip inertia,
// tendon and constraint assembly. Input rows are the original samples.
extern "C" int scan_check(const mjModel *m, mjData *d, const int *ids, int ground, const double *q, int count,
                          int *pair) {
    for (int i = 0; i < count; ++i) {
        for (int j = 0; j < N; ++j)
            d->qpos[ids[j]] = q[i * N + j];
        mj_kinematics(m, d);
        mj_collision(m, d);
        for (int k = 0; k < d->ncon; ++k) {
            const auto &c = d->contact[k];
            if (c.geom[0] != ground && c.geom[1] != ground && c.dist < -1e-8) {
                pair[0] = c.geom[0];
                pair[1] = c.geom[1];
                return 0;
            }
        }
    }
    return 1;
}

// Validate each surviving seed against the full collision model, in order.
// Prior solutions were already verified for this exact target and scene.
extern "C" void scan_endpoints(const mjModel *m, mjData *d, const int *ids, int ground, int wrist, int base,
                               const double *tip, const double *goal, const double *xyz, const double *q,
                               int prior, int count, int *status, int *pairs) {
    for (int i = 0; i < count; ++i) {
        const double *a = q + N * i;
        if (i >= prior) {
            for (int k = 0; k < i; ++k)
                if (status[k]) {
                    double dist = 0;
                    for (int j = 0; j < N; ++j)
                        dist = std::max(dist, std::abs(a[j] - q[N * k + j]));
                    if (dist <= 0.5 * mjPI / 180) {
                        status[i] = 0;
                        break;
                    }
                }
            if (!status[i])
                continue;
        }
        status[i] = scan_check(m, d, ids, ground, a, 1, pairs + 2 * i) ? 1 : -1;
        const double *R = d->xmat + 9 * wrist;
        double offset[3];
        mju_mulMatVec3(offset, R, tip);
        V err = vec(d->xpos + 3 * wrist) - vec(d->xpos + 3 * base) + vec(offset) - vec(xyz);
        double trace = 0;
        for (int j = 0; j < 9; ++j)
            trace += R[j] * goal[j];
        if (!(err.dot(err) <= 4e-8 && trace >= 1 + 2 * std::cos(0.02 * mjPI / 180) - 1e-10))
            status[i] = 0;
    }
}
