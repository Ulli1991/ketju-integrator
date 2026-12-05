// Ketju-integrator (MSTAR)
// Copyright (C) 2020-2022 Antti Rantala, Matias Mannerkoski, and contributors.
// Licensed under the GPLv3 license.
// See LICENSE.md or <https://www.gnu.org/licenses/> for details.
// Modified by Ulrich Steinwandel, 2026: rewritten in C++ with Kokkos support (GPU).
// Copyright (C) 2026 Ulrich Steinwandel. Licensed under the GPLv3 license.
//
// C++/Kokkos rewrite of src/integration.c (leapfrog, GBS extrapolation, step control, external tide, softening,
// collision checks), src/mst.c (tree proximity, Prim tree) and src/pn.c (PN accelerations); the differences from
// the C library are listed in kokkos/README.md.

#include "mstar/mstar.hpp"

#include <Kokkos_Core.hpp>
#ifdef MSTAR_HAVE_MPI
#include <mpi.h>
#endif

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "kernels.hpp"
#include "mergers.hpp"

namespace mstar {

using ExecSpace = Kokkos::DefaultExecutionSpace;
using HostExecSpace = Kokkos::DefaultHostExecutionSpace;
using detail::softened_inverse_r;
using detail::softened_inverse_r3;
template <class Exec> struct Engine;

namespace {

constexpr int MAX_ND = 8;     // max_tree_distance supported on the device
constexpr int MAX_K = 16;     // gbs_kmax supported on the device

inline double wall() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Acc4 {
    double x, y, z, u;
    KOKKOS_INLINE_FUNCTION Acc4() : x(0), y(0), z(0), u(0) {}
    KOKKOS_INLINE_FUNCTION Acc4& operator+=(const Acc4& o) {
        x += o.x; y += o.y; z += o.z; u += o.u;
        return *this;
    }
};
struct ErrVal {
    double e0, e1;
    int bad;
    KOKKOS_INLINE_FUNCTION ErrVal() : e0(0), e1(0), bad(0) {}
    KOKKOS_INLINE_FUNCTION ErrVal& operator+=(const ErrVal& o) {
        e0 = e0 > o.e0 ? e0 : o.e0;
        e1 = e1 > o.e1 ? e1 : o.e1;
        bad |= o.bad;
        return *this;
    }
};
// both error measures of a step: c relative to each component, v relative to the norm of its 3-vector
struct ErrVal2 {
    double c0, c1, v0, v1;
    int bad;
    KOKKOS_INLINE_FUNCTION ErrVal2() : c0(0), c1(0), v0(0), v1(0), bad(0) {}
    KOKKOS_INLINE_FUNCTION ErrVal2& operator+=(const ErrVal2& o) {
        c0 = c0 > o.c0 ? c0 : o.c0;
        c1 = c1 > o.c1 ? c1 : o.c1;
        v0 = v0 > o.v0 ? v0 : o.v0;
        v1 = v1 > o.v1 ? v1 : o.v1;
        bad |= o.bad;
        return *this;
    }
};

}  // namespace
}  // namespace mstar

namespace Kokkos {
template <> struct reduction_identity<mstar::Acc4> {
    KOKKOS_FORCEINLINE_FUNCTION static mstar::Acc4 sum() { return mstar::Acc4(); }
};
template <> struct reduction_identity<mstar::ErrVal> {
    KOKKOS_FORCEINLINE_FUNCTION static mstar::ErrVal sum() { return mstar::ErrVal(); }
};
template <> struct reduction_identity<mstar::ErrVal2> {
    KOKKOS_FORCEINLINE_FUNCTION static mstar::ErrVal2 sum() { return mstar::ErrVal2(); }
};
}  // namespace Kokkos

namespace mstar {

enum { S_TIME = 0, S_B = 1, S_T = 2, S_U = 3, S_W = 4, S_BP = 5, NSCAL = 6 };
enum { R_POS = 0, R_VEL = 3, R_AUX = 6 };

// All device data of one group. Slots: GBS rows 0..kmax-1, then two state slots (current = "base" = KETJU's state
// backup, and the candidate built from the extrapolated row), whose roles swap on an accepted step.
template <class Exec>
struct DevT {
    using Mem = typename Exec::memory_space;
    template <class T> using V = Kokkos::View<T, Kokkos::LayoutRight, Mem>;
    using Team = typename Kokkos::TeamPolicy<Exec>::member_type;

    int N = 0, E = 0, Npn = 0, Nd = 2, root = 0, nvars = 0, kmax = 10;
    unsigned flags = 0;
    double G = 1, c = 1;
    V<double*> mass;
    V<int*> parent, etp, level, path_off, path_edge, ehi, elo;
    V<int*> prox_off, prox_nbr, prox_len;           // sparse MST proximity table (j <= Nd edges from i)
    V<int**> prox_ep;                               // (prox_tot, MAX_ND): signed edge encoding (+(e+1) or -(e+1))
    V<double**> scal, root_s;                       // (slots, 4), (slots, 9)
    V<double***> epos, evel, eaux;                  // (slots, E, 3)
    V<double**> posx, posy, posz;                   // (slots, N) SoA Cartesian coords for SIMD/coalesced force loops
    V<double***> pos, vel, acc;                     // (slots, N, 3)
    V<double**> u;                                  // (slots, N)
    V<double***> spin, aspin, sder;                 // (slots, max(Npn, 1), 3)
    V<double***> accvd, pnv;                        // (slots, N, 3): velocity-dependent acceleration, velocities
    V<double***> aext;                              // (slots, N, 3): extra velocity-independent acceleration
    V<double***> vtmp;                              // (slots, N, 3): new vertex velocities of a sweep
    bool sweep = false;                             // Options::tree_sweep
    V<double**> pert;                               // (n_pert, 10): perturbers m, x0, v, a (x0 + v t + a t^2 / 2)
    int n_pert = 0;
    ExtraForces ex;                                 // extra forces (port of KETJU's extra-force branch)
    bool vi_on = false;                             // velocity-independent extra accelerations (ex.vindep, tide)
    bool track_vi = false;                          // B follows their work
    bool tide = false;                              // external tide a = T x (enable_external_tide)
    double Tt[6] = {};                              // xx, yy, zz, xy, yz, xz
    double soft = 0;                                // star_star_softening
    bool no_ss = false;                             // no_star_star_gravity
    bool ss_mod = false;                            // soft > 0 or no_ss: star-star pairs differ
    int n_sd = 0;                                   // active slowed binaries (0: zero-overhead fast path)
    V<int*> sd_partner;                             // [N] partner body index (-1 if single)
    V<double*> sd_inv_p;                            // [N] 1/kappa_b (1.0 if single)
    V<int*> sd_edge;                                // [N] +(e+1) if ehi(e)==i && elo(e)==j, -(e+1) if swapped, 0 else
    V<int*> sd_a, sd_b, sd_eb;                      // [max(N/2, 1)] binary endpoints and MST edge index (-1 if non-edge)
    V<double*> sd_inv_b;                            // [max(N/2, 1)] 1/kappa_b per slowed binary

    // Relative velocity v_i - v_j of slowed binary member i (partner j) in slot s: read directly from MST edge when
    // connected by a single edge (O(1), no CoM cancellation), else tree proximity path or Cartesian difference.
    KOKKOS_INLINE_FUNCTION double slowdown_relative_velocity_pair(int s, int i, int j, int ed_code, int k) const {
        if (ed_code > 0) return evel(s, ed_code - 1, k);
        if (ed_code < 0) return -evel(s, -ed_code - 1, k);
        int path[MAX_ND], sign[MAX_ND], distance = 0;
        if (prox(i, j, distance, path, sign)) {
            double v = 0;
            for (int l = 0; l < distance; ++l) v += sign[l] * evel(s, path[l], k);
            return v;
        }
        return vel(s, i, k) - vel(s, j, k);
    }
    KOKKOS_INLINE_FUNCTION double slowdown_drift_correction(int s, int i, int k) const {
        if (n_sd == 0) return 0;
        const int j = sd_partner(i);
        if (j < 0) return 0;
        const double mi = mass(i), mj = mass(j);
        const double rel = slowdown_relative_velocity_pair(s, i, j, sd_edge(i), k);
        return (sd_inv_p(i) - 1.0) * (mj / (mi + mj)) * rel;
    }
    int cmode = 0;                                  // collisions: 0 off, 1 stop rule, 2 contact merging (in run)
    bool vdep_on = false;                           // the auxiliary-velocity scheme is used (PN pairs or ex.vdep)
    V<double*> crad;                                // collision radius per body (stop rule or collision_radius)
    V<char*> cbh;                                   // black hole flag per body
    double cc = 0;                                      // c of the collision rule
    bool cmax1 = false;
    V<double**> data;                               // (kmax + 1, nvars + 3); row kmax: extrapolated result;
                                                    // column nvars: B (slowed / LogH work ledger), nvars + 1: W (ext_work),
                                                    // column nvars + 2: B_phys (physical PN + extra work ledger)

    // ---- tree proximity (mst.c: ketju_check_relative_proximity*) ----
    KOKKOS_INLINE_FUNCTION bool prox_nd1(int v1, int v2, int& d, int* path, int* sign) const {
        const int diff = abs(level(v1) - level(v2));
        if (diff == 1) {
            if (parent(v2) == v1) { d = 1; sign[0] = -1; path[0] = etp(v2); return true; }
            if (parent(v1) == v2) { d = 1; sign[0] = +1; path[0] = etp(v1); return true; }
        }
        return false;
    }
    KOKKOS_INLINE_FUNCTION bool prox_nd2(int v1, int v2, int& d, int* path, int* sign) const {
        const int diff = abs(level(v1) - level(v2));
        if (diff == 1) {
            if (parent(v2) == v1) { d = 1; sign[0] = -1; path[0] = etp(v2); return true; }
            if (parent(v1) == v2) { d = 1; sign[0] = +1; path[0] = etp(v1); return true; }
        } else if (diff == 2) {
            if (parent(v2) >= 0 && parent(parent(v2)) == v1) {
                d = 2; sign[0] = -1; sign[1] = -1; path[0] = etp(v2); path[1] = etp(parent(v2)); return true;
            }
            if (parent(v1) >= 0 && parent(parent(v1)) == v2) {
                d = 2; sign[0] = +1; sign[1] = +1; path[0] = etp(v1); path[1] = etp(parent(v1)); return true;
            }
        } else {
            if (parent(v1) == parent(v2)) {
                d = 2; sign[0] = -1; sign[1] = +1; path[0] = etp(v2); path[1] = etp(v1); return true;
            }
        }
        return false;
    }
    KOKKOS_INLINE_FUNCTION bool prox_general(int v1, int v2, int& d, int* path, int* sign) const {
        for (int i = 0; i < Nd; i++) { path[i] = -1000; sign[i] = 0; }
        if (level(v1) == level(v2)) {
            const int halfNd = Nd / 2;
            int pathend[MAX_ND];
            for (int i = 0; i < Nd; i++) pathend[i] = 0;
            for (int i = 0; i < halfNd; i++) {
                sign[i] = +1;
                path[i] = etp(v1);
                pathend[i] = etp(v2);
                v1 = parent(v1);
                v2 = parent(v2);
                if (v1 == v2) {
                    d = 2 * (i + 1);
                    int cc = 0;
                    for (int m = i + 1; m < d; m++) { sign[m] = -1; path[m] = pathend[i - cc]; cc++; }
                    return true;
                }
            }
        } else {
            d = abs(level(v1) - level(v2));
            if (d <= Nd) {
                int lo, hi, s;
                if (level(v1) > level(v2)) { lo = v2; hi = v1; s = +1; } else { lo = v1; hi = v2; s = -1; }
                for (int i = 0; i < d; i++) { path[i] = etp(hi); sign[i] = s; hi = parent(hi); }
                if (lo == hi) return true;
            }
        }
        return false;
    }
    KOKKOS_INLINE_FUNCTION bool prox(int v1, int v2, int& d, int* path, int* sign) const {
        switch (Nd) {
        case 0: return false;
        case 1: return prox_nd1(v1, v2, d, path, sign);
        case 2: return prox_nd2(v1, v2, d, path, sign);
        }
        return prox_general(v1, v2, d, path, sign);
    }

    // Newtonian pair kernel (integration.c force loops): false if the pair does not interact (no_star_star_gravity);
    // invr = 1 / r and Ginvr3 = G / r^3, star-star pairs softened by star_star_softening
    KOKKOS_INLINE_FUNCTION bool pair_kernel(int i, int j, double r2, double& invr, double& Ginvr3) const {
        if (ss_mod && i >= Npn && j >= Npn) {
            if (no_ss) return false;
            const double r = sqrt(r2);
            invr = softened_inverse_r(r, soft);
            Ginvr3 = G * softened_inverse_r3(r, soft);
            if (n_sd > 0 && sd_partner(i) == j) {
                invr *= sd_inv_p(i);
                Ginvr3 *= sd_inv_p(i);
            }
            return true;
        }
        invr = 1. / sqrt(r2);
        Ginvr3 = G * invr * invr * invr;
        if (n_sd > 0 && sd_partner(i) == j) {
            invr *= sd_inv_p(i);
            Ginvr3 *= sd_inv_p(i);
        }
        return true;
    }

    // integration.c separation_and_r2: dr = x_j - x_i (tree path when close in the tree)
    KOKKOS_INLINE_FUNCTION double separation(int s, int i, int j, double* dr) const {
        int path[MAX_ND], sign[MAX_ND], d = 0;
        dr[0] = dr[1] = dr[2] = 0;
        if (abs(level(i) - level(j)) <= Nd && prox(j, i, d, path, sign)) {
            for (int l = 0; l < d; l++) {
                const double sg = sign[l];
                for (int k = 0; k < 3; k++) dr[k] += sg * epos(s, path[l], k);
            }
        } else {
            for (int k = 0; k < 3; k++) dr[k] = pos(s, j, k) - pos(s, i, k);
        }
        return dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2];
    }

    // pn.c particle_separation(_and_relative_velocity): r = x_i - x_j; velocities of PN particles from pnv(s),
    // tree relative velocities from eaux (aux) or evel
    KOKKOS_INLINE_FUNCTION void pn_sep(int s, int i, int j, double* rv) const {
        int path[MAX_ND], sign[MAX_ND], d = 0;
        if (prox(i, j, d, path, sign)) {
            for (int k = 0; k < 3; k++) {
                rv[k] = 0;
                for (int l = 0; l < d; l++) rv[k] += sign[l] * epos(s, path[l], k);
            }
        } else {
            for (int k = 0; k < 3; k++) rv[k] = pos(s, i, k) - pos(s, j, k);
        }
    }
    KOKKOS_INLINE_FUNCTION void pn_sep_vel(int s, int i, int j, double* rv, double* vv, bool aux) const {
        int path[MAX_ND], sign[MAX_ND], d = 0;
        if (prox(i, j, d, path, sign)) {
            for (int k = 0; k < 3; k++) {
                rv[k] = 0;
                vv[k] = 0;
                for (int l = 0; l < d; l++) {
                    rv[k] += sign[l] * epos(s, path[l], k);
                    vv[k] += sign[l] * (aux ? eaux(s, path[l], k) : evel(s, path[l], k));
                }
            }
        } else {
            for (int k = 0; k < 3; k++) {
                rv[k] = pos(s, i, k) - pos(s, j, k);
                vv[k] = pnv(s, i, k) - pnv(s, j, k);
            }
        }
    }

    KOKKOS_INLINE_FUNCTION static double dot(const double* a, const double* b) {
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    }
    KOKKOS_INLINE_FUNCTION static void cross(const double* a, const double* b, double* r) {
        r[0] = a[1] * b[2] - b[1] * a[2];
        r[1] = a[2] * b[0] - b[2] * a[0];
        r[2] = a[0] * b[1] - b[0] * a[1];
    }

    // pn.c compute_PN_acc_single for PN particle i: velocities pnv(s), spins aspin (aux) or spin
    KOKKOS_FUNCTION void pn_single(int s, int i, bool aux) const;

    // vertex coordinates from root + root-to-vertex path sums (integration.c update_pos / update_vel order)
    KOKKOS_INLINE_FUNCTION void vertex_pos(int s, int v) const {
        double x[3] = {root_s(s, R_POS), root_s(s, R_POS + 1), root_s(s, R_POS + 2)};
        for (int p = path_off(v); p < path_off(v + 1); p++) {
            const int e = path_edge(p);
            for (int k = 0; k < 3; k++) x[k] = x[k] + epos(s, e, k);
        }
        for (int k = 0; k < 3; k++) pos(s, v, k) = x[k];
        posx(s, v) = x[0]; posy(s, v) = x[1]; posz(s, v) = x[2];
    }
    // which: R_VEL (physical, into vel or pnv) or R_AUX (into pnv)
    KOKKOS_INLINE_FUNCTION void vertex_vel(int s, int v, int which, double* out) const {
        double x[3] = {root_s(s, which), root_s(s, which + 1), root_s(s, which + 2)};
        for (int p = path_off(v); p < path_off(v + 1); p++) {
            const int e = path_edge(p);
            for (int k = 0; k < 3; k++) x[k] = x[k] + (which == R_AUX ? eaux(s, e, k) : evel(s, e, k));
        }
        for (int k = 0; k < 3; k++) out[k] = x[k];
    }

    // The vertex coordinates of vertex_pos / vertex_vel for all vertices by one sweep over the edges, which are in
    // Prim order (the lower end elo of an edge is the root or the upper end of an earlier edge): x_v = x_parent + edge
    // repeats the additions of the root-to-vertex path sum in the same order, so the values are bitwise the same.
    // Serial (one member of the team): O(N) instead of O(N depth).
    KOKKOS_INLINE_FUNCTION void sweep_pos(int s) const {
        const double rx = root_s(s, R_POS), ry = root_s(s, R_POS + 1), rz = root_s(s, R_POS + 2);
        pos(s, root, 0) = rx; pos(s, root, 1) = ry; pos(s, root, 2) = rz;
        posx(s, root) = rx; posy(s, root) = ry; posz(s, root) = rz;
        for (int e = 0; e < E; e++) {
            const int v = ehi(e), q = elo(e);
            const double vx = pos(s, q, 0) + epos(s, e, 0);
            const double vy = pos(s, q, 1) + epos(s, e, 1);
            const double vz = pos(s, q, 2) + epos(s, e, 2);
            pos(s, v, 0) = vx; pos(s, v, 1) = vy; pos(s, v, 2) = vz;
            posx(s, v) = vx; posy(s, v) = vy; posz(s, v) = vz;
        }
    }
    KOKKOS_INLINE_FUNCTION void sweep_vel(int s, const V<double***>& out) const {
        for (int k = 0; k < 3; k++) out(s, root, k) = root_s(s, R_VEL + k);
        for (int e = 0; e < E; e++) {
            const int v = ehi(e), q = elo(e);
            for (int k = 0; k < 3; k++) out(s, v, k) = out(s, q, k) + evel(s, e, k);
        }
    }

    // ---- team building blocks ----
    KOKKOS_INLINE_FUNCTION void team_copy(const Team& t, int from, int to) const {
        Kokkos::parallel_for(Kokkos::TeamThreadRange(t, (int)NSCAL), [&](int q) { scal(to, q) = scal(from, q); });
        Kokkos::parallel_for(Kokkos::TeamThreadRange(t, 9), [&](int q) { root_s(to, q) = root_s(from, q); });
        Kokkos::parallel_for(Kokkos::TeamThreadRange(t, E), [&](int e) {
            for (int k = 0; k < 3; k++) { epos(to, e, k) = epos(from, e, k); evel(to, e, k) = evel(from, e, k); }
        });
        Kokkos::parallel_for(Kokkos::TeamThreadRange(t, N), [&](int i) {
            for (int k = 0; k < 3; k++) { pos(to, i, k) = pos(from, i, k); vel(to, i, k) = vel(from, i, k); }
            posx(to, i) = posx(from, i); posy(to, i) = posy(from, i); posz(to, i) = posz(from, i);
        });
        Kokkos::parallel_for(Kokkos::TeamThreadRange(t, Npn), [&](int i) {
            for (int k = 0; k < 3; k++) spin(to, i, k) = spin(from, i, k);
        });
        t.team_barrier();
    }
    // set_auxiliary_variables
    KOKKOS_INLINE_FUNCTION void team_set_aux(const Team& t, int s) const {
        Kokkos::parallel_for(Kokkos::TeamThreadRange(t, E), [&](int e) {
            for (int k = 0; k < 3; k++) eaux(s, e, k) = evel(s, e, k);
        });
        Kokkos::parallel_for(Kokkos::TeamThreadRange(t, 3), [&](int k) { root_s(s, R_AUX + k) = root_s(s, R_VEL + k); });
        Kokkos::parallel_for(Kokkos::TeamThreadRange(t, Npn), [&](int i) {
            for (int k = 0; k < 3; k++) aspin(s, i, k) = spin(s, i, k);
        });
        t.team_barrier();
    }
    KOKKOS_INLINE_FUNCTION double team_T(const Team& t, int s) const {
        double T = 0;
        Kokkos::parallel_reduce(Kokkos::TeamThreadRange(t, N), [&](int i, double& sum) {
            double v2 = 0;
            for (int k = 0; k < 3; k++) v2 += vel(s, i, k) * vel(s, i, k);
            sum += 0.5 * mass(i) * v2;
        }, T);
        if (n_sd > 0) {
            double dT = 0;
            Kokkos::parallel_reduce(Kokkos::TeamThreadRange(t, n_sd), [&](int b, double& sum) {
                const int ia = sd_a(b), ib = sd_b(b), eb = sd_eb(b);
                double rel2 = 0;
                for (int k = 0; k < 3; k++) {
                    const double dv = eb >= 0 ? evel(s, eb, k) : slowdown_relative_velocity_pair(s, ia, ib, 0, k);
                    rel2 += dv * dv;
                }
                const double ma = mass(ia), mb = mass(ib);
                sum += (sd_inv_b(b) - 1.0) * 0.5 * ma * mb / (ma + mb) * rel2;
            }, dT);
            T += dT;
        }
        return T;
    }
    KOKKOS_INLINE_FUNCTION void team_drift(const Team& t, int s, double ds) const {
        const double T = team_T(t, s);
        const double dt = ds / (T + scal(s, S_B));
        t.team_barrier();
        Kokkos::single(Kokkos::PerTeam(t), [&]() {
            scal(s, S_T) = T;
            scal(s, S_TIME) += dt;
            for (int k = 0; k < 3; k++) {
                double v = root_s(s, R_VEL + k);
                if (n_sd > 0) v += slowdown_drift_correction(s, root, k);
                root_s(s, R_POS + k) += dt * v;
            }
        });
        Kokkos::parallel_for(Kokkos::TeamThreadRange(t, E), [&](int e) {
            for (int k = 0; k < 3; k++) {
                double v = evel(s, e, k);
                if (n_sd > 0) {
                    const int hi = ehi(e), lo = elo(e);
                    // For an internal binary edge, compute v/kappa directly. The
                    // subtractive form cancels nearly equal Cartesian quantities.
                    if (sd_partner(hi) == lo)
                        v *= sd_inv_p(hi);
                    else
                        v += slowdown_drift_correction(s, hi, k) - slowdown_drift_correction(s, lo, k);
                }
                epos(s, e, k) += dt * v;
            }
        });
        t.team_barrier();
        if (sweep) Kokkos::single(Kokkos::PerTeam(t), [&]() { sweep_pos(s); });
        else Kokkos::parallel_for(Kokkos::TeamThreadRange(t, N), [&](int v) { vertex_pos(s, v); });
        t.team_barrier();
    }
    // forces of slot s inside one team (small N): acc and u_i = sum_{j>i} m_j / r_ij, U = G sum_i m_i u_i
    KOKKOS_INLINE_FUNCTION void team_force(const Team& t, int s) const {
        Kokkos::parallel_for(Kokkos::TeamThreadRange(t, N), [&](int i) {
            double a[3] = {0, 0, 0}, ui = 0;
            const double xi0 = posx(s, i), xi1 = posy(s, i), xi2 = posz(s, i);
            const int pbeg = prox_off(i), pend = prox_off(i + 1);
            int p = pbeg;
            for (int j = 0; j < N; j++) {
                if (j == i) continue;
                double dr[3], r2;
                while (p < pend && prox_nbr(p) < j) p++;
                if (p < pend && prox_nbr(p) == j) {
                    const int d = prox_len(p);
                    double d0 = 0, d1 = 0, d2 = 0;
                    for (int l = 0; l < d; l++) {
                        const int code = prox_ep(p, l);
                        const int e = (code > 0 ? code : -code) - 1;
                        const double sg = code > 0 ? 1.0 : -1.0;
                        d0 += sg * epos(s, e, 0); d1 += sg * epos(s, e, 1); d2 += sg * epos(s, e, 2);
                    }
                    dr[0] = d0; dr[1] = d1; dr[2] = d2;
                    r2 = d0 * d0 + d1 * d1 + d2 * d2;
                    p++;
                } else {
                    const double d0 = posx(s, j) - xi0, d1 = posy(s, j) - xi1, d2 = posz(s, j) - xi2;
                    dr[0] = d0; dr[1] = d1; dr[2] = d2;
                    r2 = d0 * d0 + d1 * d1 + d2 * d2;
                }
                double invr, Ginvr3;
                if (!pair_kernel(i, j, r2, invr, Ginvr3)) continue;
                const double mj = mass(j);
                if (j > i) ui += mj * invr;
                for (int k = 0; k < 3; k++) a[k] += mj * (dr[k] * Ginvr3);
            }
            extra_vindep(s, i, a);
            for (int k = 0; k < 3; k++) acc(s, i, k) = a[k];
            u(s, i) = ui;
        });
        t.team_barrier();
        team_U(t, s);
    }
    KOKKOS_INLINE_FUNCTION void team_U(const Team& t, int s) const {
        double U = 0;
        Kokkos::parallel_reduce(Kokkos::TeamThreadRange(t, N), [&](int i, double& sum) {
            sum += G * mass(i) * u(s, i);
        }, U);
        t.team_barrier();
        Kokkos::single(Kokkos::PerTeam(t), [&]() { scal(s, S_U) = U; });
        t.team_barrier();
    }
    // Extra velocity-independent acceleration of body i of slot s added to a (KETJU extra-force branch:
    // extra_vindep_force, applied after the Newtonian forces): a += A (x - x0) + sum_k -G M_k (x - X_k) / (|x - X_k|^2
    // + eps^2)^(3/2)
    KOKKOS_INLINE_FUNCTION void extra_vindep(int s, int i, double* a) const {
        if (!vi_on) return;
        double e[3] = {0, 0, 0};
        if (tide) {   // integration.c external_tide: a = T x in the system's frame
            const double xi[3] = {pos(s, i, 0), pos(s, i, 1), pos(s, i, 2)};
            const double T[3][3] = {{Tt[0], Tt[3], Tt[5]}, {Tt[3], Tt[1], Tt[4]}, {Tt[5], Tt[4], Tt[2]}};
            for (int k = 0; k < 3; k++) e[k] = T[k][0] * xi[0] + T[k][1] * xi[1] + T[k][2] * xi[2];
        }
        if (ex.vindep) {
            double x[3] = {pos(s, i, 0) - ex.x0[0], pos(s, i, 1) - ex.x0[1], pos(s, i, 2) - ex.x0[2]};
            for (int r = 0; r < 3; r++) e[r] += ex.A[3 * r] * x[0] + ex.A[3 * r + 1] * x[1] + ex.A[3 * r + 2] * x[2];
        }
        for (int q = 0; q < ex.n_pm; q++) {
            double d[3], d2 = ex.pm_eps2;
            for (int k = 0; k < 3; k++) { d[k] = pos(s, i, k) - ex.pm_x[q][k]; d2 += d[k] * d[k]; }
            const double f = -G * ex.pm_m[q] / (d2 * sqrt(d2));
            for (int k = 0; k < 3; k++) e[k] += f * d[k];
        }
        if (n_pert > 0) {   // perturbers on straight lines x_k(t) = x_k0 + v_k t (t from the start of the call)
            const double tt = scal(s, S_TIME);
            for (int q = 0; q < n_pert; q++) {
                double d[3], d2 = ex.pm_eps2;
                for (int k = 0; k < 3; k++) {
                    d[k] = pos(s, i, k) - (pert(q, 1 + k) + tt * (pert(q, 4 + k) + 0.5 * tt * pert(q, 7 + k)));
                    d2 += d[k] * d[k];
                }
                const double f = -G * pert(q, 0) / (d2 * sqrt(d2));
                for (int k = 0; k < 3; k++) e[k] += f * d[k];
            }
        }
        for (int k = 0; k < 3; k++) { a[k] += e[k]; aext(s, i, k) = e[k]; }
    }
    // mass-weighted mean of the extra velocity-independent acceleration (ExtraForces::remove_mean: the group's c.o.m.
    // is moved outside, by the host's c.o.m. kicks; only the root kick sees the mean, edges take differences)
    KOKKOS_INLINE_FUNCTION void team_ext_mean(const Team& t, int s, double* am) const {
        am[0] = am[1] = am[2] = 0;
        if (!(vi_on && ex.remove_mean)) return;
        double M = 0, a0 = 0, a1 = 0, a2 = 0;
        Kokkos::parallel_reduce(Kokkos::TeamThreadRange(t, N), [&](int i, double& m) { m += mass(i); }, M);
        Kokkos::parallel_reduce(Kokkos::TeamThreadRange(t, N), [&](int i, double& a) { a += mass(i) * aext(s, i, 0); }, a0);
        Kokkos::parallel_reduce(Kokkos::TeamThreadRange(t, N), [&](int i, double& a) { a += mass(i) * aext(s, i, 1); }, a1);
        Kokkos::parallel_reduce(Kokkos::TeamThreadRange(t, N), [&](int i, double& a) { a += mass(i) * aext(s, i, 2); }, a2);
        am[0] = a0 / M; am[1] = a1 / M; am[2] = a2 / M;
    }
    // velocity-dependent accelerations (PN, extra) with velocities and spins physical or auxiliary (aux)
    KOKKOS_INLINE_FUNCTION void team_pn_acc(const Team& t, int s, bool aux) const {
        // velocities (update_vel(PHYSICAL / AUXILIARY), restricted to the PN particles without extra forces)
        const int nv = ex.vdep ? N : Npn;
        Kokkos::parallel_for(Kokkos::TeamThreadRange(t, nv), [&](int i) {
            double v[3];
            vertex_vel(s, i, aux ? R_AUX : R_VEL, v);
            for (int k = 0; k < 3; k++) pnv(s, i, k) = v[k];
        });
        t.team_barrier();
        if (flags != 0) Kokkos::parallel_for(Kokkos::TeamThreadRange(t, Npn), [&](int i) { pn_single(s, i, aux); });
        else Kokkos::parallel_for(Kokkos::TeamThreadRange(t, Npn), [&](int i) {
            for (int k = 0; k < 3; k++) { accvd(s, i, k) = 0; sder(s, i, k) = 0; }
        });
        if (ex.vdep) {   // extra_vdep_force: a += D v for every body (after the PN part)
            t.team_barrier();
            Kokkos::parallel_for(Kokkos::TeamThreadRange(t, N), [&](int i) {
                double a[3];
                for (int r = 0; r < 3; r++) a[r] = i < Npn ? accvd(s, i, r) : 0.0;
                for (int r = 0; r < 3; r++)
                    a[r] += ex.D[3 * r] * pnv(s, i, 0) + ex.D[3 * r + 1] * pnv(s, i, 1) + ex.D[3 * r + 2] * pnv(s, i, 2);
                for (int r = 0; r < 3; r++) accvd(s, i, r) = a[r];
            });
        }
        t.team_barrier();
    }
    KOKKOS_INLINE_FUNCTION double eacc_vd(int s, int e, int k) const {
        const int hi = ehi(e), lo = elo(e);
        return accvd(s, hi, k) - accvd(s, lo, k);
    }
    // integration.c auxiliary_kick (into eaux) / physical_kick (into evel)
    KOKKOS_INLINE_FUNCTION void team_pn_subkick(const Team& t, int s, double dt, bool physical, const double* am) const {
        team_pn_acc(t, s, physical);
        if (physical) {
            Kokkos::single(Kokkos::PerTeam(t), [&]() {
                double dB = 0;
                const int nb = ex.vdep ? N : Npn;
                for (int i = 0; i < nb; i++)
                    for (int k = 0; k < 3; k++) dB += mass(i) * pnv(s, i, k) * accvd(s, i, k);
                scal(s, S_B) -= dB * dt;
                scal(s, S_BP) -= dB * dt;
            });
        }
        Kokkos::parallel_for(Kokkos::TeamThreadRange(t, E), [&](int e) {
            const int hi = ehi(e), lo = elo(e);
            for (int k = 0; k < 3; k++) {
                const double a = (acc(s, hi, k) - acc(s, lo, k)) + eacc_vd(s, e, k);
                if (physical) evel(s, e, k) += dt * a; else eaux(s, e, k) += dt * a;
            }
        });
        Kokkos::single(Kokkos::PerTeam(t), [&]() {
            for (int k = 0; k < 3; k++) {
                const double a = (acc(s, root, k) - am[k]) + accvd(s, root, k);
                if (physical) root_s(s, R_VEL + k) += dt * a; else root_s(s, R_AUX + k) += dt * a;
            }
        });
        Kokkos::parallel_for(Kokkos::TeamThreadRange(t, Npn), [&](int i) {
            for (int k = 0; k < 3; k++) {
                if (physical) spin(s, i, k) += dt * sder(s, i, k); else aspin(s, i, k) += dt * sder(s, i, k);
            }
        });
        t.team_barrier();
    }
    // integration.c kick (forces of slot s already computed)
    KOKKOS_INLINE_FUNCTION void team_kick(const Team& t, int s, double ds) const {
        const double dt = ds / scal(s, S_U);
        double am[3];
        team_ext_mean(t, s, am);
        if (vdep_on) {
            team_pn_subkick(t, s, dt / 2, false, am);
            team_pn_subkick(t, s, dt, true, am);
            team_pn_subkick(t, s, dt / 2, false, am);
        } else {
            Kokkos::parallel_for(Kokkos::TeamThreadRange(t, E), [&](int e) {
                const int hi = ehi(e), lo = elo(e);
                for (int k = 0; k < 3; k++) evel(s, e, k) += dt * (acc(s, hi, k) - acc(s, lo, k));
            });
            Kokkos::single(Kokkos::PerTeam(t), [&]() {
                for (int k = 0; k < 3; k++) root_s(s, R_VEL + k) += dt * (acc(s, root, k) - am[k]);
            });
            t.team_barrier();
        }
        if (track_vi) {
            // B follows the change of T_sd under the extra velocity-independent kick, sum m v_drift(v_mid) . a_ext dt,
            // so T_sd + B = U_sd stays consistent across GBS substeps; S_W tracks the physical work sum m v_mid . a_ext dt.
            if (sweep) {
                Kokkos::single(Kokkos::PerTeam(t), [&]() { sweep_vel(s, vtmp); });
                t.team_barrier();
            }
            if (n_sd == 0) {
                double w = 0;
                Kokkos::parallel_reduce(Kokkos::TeamThreadRange(t, N), [&](int v, double& sum) {
                    double x[3];
                    if (sweep) { for (int k = 0; k < 3; k++) x[k] = vtmp(s, v, k); }
                    else vertex_vel(s, v, R_VEL, x);
                    for (int k = 0; k < 3; k++) {
                        sum += mass(v) * 0.5 * (vel(s, v, k) + x[k]) * (aext(s, v, k) - am[k]);
                        vel(s, v, k) = x[k];
                    }
                }, w);
                t.team_barrier();
                Kokkos::single(Kokkos::PerTeam(t), [&]() { scal(s, S_B) -= w * dt; scal(s, S_BP) -= w * dt; scal(s, S_W) += w * dt; });
                t.team_barrier();
                return;
            }
            double w_phys = 0, dw_sd = 0;
            Kokkos::parallel_reduce(Kokkos::TeamThreadRange(t, N), [&](int v, double& sum) {
                double x[3];
                if (sweep) { for (int k = 0; k < 3; k++) x[k] = vtmp(s, v, k); }
                else vertex_vel(s, v, R_VEL, x);
                for (int k = 0; k < 3; k++) {
                    sum += mass(v) * 0.5 * (vel(s, v, k) + x[k]) * (aext(s, v, k) - am[k]);
                    vtmp(s, v, k) = x[k];
                }
            }, w_phys);
            t.team_barrier();
            Kokkos::parallel_reduce(Kokkos::TeamThreadRange(t, n_sd), [&](int b, double& sum) {
                const int ia = sd_a(b), ib = sd_b(b);
                const double mu = mass(ia) * mass(ib) / (mass(ia) + mass(ib));
                const double fac = sd_inv_b(b) - 1.0;
                for (int k = 0; k < 3; k++) {
                    const double dv_old = vel(s, ia, k) - vel(s, ib, k);
                    const double dv_new = vtmp(s, ia, k) - vtmp(s, ib, k);
                    const double da_ext = aext(s, ia, k) - aext(s, ib, k);
                    sum += fac * mu * 0.5 * (dv_old + dv_new) * da_ext;
                }
            }, dw_sd);
            t.team_barrier();
            Kokkos::parallel_for(Kokkos::TeamThreadRange(t, N), [&](int v) {
                for (int k = 0; k < 3; k++) vel(s, v, k) = vtmp(s, v, k);
            });
            Kokkos::single(Kokkos::PerTeam(t), [&]() {
                scal(s, S_B) -= (w_phys + dw_sd) * dt;
                scal(s, S_BP) -= w_phys * dt;
                scal(s, S_W) += w_phys * dt;
            });
            t.team_barrier();
            return;
        }
        if (sweep) Kokkos::single(Kokkos::PerTeam(t), [&]() { sweep_vel(s, vel); });
        else Kokkos::parallel_for(Kokkos::TeamThreadRange(t, N), [&](int v) {
            double x[3];
            vertex_vel(s, v, R_VEL, x);
            for (int k = 0; k < 3; k++) vel(s, v, k) = x[k];
        });
        t.team_barrier();
    }
    // store_gbs_data for 0-based row ri (data row ri)
    KOKKOS_INLINE_FUNCTION void team_pack(const Team& t, int s, int ri) const {
        Kokkos::single(Kokkos::PerTeam(t), [&]() {
            data(ri, 0) = scal(s, S_TIME);
            for (int q = 0; q < 6; q++) data(ri, 1 + q) = root_s(s, q);
        });
        Kokkos::parallel_for(Kokkos::TeamThreadRange(t, E), [&](int e) {
            for (int k = 0; k < 3; k++) {
                data(ri, 7 + 3 * e + k) = epos(s, e, k);
                data(ri, 7 + 3 * E + 3 * e + k) = evel(s, e, k);
            }
        });
        Kokkos::parallel_for(Kokkos::TeamThreadRange(t, Npn), [&](int i) {
            for (int k = 0; k < 3; k++) data(ri, 7 + 6 * E + 3 * i + k) = spin(s, i, k);
        });
        Kokkos::single(Kokkos::PerTeam(t), [&]() {
            data(ri, nvars) = scal(s, S_B);
            data(ri, nvars + 1) = scal(s, S_W);
            data(ri, nvars + 2) = scal(s, S_BP);
        });
        t.team_barrier();
    }
    // update_system_from_gbs_result: data row `row` into slot s, then into_Cartesian_from_MST
    KOKKOS_INLINE_FUNCTION void team_unpack(const Team& t, int s, int row) const {
        Kokkos::single(Kokkos::PerTeam(t), [&]() {
            scal(s, S_TIME) = data(row, 0);
            scal(s, S_W) = 0;   // the work counters restart at every step
            scal(s, S_BP) = 0;
            for (int q = 0; q < 6; q++) root_s(s, q) = data(row, 1 + q);
        });
        Kokkos::parallel_for(Kokkos::TeamThreadRange(t, E), [&](int e) {
            for (int k = 0; k < 3; k++) {
                epos(s, e, k) = data(row, 7 + 3 * e + k);
                evel(s, e, k) = data(row, 7 + 3 * E + 3 * e + k);
            }
        });
        Kokkos::parallel_for(Kokkos::TeamThreadRange(t, Npn), [&](int i) {
            for (int k = 0; k < 3; k++) spin(s, i, k) = data(row, 7 + 6 * E + 3 * i + k);
        });
        t.team_barrier();
        if (sweep) Kokkos::single(Kokkos::PerTeam(t), [&]() { sweep_pos(s); sweep_vel(s, vel); });
        else Kokkos::parallel_for(Kokkos::TeamThreadRange(t, N), [&](int v) {
            vertex_pos(s, v);
            double x[3];
            vertex_vel(s, v, R_VEL, x);
            for (int k = 0; k < 3; k++) vel(s, v, k) = x[k];
        });
        t.team_barrier();
    }

    // Contact collision of non-PN pair i < j (collision_radius; bh_mergers.c ketju_do_star_collisions) in slot s,
    // with the pericentre test against slot s_prev (the last accepted state; < 0: contact only)
    KOKKOS_INLINE_FUNCTION bool pair_contact(int s, int s_prev, int i, int j) const {
        if (i < Npn || !(crad(i) > 0) || !(crad(j) > 0)) return false;
        double dr[3], dv[3], rvp = 0;
        for (int k = 0; k < 3; k++) {
            dr[k] = pos(s, j, k) - pos(s, i, k);
            dv[k] = vel(s, j, k) - vel(s, i, k);
            if (s_prev >= 0) rvp += (pos(s_prev, j, k) - pos(s_prev, i, k)) * (vel(s_prev, j, k) - vel(s_prev, i, k));
        }
        const double dtc = s_prev >= 0 ? scal(s, S_TIME) - scal(s_prev, S_TIME) : 0.0;
        return detail::star_contact(dr, dv, mass(i), mass(j), G, crad(i) + crad(j), s_prev >= 0, rvp, dtc);
    }

    // Collision test of the stop rule (StopCollisions) for pair i < j in slot s: separation inside the collision
    // distance, or approaching with osculating pericentre inside it and the pericentre reached within dt_step.
    // Returns true with rsep (the separation, or the osculating pericentre), rc and type.
    KOKKOS_INLINE_FUNCTION bool pair_collides(int s, int i, int j, double dt_step, double& rsep, double& rc,
                                              int& type) const {
        rc = detail::collision_distance(cbh(i) != 0, mass(i), crad(i), cbh(j) != 0, mass(j), crad(j), G, cc, cmax1, type);
        if (!(rc > 0)) return false;
        double dx[3], dv[3], r2 = 0, v2 = 0, rv = 0;
        for (int k = 0; k < 3; k++) {
            dx[k] = pos(s, j, k) - pos(s, i, k);
            dv[k] = vel(s, j, k) - vel(s, i, k);
            r2 += dx[k] * dx[k]; v2 += dv[k] * dv[k]; rv += dx[k] * dv[k];
        }
        const double r = sqrt(r2);
        if (r < rc) { rsep = r; return true; }
        if (rv >= 0 || !(dt_step > 0)) return false;
        const double mu = G * (mass(i) + mass(j));
        double h[3];
        cross(dx, dv, h);
        const double h2 = dot(h, h);
        const double eps = 0.5 * v2 - mu / r;
        const double e = sqrt(fmax(0.0, 1.0 + 2.0 * eps * h2 / (mu * mu)));
        const double rp = h2 / (mu * (1.0 + e));
        if (!(rp < rc)) return false;
        // time to the pericentre on the osculating orbit
        double tp;
        if (fabs(e - 1.0) < 1e-8) {
            tp = sqrt(2.0) / (3.0 * sqrt(mu)) * (r + 2.0 * rp) * sqrt(fmax(r - rp, 0.0));
        } else if (eps < 0) {
            const double a = -mu / (2.0 * eps), n = sqrt(mu / (a * a * a));
            const double cE = fmin(1.0, fmax(-1.0, (1.0 - r / a) / e));
            const double EE = acos(cE);
            tp = (EE - e * sin(EE)) / n;
        } else {
            const double a = -mu / (2.0 * eps), n = sqrt(mu / (-a * a * a));
            const double chF = fmax(1.0, (1.0 - r / a) / e);
            const double F = acosh(chF);
            tp = (e * sinh(F) - F) / n;
        }
        if (tp > dt_step) return false;
        rsep = rp;
        return true;
    }
};

// pn.c compute_PN_acc_single (Thorne & Hartle 1985 1PN + spin; Blanchet 2014 2-3.5PN, binary terms)
template <class Exec>
KOKKOS_FUNCTION void DevT<Exec>::pn_single(int s, int i, bool aux) const {
    double a_out[3] = {0, 0, 0}, sd_out[3] = {0, 0, 0};
    const int Np = Npn;
    const double G2 = G * G, G3 = G2 * G, G4 = G2 * G2;
    const double c2 = c * c, c4 = c2 * c2, c5 = c * c4, c6 = c4 * c2, c7 = c * c6;
    const double pi2 = M_PI * M_PI;
    auto S = [&](int p, int k) { return aux ? aspin(s, p, k) : spin(s, p, k); };
    auto V = [&](int p, int k) { return pnv(s, p, k); };
    const double mi = mass(i), mi2 = mi * mi;
    double spi[3] = {S(i, 0), S(i, 1), S(i, 2)};
    double veli[3] = {V(i, 0), V(i, 1), V(i, 2)};
    const double Si2 = dot(spi, spi);
    const double vi2 = dot(veli, veli);
    for (int j = 0; j < Np; ++j) {
        if (j == i) continue;
        double rv_ij[3], nv_ij[3], vv_ij[3];
        pn_sep_vel(s, i, j, rv_ij, vv_ij, aux);
        const double rij = sqrt(dot(rv_ij, rv_ij));
        for (int k = 0; k < 3; k++) nv_ij[k] = rv_ij[k] / rij;
        const double rij2 = rij * rij, rij3 = rij2 * rij, rij4 = rij3 * rij;
        const double mj = mass(j), mj2 = mj * mj, mj3 = mj2 * mj;
        double velj[3] = {V(j, 0), V(j, 1), V(j, 2)};
        double spj[3] = {S(j, 0), S(j, 1), S(j, 2)};
        const double vivj = dot(veli, velj);
        const double vj2 = dot(velj, velj);
        const double vj4 = vj2 * vj2;
        const double vij2 = dot(vv_ij, vv_ij);
        const double vjnij = dot(velj, nv_ij);
        const double vjnij2 = vjnij * vjnij;
        const double vjnij4 = vjnij2 * vjnij2;
        const double vinij = dot(veli, nv_ij);
        const double vinij2 = vinij * vinij;
        const double vijnij = dot(vv_ij, nv_ij);

        if (flags & PN_1_0) {
            double nij_factor = vi2 + 2. * vj2 - 4. * vivj - 1.5 * vjnij2;
            if (flags & PN_THREEBODY) {
                for (int k = 0; k < Np; ++k) {
                    const double mk = mass(k);
                    if (k != i) {
                        double rv_ik[3];
                        pn_sep(s, i, k, rv_ik);
                        const double rik = sqrt(dot(rv_ik, rv_ik));
                        nij_factor -= 4. * G * mk / rik;
                    }
                    if (k != j) {
                        double rv_jk[3], nv_jk[3];
                        pn_sep(s, j, k, rv_jk);
                        const double rjk = sqrt(dot(rv_jk, rv_jk));
                        for (int l = 0; l < 3; l++) nv_jk[l] = rv_jk[l] / rjk;
                        nij_factor -= G * mk / rjk * (1. - .5 * rij / rjk * dot(nv_ij, nv_jk));
                        for (int l = 0; l < 3; ++l) a_out[l] -= 3.5 * nv_jk[l] * G2 * mj * mk / (rij * rjk * rjk * c2);
                    }
                }
            } else {
                nij_factor -= 4. * G * mj / rij;
                nij_factor -= 5. * G * mi / rij;
            }
            nij_factor *= -G * mj / (rij2 * c2);
            const double vij_factor = G * mj / (rij2 * c2) * (4. * vijnij + vjnij);
            for (int l = 0; l < 3; ++l) a_out[l] += nij_factor * nv_ij[l] + vij_factor * vv_ij[l];
        }

        if (flags & PN_SPIN_ALL) {
            const double nijSj = dot(nv_ij, spj);
            if (flags & PN_1_5_SPIN) {
                double Sjxnij[3], Sixnij[3], Sjxvij[3], Sixvij[3];
                cross(spj, nv_ij, Sjxnij);
                cross(spi, nv_ij, Sixnij);
                cross(spj, vv_ij, Sjxvij);
                cross(spi, vv_ij, Sixvij);
                const double factor = G / (c2 * mi * rij3);
                for (int l = 0; l < 3; ++l) {
                    a_out[l] += factor * (6. * nv_ij[l] * (mi * dot(Sjxnij, vv_ij) + mj * dot(Sixnij, vv_ij))
                                          + 4. * mi * Sjxvij[l] + 3. * mj * Sixvij[l]
                                          - vijnij * (6. * mi * Sjxnij[l] + 3. * mj * Sixnij[l]));
                }
            }
            if (flags & PN_2_0_SPIN) {
                const double SiSj = dot(spi, spj);
                const double nijSi = dot(nv_ij, spi);
                const double Sj2 = dot(spj, spj);
                const double factor = G / (c2 * mi * rij4);
                for (int l = 0; l < 3; ++l) {
                    a_out[l] += factor * (nv_ij[l] * (-3. * SiSj + 15. * nijSi * nijSj) - 3. * spi[l] * nijSj
                                          - 3. * spj[l] * nijSi);
                    a_out[l] += factor * (mi / mj * ((-1.5 * Sj2 + 7.5 * nijSj * nijSj) * nv_ij[l] - 3. * nijSj * spj[l])
                                          + mj / mi * ((-1.5 * Si2 + 7.5 * nijSi * nijSi) * nv_ij[l]
                                                       - 3. * nijSi * spi[l]));
                }
            }
            if (flags & PN_SPIN_EVOL) {
                const double nijSi = dot(nv_ij, spi);
                double buffer[3];
                double factor = G / (c2 * rij3);
                for (int l = 0; l < 3; ++l) buffer[l] = factor * (-spj[l] + 3. * nv_ij[l] * nijSj);
                double v_diff[3], v_diffxnij[3];
                for (int l = 0; l < 3; ++l) v_diff[l] = 2. * velj[l] - 1.5 * veli[l];
                cross(v_diff, nv_ij, v_diffxnij);
                factor = G * mj / (c2 * rij2);
                for (int l = 0; l < 3; ++l) buffer[l] += factor * v_diffxnij[l];
                factor = 3 * G * mj / (rij3 * mi * c2) * nijSi;
                for (int l = 0; l < 3; ++l) buffer[l] += factor * nv_ij[l];
                double sder_l[3];
                cross(buffer, spi, sder_l);
                for (int l = 0; l < 3; ++l) sd_out[l] += sder_l[l];
            }
        }

        double nij_factor = 0., vij_factor = 0.;
        if (flags & PN_2_0) {
            nij_factor += (-57. * G3 * mi2 * mj / (4. * rij4) - 69. * G3 * mi * mj2 / (2. * rij4) - 9. * G3 * mj3 / rij4
                           + G * mj / rij2
                                 * (vjnij2 * (-15. / 8. * vjnij2 + 1.5 * vi2 - 6. * vivj + 9. / 2. * vj2)
                                    - 2. * vivj * vivj + 4. * vivj * vj2 - 2. * vj4)
                           + G2 * mi * mj / rij3
                                 * (39. / 2. * vinij2 - 39. * vinij * vjnij + 17. / 2. * vjnij2 - 15. / 4. * vi2
                                    - 5. / 2. * vivj + 5. / 4. * vj2)
                           + G2 * mj2 / rij3
                                 * (2. * vinij2 - 4. * vinij * vjnij - 6. * vjnij2 - 8. * vivj + 4. * vj2))
                          / c4;
            vij_factor += (G2 * mj2 / rij3 * (-2. * vinij - 2. * vjnij)
                           + G2 * mi * mj / rij3 * (-63. / 4. * vinij + 55. / 4. * vjnij)
                           + G * mj / rij2
                                 * (-6. * vinij * vjnij2 + 9. / 2. * vjnij2 * vjnij + vjnij * vi2 - 4. * vinij * vivj
                                    + 4. * vjnij * vivj + 4. * vinij * vj2 - 5. * vjnij * vj2))
                          / c4;
        }
        if (flags & PN_2_5) {
            nij_factor += (208. * G3 * mi * mj2 / (15. * rij4) - 24. * G3 * mi2 * mj / (5. * rij4)
                           + 12. * G2 * mi * mj * vij2 / (5. * rij3))
                          * vijnij / c5;
            vij_factor += (8. * G3 * mi2 * mj / (5. * rij4) - 32. * G3 * mi * mj2 / (5. * rij4)
                           - 4. * G2 * mi * mj * vij2 / (5. * rij3))
                          / c5;
        }
        if (flags & PN_3_0) {
            nij_factor +=
                (G * mj / rij2
                     * (35. / 16. * vjnij4 * vjnij2 - 15. / 8. * vjnij4 * vi2 + 15. / 2. * vjnij4 * vivj
                        + 3. * vjnij2 * vivj * vivj - 15. / 2. * vjnij4 * vj2 + 1.5 * vjnij2 * vi2 * vj2
                        - 12. * vjnij2 * vivj * vj2 - 2. * vivj * vivj * vj2 + 15. / 2. * vjnij2 * vj4
                        + 4. * vivj * vj4 - 2. * vj4 * vj2)
                 + G2 * mi * mj / rij3
                       * (-171. / 8. * vinij2 * vinij2 + 171. / 2. * vinij2 * vinij * vjnij
                          - 723. / 4. * vinij2 * vjnij2 + 383. / 2. * vinij * vjnij2 * vjnij - 455. / 8. * vjnij4
                          + 229. / 4. * vinij2 * vi2 - 205. / 2. * vinij * vjnij * vi2 + 191. / 4. * vjnij2 * vi2
                          - 91. / 8. * vi2 * vi2 - 229. / 2. * vinij2 * vivj + 244. * vinij * vjnij * vivj
                          - 225. / 2. * vjnij2 * vivj + 91. / 2. * vi2 * vivj - 177. / 4. * vivj * vivj
                          + 229. / 4. * vinij2 * vj2 - 283. / 2. * vinij * vjnij * vj2 + 259. / 4. * vjnij2 * vj2
                          - 91. / 4. * vi2 * vj2 + 43. * vivj * vj2 - 81. / 8. * vj4)
                 + G2 * mj2 / rij3
                       * (-6. * vinij2 * vjnij2 + 12. * vinij * vjnij2 * vjnij + 6. * vjnij4
                          + 4. * vinij * vjnij * vivj + 12. * vjnij2 * vivj + 4. * vivj * vivj
                          - 4. * vinij * vjnij * vj2 - 12. * vjnij2 * vj2 - 8. * vivj * vj2 + 4. * vj4)
                 + G3 * mj3 / rij4 * (-vinij2 + 2. * vinij * vjnij + 43. / 2. * vjnij2 + 18. * vivj - 9. * vj2)
                 + G3 * mi * mj2 / rij4
                       * (415. / 8. * vinij2 - 375. / 4. * vinij * vjnij + 1113. / 8. * vjnij2
                          - 615. / 64. * vijnij * vijnij * pi2 + 18. * vi2 + 123. / 64. * pi2 * vij2 + 33. * vivj
                          - 33. / 2. * vj2)
                 + G3 * mi2 * mj / rij4
                       * (-45887. / 168. * vinij2 + 24025. / 42. * vinij * vjnij - 10469. / 42. * vjnij2
                          + 48197. / 840. * vi2 - 36227. / 420. * vivj + 36227. / 840. * vj2)
                 + G4 / (rij4 * rij)
                       * (16. * mj2 * mj2 + mi2 * mj2 * (175. - 41. / 16. * pi2) - 3187. / 1260. * mi2 * mi * mj
                          + mi * mj3 * (110741. / 630. - 41. / 16. * pi2))
                 + 22. / 3. * G3 * mi2 * mj
                       * (8 * vijnij * vijnij / rij4 - vij2 / rij4 + G * (mi + mj) / (rij4 * rij)))
                / c6;
            vij_factor +=
                (G * mj / rij2
                     * (15. / 2. * vinij * vjnij4 - 45. / 8. * vjnij4 * vjnij - 1.5 * vjnij2 * vjnij * vi2
                        + 6. * vinij * vjnij2 * vivj - 6. * vjnij2 * vjnij * vivj - 2. * vjnij * vivj * vivj
                        - 12. * vinij * vjnij2 * vj2 + 12. * vjnij2 * vjnij * vj2 + vjnij * vi2 * vj2
                        - 4. * vinij * vivj * vj2 + 8. * vjnij * vivj * vj2 + 4. * vinij * vj4 - 7. * vjnij * vj4)
                 + G2 * mj2 / rij3
                       * (-2. * vinij2 * vjnij + 8. * vinij * vjnij2 + 2. * vjnij2 * vjnij + 2. * vinij * vivj
                          + 4. * vjnij * vivj - 2. * vinij * vj2 - 4. * vjnij * vj2)
                 + G2 * mi * mj / rij3
                       * (-243. / 4. * vinij2 * vinij + 565. / 4. * vinij2 * vjnij - 269. / 4. * vinij * vjnij2
                          - 95. / 12. * vjnij2 * vjnij + 207. / 8. * vinij * vi2 - 137. / 8. * vjnij * vi2
                          - 36. * vinij * vivj + 27. / 4. * vjnij * vivj + 81. / 8. * vinij * vj2
                          + 83. / 8. * vjnij * vj2)
                 + G3 * mj3 / rij4 * (4. * vinij + 5. * vjnij)
                 + G3 * mi * mj2 / rij4 * (-307. / 8. * vinij + 479. / 8. * vjnij + 123. / 32. * vijnij * pi2)
                 + G3 * mi2 * mj / rij4 * (31397. / 420. * vinij - 36227. / 420. * vjnij)
                 - 44. / 3. * G3 * mi2 * mj * vijnij / rij4)
                / c6;
        }
        if (flags & PN_3_5) {
            const double vijnij4 = vijnij * vijnij * vijnij * vijnij;
            nij_factor +=
                (G4 * mi2 * mi * mj / (rij4 * rij) * (3992. / 105. * vinij - 4328. / 105. * vjnij)
                 + G4 * mi2 * mj2 / (rij4 * rij) * (-13576. / 105. * vinij + 2872. / 21. * vjnij)
                 - 3172. / 21. * G4 * mi * mj3 / (rij4 * rij) * vijnij
                 + G3 * mi2 * mj / rij4
                       * (48. * vinij2 * vinij - 696. / 5. * vinij2 * vjnij + 744. / 5. * vinij * vjnij2
                          - 288. / 5. * vjnij2 * vjnij - 4888. / 105. * vinij * vi2 + 5056. / 105. * vjnij * vi2
                          + 2056. / 21. * vinij * vivj - 2224. / 21. * vjnij * vivj - 1028. / 21. * vinij * vj2
                          + 5812. / 105. * vjnij * vj2)
                 + G3 * mi * mj2 / rij4
                       * (-582. / 5. * vinij2 * vinij + 1746. / 5. * vinij2 * vjnij - 1954. / 5. * vinij * vjnij2
                          + 158. * vjnij2 * vjnij + 3568. / 105. * vijnij * vi2 - 2864. / 35. * vinij * vivj
                          + 10048. / 105. * vjnij * vivj + 1432. / 35. * vinij * vj2 - 5752. / 105. * vjnij * vj2)
                 + G2 * mi * mj / rij3
                       * (-56. * vijnij4 * vijnij + 60. * vinij2 * vinij * vij2 - 180. * vinij2 * vjnij * vij2
                          + 174. * vinij * vjnij2 * vij2 - 54. * vjnij2 * vjnij * vij2 - 246. / 35. * vijnij * vi2 * vi2
                          + 1068. / 35. * vinij * vi2 * vivj - 984. / 35. * vjnij * vi2 * vivj
                          - 1068. / 35. * vinij * vivj * vivj + 180. / 7. * vjnij * vivj * vivj
                          - 534. / 35. * vinij * vi2 * vj2 + 90. / 7. * vjnij * vi2 * vj2
                          + 984. / 35. * vinij * vivj * vj2 - 732. / 35. * vjnij * vivj * vj2
                          - 204. / 35. * vinij * vj4 + 24. / 7. * vjnij * vj4))
                / c7;
            vij_factor +=
                (-184. / 21. * G4 * mi2 * mi * mj / (rij4 * rij) + 6224. / 105. * G4 * mi2 * mj2 / (rij4 * rij)
                 + 6388. / 105. * G4 * mi * mj3 / (rij4 * rij)
                 + G3 * mi2 * mj / rij4
                       * (52. / 15. * vinij2 - 56. / 15. * vinij * vjnij - 44. / 15. * vjnij2 - 132. / 35. * vi2
                          + 152. / 35. * vivj - 48. / 35. * vj2)
                 + G3 * mi * mj2 / rij4
                       * (454. / 15. * vinij2 - 372. / 5. * vinij * vjnij + 854. / 15. * vjnij2 - 152. / 21. * vi2
                          + 2864. / 105. * vivj - 1768. / 105. * vj2)
                 + G2 * mi * mj / rij3
                       * (60. * vijnij4 - 348. / 5. * vinij2 * vij2 + 684. / 5. * vinij * vjnij * vij2
                          - 66. * vjnij2 * vij2 + 334. / 35. * vi2 * vi2 - 1336. / 35. * vi2 * vivj
                          + 1308. / 35. * vivj * vivj + 654. / 35. * vi2 * vj2 - 1252. / 35. * vivj * vj2
                          + 292. / 35. * vj4))
                / c7;
        }
        for (int l = 0; l < 3; ++l) a_out[l] += nij_factor * nv_ij[l] + vij_factor * vv_ij[l];
    }
    for (int k = 0; k < 3; k++) { accvd(s, i, k) = a_out[k]; sder(s, i, k) = sd_out[k]; }
}

// ---------------------------------------------------------------------------------------------------------------

template <class Exec>
struct Engine {
    using Dev = DevT<Exec>;
    using Mem = typename Exec::memory_space;
    using Team = typename Dev::Team;
    template <class T> using V = Kokkos::View<T, Kokkos::LayoutRight, Mem>;

    System& o;
    Dev d;
    int slots = 0, bslot = 0, cslot = 0, cap_N = -1, cap_pn = -1, cap_k = -1;
    int gbs_k = 4;
    bool work_on = false;   // B carries non-Newtonian work (PN, extra forces): the ledger pn_dB is kept
    // per-step result read back to the host: 0 T, 1 U, 2 time, 3 e0, 4 e1, 5 bad, 6 extrapolated B, 7 collision
    // pair key i N + j (-1: none), 8 r_sep, 9 r_coll, 10 type, 11 extra work, 12 first softening-kernel crossing
    // (fraction of the step, 2: none), 13 first contact crossing (fraction of the step, 2: none), 14 its pair key;
    // from RES_PN the PN positions
    static constexpr int RES_PN = 16;
    V<double*> res;
    Kokkos::View<long, Mem> ckey;
    Kokkos::View<double, Mem> kink;   // first crossing of a softening-kernel break point in the candidate step
    bool kink_on = false;
    bool coll_on = false;
    Kokkos::View<double, Mem> cth;    // first contact crossing r = R1 + R2 of a pair in the candidate step
    Kokkos::View<long, Mem> cthkey;   // its pair key i N + j
    bool cland_on = false;
    Kokkos::View<double*, Kokkos::HostSpace> h_res;
    V<double*> tmin;                // initial time step reduction
    // host tree
    std::vector<int> h_parent, h_etp, h_level, h_off, h_pe, h_ehi, h_elo;
    // host SDAR active binary tracking on bslot (unordered pair ia < ib, kappa > 1)
    struct ActiveBin { int ia, ib; double kappa; };
    std::vector<ActiveBin> h_sd_active;
    bool exp_sd_active = false;
    int exp_sd_i = -1, exp_sd_j = -1;
    double exp_sd_inv = 1.0;

    explicit Engine(System& owner) : o(owner) {}
    ~Engine() {
#ifdef MSTAR_HAVE_MPI
        free_shm_win();
#endif
    }

    // Experimental entry screen for an isolated binary or a hierarchical triple.
    // Osculating elements describe the entry state and can evolve during a call.
    bool slowdown_clearance(int i, int j) const {
        const auto& m = o.mass;
        const double gm = o.constants.G * (m[i] + m[j]);
        auto elements = [](const double* r, const double* v, double mu, double& peri, double& apo) {
            double r2 = 0, v2 = 0, rv = 0;
            for (int k = 0; k < 3; ++k) {
                r2 += r[k] * r[k]; v2 += v[k] * v[k]; rv += r[k] * v[k];
            }
            if (!(mu > 0 && r2 > 0)) return false;
            const double binding = 2 / std::sqrt(r2) - v2 / mu;
            const double p = (r2 * v2 - rv * rv) / mu;
            if (!(binding > 0 && p > 0)) return false;
            const double e2 = 1 - p * binding;
            if (!(e2 >= -1e-12 && e2 < 1)) return false;
            const double e = std::sqrt(std::max(0., e2));
            peri = p / (1 + e);
            apo = (1 + e) / binding;
            return std::isfinite(peri) && std::isfinite(apo);
        };
        double r[3], v[3], peri, apo;
        for (int k = 0; k < 3; ++k) {
            r[k] = o.pos[3*j+k] - o.pos[3*i+k];
            v[k] = o.vel[3*j+k] - o.vel[3*i+k];
        }
        if (o.num_particles > 3 || !elements(r, v, gm, peri, apo)) return false;
        if (o.num_particles == 2) return true;
        const int third = 3 - i - j;
        if (!(m[third] > 0)) return false;
        const double fraction = m[j] / (m[i] + m[j]);
        for (int k = 0; k < 3; ++k) {
            r[k] = (o.pos[3*third+k] - o.pos[3*i+k]) - fraction * r[k];
            v[k] = (o.vel[3*third+k] - o.vel[3*i+k]) - fraction * v[k];
        }
        double outer_peri, outer_apo;
        return elements(r, v, gm + o.constants.G*m[third], outer_peri, outer_apo)
            && outer_peri > 10 * apo;
    }

    void allocate() {
        const int N = o.num_particles, Npn = o.num_pn_particles, K = o.options.gbs_kmax;
        if (K > MAX_K || K < 4) throw std::runtime_error("MSTAR: gbs_kmax must be in 4..16");
        if (o.options.max_tree_distance > MAX_ND) throw std::runtime_error("MSTAR: max_tree_distance > 8");
        d.N = N; d.E = N - 1; d.Npn = Npn; d.Nd = o.options.max_tree_distance; d.kmax = K;
        d.flags = o.options.PN_flags; d.G = o.constants.G; d.c = o.constants.c;
        d.ex = o.options.extra;
        d.n_pert = (int)o.perturbers.size() / 10;
        if (d.n_pert > 0) {
            if ((int)d.pert.extent(0) < d.n_pert) d.pert = V<double**>("mstar_pert", d.n_pert, 10);
            Kokkos::View<const double**, Kokkos::LayoutRight, Kokkos::HostSpace> hp(o.perturbers.data(), d.n_pert, 10);
            Kokkos::deep_copy(Kokkos::subview(d.pert, std::make_pair(0, d.n_pert), Kokkos::ALL), hp);
        }
        d.vdep_on = (d.flags != 0 && Npn >= 2) || d.ex.vdep;
        if (d.n_pert > 0) d.ex.vindep = true;
        if (!d.ex.vindep) d.ex.n_pm = 0;
        d.tide = o.options.enable_external_tide;
        for (int q = 0; q < 6; q++) d.Tt[q] = o.options.external_tidal_tensor[q];
        d.vi_on = d.ex.vindep || d.tide;
        d.track_vi = (d.ex.vindep && d.ex.track_work) || d.tide;
        d.soft = o.options.star_star_softening;
        d.n_sd = 0;
        exp_sd_active = false; exp_sd_i = exp_sd_j = -1; exp_sd_inv = 1.0;
        h_sd_active.clear();
        o.perf.applied_slowdown_factor = 1;
        if (o.options.experimental_slowdown && !o.options.enable_sdar) {
            const double f = o.options.slowdown_factor;
            if (!std::isfinite(f) || f < 1) throw std::invalid_argument("MSTAR: slowdown_factor must be finite and >= 1");
            const bool supported = Npn == 0 && o.options.star_star_softening == 0 && !o.options.no_star_star_gravity
                && !o.options.enable_external_tide && !d.ex.vindep && !d.ex.vdep && d.n_pert == 0
                && o.collision_radius.empty() && o.stop_collisions.radius.empty();
            if (f > 1 && supported) {
                const int i = o.options.slowdown_i, j = o.options.slowdown_j;
                if (i < 0 || j < 0 || i >= N || j >= N || i == j || !(o.mass[i] > 0) || !(o.mass[j] > 0))
                    throw std::invalid_argument("MSTAR: slowdown needs two distinct positive-mass particles");
                if (slowdown_clearance(i, j)) {
                    exp_sd_active = true; exp_sd_i = i; exp_sd_j = j; exp_sd_inv = 1.0 / f;
                    o.perf.applied_slowdown_factor = f;
                    o.perf.max_slowdown_factor = std::max(o.perf.max_slowdown_factor, f);
                }
            }
        }
        d.no_ss = o.options.no_star_star_gravity;
        d.ss_mod = d.no_ss || d.soft > 0;
        work_on = d.vdep_on || d.track_vi;
        kink_on = o.options.softening_kink_landing && d.soft > 0 && !d.no_ss;
        d.nvars = 1 + 3 + 3 + 6 * (N - 1) + 3 * Npn;
        d.sweep = o.options.tree_sweep;
        if (N == cap_N && Npn == cap_pn && K == cap_k) return;
        cap_N = N; cap_pn = Npn; cap_k = K;
        slots = K + 2;
        const int E = std::max(N - 1, 1), P = std::max(Npn, 1), M = std::max(N / 2, 1);
        d.mass = V<double*>("mstar_mass", N);
        d.sd_partner = V<int*>("mstar_sdp", N);
        d.sd_inv_p = V<double*>("mstar_sdip", N);
        d.sd_edge = V<int*>("mstar_sde", N);
        d.sd_a = V<int*>("mstar_sda", M);
        d.sd_b = V<int*>("mstar_sdb", M);
        d.sd_eb = V<int*>("mstar_sdeb", M);
        d.sd_inv_b = V<double*>("mstar_sdib", M);
        d.crad = V<double*>("mstar_crad", N);
        d.cbh = V<char*>("mstar_cbh", N);
        d.parent = V<int*>("mstar_parent", N);
        d.etp = V<int*>("mstar_etp", N);
        d.level = V<int*>("mstar_level", N);
        d.path_off = V<int*>("mstar_poff", N + 1);
        d.prox_off = V<int*>("mstar_pxoff", N + 1);
        d.ehi = V<int*>("mstar_ehi", E);
        d.elo = V<int*>("mstar_elo", E);
        d.scal = V<double**>("mstar_scal", slots, NSCAL);
        d.root_s = V<double**>("mstar_root", slots, 9);
        d.epos = V<double***>("mstar_epos", slots, E, 3);
        d.evel = V<double***>("mstar_evel", slots, E, 3);
        d.eaux = V<double***>("mstar_eaux", slots, E, 3);
        d.pos = V<double***>("mstar_pos", slots, N, 3);
        d.posx = V<double**>("mstar_posx", slots, N);
        d.posy = V<double**>("mstar_posy", slots, N);
        d.posz = V<double**>("mstar_posz", slots, N);
        d.vel = V<double***>("mstar_vel", slots, N, 3);
        d.acc = V<double***>("mstar_acc", slots, N, 3);
        d.u = V<double**>("mstar_u", slots, N);
        d.spin = V<double***>("mstar_spin", slots, P, 3);
        d.aspin = V<double***>("mstar_aspin", slots, P, 3);
        d.accvd = V<double***>("mstar_accvd", slots, N, 3);
        d.sder = V<double***>("mstar_sder", slots, P, 3);
        d.pnv = V<double***>("mstar_pnv", slots, N, 3);
        d.aext = V<double***>("mstar_aext", slots, N, 3);
        d.vtmp = V<double***>("mstar_vtmp", slots, N, 3);
        d.data = V<double**>("mstar_data", K + 1, d.nvars + 3);
        res = V<double*>("mstar_res", RES_PN + 3 * P);
        h_res = Kokkos::View<double*, Kokkos::HostSpace>("mstar_hres", RES_PN + 3 * P);
        ckey = Kokkos::View<long, Mem>("mstar_ckey");
        kink = Kokkos::View<double, Mem>("mstar_kink");
        cth = Kokkos::View<double, Mem>("mstar_cth");
        cthkey = Kokkos::View<long, Mem>("mstar_cthkey");
        tmin = V<double*>("mstar_tmin", 1);
        errview = Kokkos::View<ErrVal, Mem>("mstar_err");
        bslot = K; cslot = K + 1;
    }

    // Prim's MST (mst.c construct_MST_Prim: root nearest the CoM, float edge weights) in dense O(N^2) form,
    // then the relative coordinates of slot s from the host state
    void build_tree(const double* pos, const double* vel, int s) {
        const double t0 = wall();
        const int N = o.num_particles;
        h_parent.assign(N, -1); h_etp.assign(N, -1); h_level.assign(N, 0);
        h_ehi.assign(std::max(N - 1, 1), 0); h_elo.assign(std::max(N - 1, 1), 0);
        // ketju_compute_CoM
        double cp[3] = {0, 0, 0}, M = 0;
        for (int i = 0; i < N; i++) {
            M += o.mass[i];
            for (int k = 0; k < 3; k++) cp[k] += o.mass[i] * pos[3 * i + k];
        }
        for (int k = 0; k < 3; k++) cp[k] /= M;
        double rmin = DBL_MAX;
        int root = -1;
        for (int i = 0; i < N; i++) {
            double r2 = 0;
            for (int k = 0; k < 3; k++) { const double ds = pos[3 * i + k] - cp[k]; r2 += ds * ds; }
            if (rmin > std::sqrt(r2)) { rmin = std::sqrt(r2); root = i; }
        }
        std::vector<float> key(N, std::numeric_limits<float>::infinity());
        std::vector<int> par(N, -1);
        std::vector<char> in(N, 0);
        auto relax = [&](int v) {
            for (int w = 0; w < N; w++) {
                if (in[w]) continue;
                double r2 = 0;
                for (int k = 0; k < 3; k++) { const double ds = pos[3 * v + k] - pos[3 * w + k]; r2 += ds * ds; }
                const float wt = (float)std::sqrt(r2);
                if (wt < key[w]) { key[w] = wt; par[w] = v; }
            }
        };
        in[root] = 1;
        relax(root);
        std::vector<double> ep(3 * std::max(N - 1, 1)), ev(3 * std::max(N - 1, 1));
        for (int cnum = 0; cnum < N - 1; cnum++) {
            int v = -1;
            float best = std::numeric_limits<float>::infinity();
            for (int w = 0; w < N; w++)
                if (!in[w] && (v < 0 || key[w] < best)) { best = key[w]; v = w; }
            const int p = par[v];
            in[v] = 1;
            h_parent[v] = p;
            h_level[v] = h_level[p] + 1;
            h_etp[v] = cnum;
            h_ehi[cnum] = v;
            h_elo[cnum] = p;
            for (int k = 0; k < 3; k++) {
                ep[3 * cnum + k] = pos[3 * v + k] - pos[3 * p + k];
                ev[3 * cnum + k] = vel[3 * v + k] - vel[3 * p + k];
            }
            relax(v);
        }
        // root-to-vertex edge paths (edges are in Prim order: parents first)
        h_off.assign(N + 1, 0);
        for (int v = 0; v < N; v++) h_off[v + 1] = h_off[v] + h_level[v];
        h_pe.assign(std::max(h_off[N], 1), 0);
        o.perf.mean_tree_depth = (double)h_off[N] / N;
        for (int cnum = 0; cnum < N - 1; cnum++) {
            const int v = h_ehi[cnum], p = h_elo[cnum];
            for (int q = 0; q < h_level[p]; q++) h_pe[h_off[v] + q] = h_pe[h_off[p] + q];
            h_pe[h_off[v] + h_level[p]] = cnum;
        }
        d.root = root;
        // upload
        auto up_i = [](V<int*>& dv, const std::vector<int>& hv, int n) {
            auto hm = Kokkos::create_mirror_view(dv);
            for (int q = 0; q < n; q++) hm(q) = hv[q];
            Kokkos::deep_copy(dv, hm);
        };
        up_i(d.parent, h_parent, N);
        up_i(d.etp, h_etp, N);
        up_i(d.level, h_level, N);
        up_i(d.path_off, h_off, N + 1);
        if ((int)d.path_edge.extent(0) < (int)h_pe.size()) d.path_edge = V<int*>("mstar_pe", h_pe.size() + N);
        up_i(d.path_edge, h_pe, (int)h_pe.size());
        up_i(d.ehi, h_ehi, N - 1);
        up_i(d.elo, h_elo, N - 1);
        build_prox_table(h_parent.data(), h_etp.data(), h_level.data());
        {
            auto se = Kokkos::subview(d.epos, s, Kokkos::ALL, Kokkos::ALL);
            auto sv = Kokkos::subview(d.evel, s, Kokkos::ALL, Kokkos::ALL);
            auto sr = Kokkos::subview(d.root_s, s, Kokkos::ALL);
            auto he = Kokkos::create_mirror_view(se);
            auto hv = Kokkos::create_mirror_view(sv);
            auto hr = Kokkos::create_mirror_view(sr);
            Kokkos::deep_copy(hr, sr);
            for (int e = 0; e < N - 1; e++)
                for (int k = 0; k < 3; k++) { he(e, k) = ep[3 * e + k]; hv(e, k) = ev[3 * e + k]; }
            for (int k = 0; k < 3; k++) { hr(R_POS + k) = pos[3 * root + k]; hr(R_VEL + k) = vel[3 * root + k]; }
            Kokkos::deep_copy(se, he);
            Kokkos::deep_copy(sv, hv);
            Kokkos::deep_copy(sr, hr);
        }
        o.perf.t_mst += wall() - t0;
    }

    // host state -> slot s (time 0), tree from it
    void upload_state(int s) {
        const int N = o.num_particles;
        auto hm = Kokkos::create_mirror_view(d.mass);
        for (int i = 0; i < N; i++) hm(i) = o.mass[i];
        Kokkos::deep_copy(d.mass, hm);
        auto sp = Kokkos::subview(d.pos, s, Kokkos::ALL, Kokkos::ALL);
        auto sv = Kokkos::subview(d.vel, s, Kokkos::ALL, Kokkos::ALL);
        auto ss = Kokkos::subview(d.spin, s, Kokkos::ALL, Kokkos::ALL);
        auto hp = Kokkos::create_mirror_view(sp);
        auto hv = Kokkos::create_mirror_view(sv);
        auto hs = Kokkos::create_mirror_view(ss);
        for (int i = 0; i < N; i++)
            for (int k = 0; k < 3; k++) { hp(i, k) = o.pos[3 * i + k]; hv(i, k) = o.vel[3 * i + k]; }
        for (int i = 0; i < (int)hs.extent(0); i++)
            for (int k = 0; k < 3; k++) hs(i, k) = i < o.num_pn_particles ? o.spin[3 * i + k] : 0.0;
        Kokkos::deep_copy(sp, hp);
        Kokkos::deep_copy(sv, hv);
        Kokkos::deep_copy(ss, hs);
        {
            auto sx = Kokkos::subview(d.posx, s, Kokkos::ALL);
            auto sy = Kokkos::subview(d.posy, s, Kokkos::ALL);
            auto sz = Kokkos::subview(d.posz, s, Kokkos::ALL);
            auto hx = Kokkos::create_mirror_view(sx);
            auto hy = Kokkos::create_mirror_view(sy);
            auto hz = Kokkos::create_mirror_view(sz);
            for (int i = 0; i < N; i++) { hx(i) = o.pos[3 * i]; hy(i) = o.pos[3 * i + 1]; hz(i) = o.pos[3 * i + 2]; }
            Kokkos::deep_copy(sx, hx); Kokkos::deep_copy(sy, hy); Kokkos::deep_copy(sz, hz);
        }
        Kokkos::deep_copy(Kokkos::subview(d.scal, s, (int)S_TIME), 0.0);
        Kokkos::deep_copy(Kokkos::subview(d.scal, s, (int)S_W), 0.0);
        Kokkos::deep_copy(Kokkos::subview(d.scal, s, (int)S_BP), 0.0);
        const bool merge_on = (int)o.collision_radius.size() == N;
        const bool stop_on = (int)o.stop_collisions.radius.size() == N;
        if (merge_on && stop_on) throw std::runtime_error("MSTAR: collision_radius and stop_collisions are exclusive");
        coll_on = merge_on || stop_on;
        cland_on = merge_on && o.options.contact_landing;
        d.cmode = merge_on ? 2 : (stop_on ? 1 : 0);
        d.cc = o.stop_collisions.c;
        d.cmax1 = o.stop_collisions.bh_max_single;
        if (coll_on) {
            auto hr = Kokkos::create_mirror_view(d.crad);
            auto hb = Kokkos::create_mirror_view(d.cbh);
            const auto& rad = merge_on ? o.collision_radius : o.stop_collisions.radius;
            const auto& isbh = o.stop_collisions.is_bh;
            for (int i = 0; i < N; i++) { hr(i) = rad[i]; hb(i) = stop_on && (int)isbh.size() == N ? isbh[i] : 0; }
            Kokkos::deep_copy(d.crad, hr);
            Kokkos::deep_copy(d.cbh, hb);
        }
        if (use_device_tree()) build_tree_device(s);
        else build_tree(o.pos.data(), o.vel.data(), s);
    }
    // slot s -> host state (time relative to the run start)
    void download_state(int s, double& t) {
        const int N = o.num_particles;
        auto sp = Kokkos::subview(d.pos, s, Kokkos::ALL, Kokkos::ALL);
        auto sv = Kokkos::subview(d.vel, s, Kokkos::ALL, Kokkos::ALL);
        auto ss = Kokkos::subview(d.spin, s, Kokkos::ALL, Kokkos::ALL);
        auto hp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), sp);
        auto hv = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), sv);
        auto hs = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ss);
        for (int i = 0; i < N; i++)
            for (int k = 0; k < 3; k++) { o.pos[3 * i + k] = hp(i, k); o.vel[3 * i + k] = hv(i, k); }
        for (int i = 0; i < o.num_pn_particles; i++)
            for (int k = 0; k < 3; k++) o.spin[3 * i + k] = hs(i, k);
        Kokkos::deep_copy(t, Kokkos::subview(d.scal, s, (int)S_TIME));
    }
    // positions, velocities and time of slot s into x, v, t (host arrays [3N])
    void download_pv(int s, std::vector<double>& x, std::vector<double>& v, double& t) {
        const int N = o.num_particles;
        auto hp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Kokkos::subview(d.pos, s, Kokkos::ALL, Kokkos::ALL));
        auto hv = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Kokkos::subview(d.vel, s, Kokkos::ALL, Kokkos::ALL));
        x.resize(3 * N);
        v.resize(3 * N);
        for (int i = 0; i < N; i++)
            for (int k = 0; k < 3; k++) { x[3 * i + k] = hp(i, k); v[3 * i + k] = hv(i, k); }
        Kokkos::deep_copy(t, Kokkos::subview(d.scal, s, (int)S_TIME));
    }
    // MST rebuild from the positions of slot s (ketju_construct_MST after a step)
    void rebuild_tree(int s) {
        if (use_device_tree()) { build_tree_device(s); return; }
        double t;
        download_state(s, t);
        build_tree(o.pos.data(), o.vel.data(), s);
    }
    bool use_device_tree() const {
        return (o.options.device_tree_everywhere || !std::is_same<Exec, HostExecSpace>::value) && o.num_particles >= o.options.device_tree_min_n;
    }

    // The same tree on the device (one team): dense Prim with float keys, root nearest the c.o.m., ties to the
    // lowest index; relative coordinates of slot s set there. The path lists are built on the host from the parents.
    V<float*> pk_key;
    V<int*> pk_par;
    V<char*> pk_in;
    void build_tree_device(int s) {
        const double t0 = wall();
        const int N = o.num_particles;
        if ((int)pk_key.extent(0) < N) {
            pk_key = V<float*>("mstar_pk_key", N);
            pk_par = V<int*>("mstar_pk_par", N);
            pk_in = V<char*>("mstar_pk_in", N);
        }
        const Dev dd = d;
        const auto key = pk_key;
        const auto par = pk_par;
        const auto inm = pk_in;
        Kokkos::parallel_for("mstar_prim", Kokkos::TeamPolicy<Exec>(1, Kokkos::AUTO), KOKKOS_LAMBDA(const Team& t) {
            // centre of mass and the body nearest to it (lowest index among equal distances, as the host loop)
            double M = 0, c0 = 0, c1 = 0, c2 = 0;
            Kokkos::parallel_reduce(Kokkos::TeamThreadRange(t, N), [&](int i, double& m) { m += dd.mass(i); }, M);
            Kokkos::parallel_reduce(Kokkos::TeamThreadRange(t, N), [&](int i, double& a) { a += dd.mass(i) * dd.pos(s, i, 0); }, c0);
            Kokkos::parallel_reduce(Kokkos::TeamThreadRange(t, N), [&](int i, double& a) { a += dd.mass(i) * dd.pos(s, i, 1); }, c1);
            Kokkos::parallel_reduce(Kokkos::TeamThreadRange(t, N), [&](int i, double& a) { a += dd.mass(i) * dd.pos(s, i, 2); }, c2);
            const double cp[3] = {c0 / M, c1 / M, c2 / M};
            double rmin = 0;
            Kokkos::parallel_reduce(Kokkos::TeamThreadRange(t, N), [&](int i, double& mn) {
                double r2 = 0;
                for (int k = 0; k < 3; k++) { const double ds = dd.pos(s, i, k) - cp[k]; r2 += ds * ds; }
                const double r = sqrt(r2);
                if (r < mn) mn = r;
            }, Kokkos::Min<double>(rmin));
            int root = 0;
            Kokkos::parallel_reduce(Kokkos::TeamThreadRange(t, N), [&](int i, int& mn) {
                double r2 = 0;
                for (int k = 0; k < 3; k++) { const double ds = dd.pos(s, i, k) - cp[k]; r2 += ds * ds; }
                if (sqrt(r2) == rmin && i < mn) mn = i;
            }, Kokkos::Min<int>(root));
            Kokkos::parallel_for(Kokkos::TeamThreadRange(t, N), [&](int w) {
                key(w) = Kokkos::Experimental::infinity<float>::value;
                par(w) = -1;
                inm(w) = (w == root);
                dd.parent(w) = -1; dd.etp(w) = -1; dd.level(w) = 0;
            });
            t.team_barrier();
            auto relax = [&](int v) {
                Kokkos::parallel_for(Kokkos::TeamThreadRange(t, N), [&](int w) {
                    if (inm(w)) return;
                    double r2 = 0;
                    for (int k = 0; k < 3; k++) { const double ds = dd.pos(s, v, k) - dd.pos(s, w, k); r2 += ds * ds; }
                    const float wt = (float)sqrt(r2);
                    if (wt < key(w)) { key(w) = wt; par(w) = v; }
                });
                t.team_barrier();
            };
            relax(root);
            Kokkos::single(Kokkos::PerTeam(t), [&]() {
                for (int k = 0; k < 3; k++) {
                    dd.root_s(s, R_POS + k) = dd.pos(s, root, k);
                    dd.root_s(s, R_VEL + k) = dd.vel(s, root, k);
                }
            });
            for (int cnum = 0; cnum < N - 1; cnum++) {
                // smallest key (float bits are ordered for keys >= 0), lowest index among equal keys
                unsigned long long best = ~0ULL;
                Kokkos::parallel_reduce(Kokkos::TeamThreadRange(t, N), [&](int w, unsigned long long& mn) {
                    if (inm(w)) return;
                    const unsigned int bits = Kokkos::bit_cast<unsigned int>(key(w));
                    const unsigned long long q = ((unsigned long long)bits << 32) | (unsigned int)w;
                    if (q < mn) mn = q;
                }, Kokkos::Min<unsigned long long>(best));
                const int v = (int)(best & 0xffffffffULL);
                Kokkos::single(Kokkos::PerTeam(t), [&]() {
                    const int p = par(v);
                    inm(v) = 1;
                    dd.parent(v) = p;
                    dd.level(v) = dd.level(p) + 1;
                    dd.etp(v) = cnum;
                    dd.ehi(cnum) = v;
                    dd.elo(cnum) = p;
                    for (int k = 0; k < 3; k++) {
                        dd.epos(s, cnum, k) = dd.pos(s, v, k) - dd.pos(s, p, k);
                        dd.evel(s, cnum, k) = dd.vel(s, v, k) - dd.vel(s, p, k);
                    }
                });
                t.team_barrier();
                relax(v);
            }
        });
        o.perf.launches++;
        // path lists on the host from the tree
        auto hp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d.parent);
        auto hl = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d.level);
        auto hh = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d.ehi);
        h_parent.assign(N, -1); h_level.assign(N, 0);
        h_ehi.assign(std::max(N - 1, 1), 0); h_elo.assign(std::max(N - 1, 1), 0);
        h_off.assign(N + 1, 0);
        for (int v = 0; v < N; v++) {
            h_parent[v] = hp(v);
            h_level[v] = hl(v);
            h_off[v + 1] = h_off[v] + hl(v);
            if (hl(v) == 0) d.root = v;
        }
        h_pe.assign(std::max(h_off[N], 1), 0);
        o.perf.mean_tree_depth = (double)h_off[N] / N;
        for (int cnum = 0; cnum < N - 1; cnum++) {
            const int v = hh(cnum), p = hp(v);
            h_ehi[cnum] = v; h_elo[cnum] = p;
            for (int q = 0; q < hl(p); q++) h_pe[h_off[v] + q] = h_pe[h_off[p] + q];
            h_pe[h_off[v] + hl(p)] = cnum;
        }
        {
            Kokkos::View<int*, Kokkos::HostSpace> ho(h_off.data(), N + 1);
            Kokkos::deep_copy(d.path_off, ho);
            if ((int)d.path_edge.extent(0) < (int)h_pe.size()) d.path_edge = V<int*>("mstar_pe", h_pe.size() + N);
            Kokkos::View<int*, Kokkos::HostSpace> hpe(h_pe.data(), h_pe.size());
            Kokkos::deep_copy(Kokkos::subview(d.path_edge, std::make_pair((size_t)0, h_pe.size())), hpe);
        }
        auto he = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d.etp);
        h_etp.assign(N, -1);
        for (int v = 0; v < N; v++) h_etp[v] = he(v);
        build_prox_table(hp.data(), he.data(), hl.data());
        o.perf.t_mst += wall() - t0;
    }

    // Build sparse MST proximity CSR table on host once per MST rebuild (every 10 steps) so force kernels skip
    // parent/level pointer chasing on ~98% of O(N^2) pairs with 0-ulp bitwise identity.
    void build_prox_table(const int* par, const int* etp, const int* lev) {
        const int N = o.num_particles, Nd = d.Nd;
        auto host_prox = [&](int v1, int v2, int& dist, int* path, int* sign) -> bool {
            if (Nd <= 0 || std::abs(lev[v1] - lev[v2]) > Nd) return false;
            if (Nd == 1) {
                if (std::abs(lev[v1] - lev[v2]) == 1) {
                    if (par[v2] == v1) { dist = 1; sign[0] = -1; path[0] = etp[v2]; return true; }
                    if (par[v1] == v2) { dist = 1; sign[0] = +1; path[0] = etp[v1]; return true; }
                }
                return false;
            }
            if (Nd == 2) {
                const int diff = std::abs(lev[v1] - lev[v2]);
                if (diff == 1) {
                    if (par[v2] == v1) { dist = 1; sign[0] = -1; path[0] = etp[v2]; return true; }
                    if (par[v1] == v2) { dist = 1; sign[0] = +1; path[0] = etp[v1]; return true; }
                } else if (diff == 2) {
                    if (par[v2] >= 0 && par[par[v2]] == v1) {
                        dist = 2; sign[0] = -1; sign[1] = -1; path[0] = etp[v2]; path[1] = etp[par[v2]]; return true;
                    }
                    if (par[v1] >= 0 && par[par[v1]] == v2) {
                        dist = 2; sign[0] = +1; sign[1] = +1; path[0] = etp[v1]; path[1] = etp[par[v1]]; return true;
                    }
                } else if (diff == 0 && par[v1] == par[v2]) {
                    dist = 2; sign[0] = -1; sign[1] = +1; path[0] = etp[v2]; path[1] = etp[v1]; return true;
                }
                return false;
            }
            for (int k = 0; k < Nd; k++) { path[k] = -1000; sign[k] = 0; }
            if (lev[v1] == lev[v2]) {
                const int halfNd = Nd / 2;
                int pathend[MAX_ND] = {};
                for (int k = 0; k < halfNd; k++) {
                    sign[k] = +1; path[k] = etp[v1]; pathend[k] = etp[v2];
                    v1 = par[v1]; v2 = par[v2];
                    if (v1 == v2) {
                        dist = 2 * (k + 1);
                        for (int m = k + 1, cc = 0; m < dist; m++, cc++) { sign[m] = -1; path[m] = pathend[k - cc]; }
                        return true;
                    }
                }
            } else {
                dist = std::abs(lev[v1] - lev[v2]);
                if (dist <= Nd) {
                    int lo = lev[v1] > lev[v2] ? v2 : v1, hi = lev[v1] > lev[v2] ? v1 : v2;
                    const int sg = lev[v1] > lev[v2] ? +1 : -1;
                    for (int k = 0; k < dist; k++) { path[k] = etp[hi]; sign[k] = sg; hi = par[hi]; }
                    if (lo == hi) return true;
                }
            }
            return false;
        };
        std::vector<int> poff(N + 1, 0), pnbr, plen, pep;
        for (int i = 0; i < N; i++) {
            poff[i] = (int)pnbr.size();
            for (int j = 0; j < N; j++) {
                if (j == i) continue;
                int path[MAX_ND], sign[MAX_ND], dist = 0;
                if (host_prox(j, i, dist, path, sign)) {
                    pnbr.push_back(j);
                    plen.push_back(dist);
                    const size_t base = pep.size();
                    pep.resize(base + MAX_ND, 0);
                    for (int l = 0; l < dist; l++) pep[base + l] = sign[l] * (path[l] + 1);
                }
            }
        }
        poff[N] = (int)pnbr.size();
        const int tot = std::max((int)pnbr.size(), 1);
        if ((int)d.prox_nbr.extent(0) < tot) {
            d.prox_nbr = V<int*>("mstar_pxnbr", tot + N);
            d.prox_len = V<int*>("mstar_pxlen", tot + N);
            d.prox_ep  = V<int**>("mstar_pxep", tot + N, MAX_ND);
        }
        Kokkos::View<const int*, Kokkos::HostSpace> hoff(poff.data(), N + 1);
        Kokkos::deep_copy(d.prox_off, hoff);
        if (!pnbr.empty()) {
            const int cnt = (int)pnbr.size();
            Kokkos::View<const int*, Kokkos::HostSpace> hnbr(pnbr.data(), cnt);
            Kokkos::View<const int*, Kokkos::HostSpace> hlen(plen.data(), cnt);
            Kokkos::View<const int**, Kokkos::LayoutRight, Kokkos::HostSpace> hep(pep.data(), cnt, MAX_ND);
            Kokkos::deep_copy(Kokkos::subview(d.prox_nbr, std::make_pair(0, cnt)), hnbr);
            Kokkos::deep_copy(Kokkos::subview(d.prox_len, std::make_pair(0, cnt)), hlen);
            Kokkos::deep_copy(Kokkos::subview(d.prox_ep, std::make_pair(0, cnt), Kokkos::ALL), hep);
        }
        if (exp_sd_active || d.n_sd > 0) upload_sd_views();
    }

    // Upload current SDAR binary assignments (either legacy experimental_slowdown or h_sd_active) and refresh MST edge
    // codes against the current h_ehi / h_elo tree.
    void upload_sd_views() {
        const int N = o.num_particles;
        if (exp_sd_active && !o.options.enable_sdar) {
            d.n_sd = 1;
            const int ia = std::min(exp_sd_i, exp_sd_j), ib = std::max(exp_sd_i, exp_sd_j);
            int eb = -1, c_ia = 0, c_ib = 0;
            for (int e = 0; e < N - 1; e++) {
                if (h_ehi[e] == ia && h_elo[e] == ib) { eb = e; c_ia = +(e + 1); c_ib = -(e + 1); break; }
                if (h_ehi[e] == ib && h_elo[e] == ia) { eb = e; c_ib = +(e + 1); c_ia = -(e + 1); break; }
            }
            auto hp = Kokkos::create_mirror_view(d.sd_partner);
            auto hip = Kokkos::create_mirror_view(d.sd_inv_p);
            auto he = Kokkos::create_mirror_view(d.sd_edge);
            for (int i = 0; i < N; i++) { hp(i) = -1; hip(i) = 1.0; he(i) = 0; }
            hp(ia) = ib; hp(ib) = ia;
            hip(ia) = exp_sd_inv; hip(ib) = exp_sd_inv;
            he(ia) = c_ia; he(ib) = c_ib;
            auto ha = Kokkos::create_mirror_view(d.sd_a);
            auto hb = Kokkos::create_mirror_view(d.sd_b);
            auto heb = Kokkos::create_mirror_view(d.sd_eb);
            auto hib = Kokkos::create_mirror_view(d.sd_inv_b);
            ha(0) = ia; hb(0) = ib; heb(0) = eb; hib(0) = exp_sd_inv;
            Kokkos::deep_copy(d.sd_partner, hp);
            Kokkos::deep_copy(d.sd_inv_p, hip);
            Kokkos::deep_copy(d.sd_edge, he);
            Kokkos::deep_copy(d.sd_a, ha);
            Kokkos::deep_copy(d.sd_b, hb);
            Kokkos::deep_copy(d.sd_eb, heb);
            Kokkos::deep_copy(d.sd_inv_b, hib);
            return;
        }
        d.n_sd = (int)h_sd_active.size();
        if (d.n_sd == 0) return;
        auto hp = Kokkos::create_mirror_view(d.sd_partner);
        auto hip = Kokkos::create_mirror_view(d.sd_inv_p);
        auto he = Kokkos::create_mirror_view(d.sd_edge);
        for (int i = 0; i < N; i++) { hp(i) = -1; hip(i) = 1.0; he(i) = 0; }
        auto ha = Kokkos::create_mirror_view(d.sd_a);
        auto hb = Kokkos::create_mirror_view(d.sd_b);
        auto heb = Kokkos::create_mirror_view(d.sd_eb);
        auto hib = Kokkos::create_mirror_view(d.sd_inv_b);
        for (int q = 0; q < d.n_sd; q++) {
            const int ia = h_sd_active[q].ia, ib = h_sd_active[q].ib;
            const double inv_k = 1.0 / h_sd_active[q].kappa;
            int eb = -1, c_ia = 0, c_ib = 0;
            for (int e = 0; e < N - 1; e++) {
                if (h_ehi[e] == ia && h_elo[e] == ib) { eb = e; c_ia = +(e + 1); c_ib = -(e + 1); break; }
                if (h_ehi[e] == ib && h_elo[e] == ia) { eb = e; c_ib = +(e + 1); c_ia = -(e + 1); break; }
            }
            hp(ia) = ib; hp(ib) = ia;
            hip(ia) = inv_k; hip(ib) = inv_k;
            he(ia) = c_ia; he(ib) = c_ib;
            ha(q) = ia; hb(q) = ib; heb(q) = eb; hib(q) = inv_k;
        }
        Kokkos::deep_copy(d.sd_partner, hp);
        Kokkos::deep_copy(d.sd_inv_p, hip);
        Kokkos::deep_copy(d.sd_edge, he);
        Kokkos::deep_copy(d.sd_a, ha);
        Kokkos::deep_copy(d.sd_b, hb);
        Kokkos::deep_copy(d.sd_eb, heb);
        Kokkos::deep_copy(d.sd_inv_b, hib);
    }

    // Wang, Nitadori & Makino (2020) multi-binary adaptive tidal-perturbation SDAR on MST edges of slot s.
    // Returns true if the active slowed binary set or any kappa_b changed (uploading new sd_* views and booking
    // delta H_sd into o.sd_dE); min_p_eff_out receives min_b (kappa_b * P_b) whenever a kappa_b decreased.
    bool update_sdar(int s, bool clear, double& min_p_eff_out) {
        min_p_eff_out = DBL_MAX;
        if (!o.options.enable_sdar || o.options.no_star_star_gravity || d.ex.vdep) {
            if (!h_sd_active.empty()) clear = true;
            else return false;
        }
        const int N = o.num_particles, Npn = o.num_pn_particles;
        if (N < 2 || (clear && h_sd_active.empty())) return false;
        const double G = o.constants.G;
        auto h_ep = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
                        Kokkos::subview(d.epos, s, Kokkos::ALL, Kokkos::ALL));
        auto h_ev = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
                        Kokkos::subview(d.evel, s, Kokkos::ALL, Kokkos::ALL));
        auto pair_energy = [&](int ia, int ib, const auto& hp_opt, const auto& hv_opt, bool have_pv) -> double {
            double dr[3], dv[3];
            bool found_edge = false;
            for (int e = 0; e < N - 1; e++) {
                if ((h_ehi[e] == ia && h_elo[e] == ib) || (h_ehi[e] == ib && h_elo[e] == ia)) {
                    const double sg = (h_ehi[e] == ia) ? 1.0 : -1.0;
                    for (int k = 0; k < 3; k++) { dr[k] = sg * h_ep(e, k); dv[k] = sg * h_ev(e, k); }
                    found_edge = true;
                    break;
                }
            }
            if (!found_edge) {
                int path[MAX_ND], sign[MAX_ND], dist = 0;
                // root-to-vertex path difference for exact tree relative coords
                for (int k = 0; k < 3; k++) { dr[k] = 0; dv[k] = 0; }
                if (!h_off.empty() && !h_pe.empty()) {
                    for (int p = h_off[ia]; p < h_off[ia + 1]; p++) {
                        const int e = h_pe[p];
                        for (int k = 0; k < 3; k++) { dr[k] += h_ep(e, k); dv[k] += h_ev(e, k); }
                    }
                    for (int p = h_off[ib]; p < h_off[ib + 1]; p++) {
                        const int e = h_pe[p];
                        for (int k = 0; k < 3; k++) { dr[k] -= h_ep(e, k); dv[k] -= h_ev(e, k); }
                    }
                    (void)path; (void)sign; (void)dist;
                } else if (have_pv) {
                    for (int k = 0; k < 3; k++) { dr[k] = hp_opt(ia, k) - hp_opt(ib, k); dv[k] = hv_opt(ia, k) - hv_opt(ib, k); }
                }
            }
            const double r = std::sqrt(dr[0]*dr[0] + dr[1]*dr[1] + dr[2]*dr[2]);
            const double v2 = dv[0]*dv[0] + dv[1]*dv[1] + dv[2]*dv[2];
            const double ma = o.mass[ia], mb = o.mass[ib];
            const double invr = softened_inverse_r(r, (ia < Npn || ib < Npn) ? 0.0 : d.soft);
            return 0.5 * (ma * mb / (ma + mb)) * v2 - G * ma * mb * invr;
        };

        std::vector<ActiveBin> next_active;
        std::vector<double> next_period;
        auto h_pos = Kokkos::create_mirror_view(Kokkos::subview(d.pos, s, Kokkos::ALL, Kokkos::ALL));
        auto h_vel = Kokkos::create_mirror_view(Kokkos::subview(d.vel, s, Kokkos::ALL, Kokkos::ALL));
        bool have_pv = false;
        if (!clear) {
            Kokkos::deep_copy(h_pos, Kokkos::subview(d.pos, s, Kokkos::ALL, Kokkos::ALL));
            Kokkos::deep_copy(h_vel, Kokkos::subview(d.vel, s, Kokkos::ALL, Kokkos::ALL));
            have_pv = true;
            double tt = 0.0;
            if (d.n_pert > 0) Kokkos::deep_copy(tt, Kokkos::subview(d.scal, s, (int)S_TIME));
            const bool merge_on = (int)o.collision_radius.size() == N;
            const bool stop_on = (int)o.stop_collisions.radius.size() == N;
            double tnorm = 0.0;
            if (d.tide || d.ex.vindep) {
                double Ttot[9] = {};
                if (d.tide) {
                    Ttot[0] += d.Tt[0]; Ttot[4] += d.Tt[1]; Ttot[8] += d.Tt[2];
                    Ttot[1] += d.Tt[3]; Ttot[3] += d.Tt[3];
                    Ttot[5] += d.Tt[4]; Ttot[7] += d.Tt[4];
                    Ttot[2] += d.Tt[5]; Ttot[6] += d.Tt[5];
                }
                if (d.ex.vindep) {
                    for (int q = 0; q < 9; q++) Ttot[q] += d.ex.A[q];
                }
                double s2 = 0.0;
                for (int q = 0; q < 9; q++) s2 += Ttot[q] * Ttot[q];
                tnorm = std::sqrt(s2);
            }
            struct Cand { double a, e, P; int ia, ib; };
            std::vector<Cand> cands;
            cands.reserve(N - 1);
            for (int e = 0; e < N - 1; e++) {
                const int u = h_ehi[e], v = h_elo[e];
                if (u < Npn || v < Npn) continue;
                const int ia = std::min(u, v), ib = std::max(u, v);
                const double ma = o.mass[ia], mb = o.mass[ib];
                if (!(ma > 0.0 && mb > 0.0)) continue;
                const double mu = G * (ma + mb);
                double dr[3], dv[3], r2 = 0.0, v2 = 0.0;
                for (int k = 0; k < 3; k++) {
                    dr[k] = h_ep(e, k);
                    dv[k] = h_ev(e, k);
                    r2 += dr[k] * dr[k];
                    v2 += dv[k] * dv[k];
                }
                if (!(r2 > 0.0)) continue;
                const double r = std::sqrt(r2);
                const double eps = 0.5 * v2 - mu / r;
                if (!(eps < 0.0)) continue;
                const double a = -mu / (2.0 * eps);
                double h[3];
                Dev::cross(dr, dv, h);
                const double h2 = Dev::dot(h, h);
                const double e2 = 1.0 + 2.0 * eps * h2 / (mu * mu);
                if (!(e2 < 1.0)) continue;
                const double ecc = std::sqrt(std::max(0.0, e2));
                const double r_peri = h2 / (mu * (1.0 + ecc));
                if (d.soft > 0.0 && r_peri <= 1.1 * d.soft) continue;
                double r_coll = 0.0;
                if (merge_on) {
                    if (o.collision_radius[ia] > 0.0 && o.collision_radius[ib] > 0.0)
                        r_coll = o.collision_radius[ia] + o.collision_radius[ib];
                } else if (stop_on) {
                    int ctype = 0;
                    const bool bha = (int)o.stop_collisions.is_bh.size() == N && o.stop_collisions.is_bh[ia] != 0;
                    const bool bhb = (int)o.stop_collisions.is_bh.size() == N && o.stop_collisions.is_bh[ib] != 0;
                    r_coll = detail::collision_distance(bha, ma, o.stop_collisions.radius[ia],
                                                        bhb, mb, o.stop_collisions.radius[ib],
                                                        G, o.stop_collisions.c, o.stop_collisions.bh_max_single, ctype);
                }
                if (r_coll > 0.0 && r_peri <= o.options.sdar_coll_factor * r_coll) continue;
                const double P = 2.0 * M_PI * std::sqrt(a * a * a / mu);
                cands.push_back({a, ecc, P, ia, ib});
            }
            std::sort(cands.begin(), cands.end(), [](const Cand& x, const Cand& y) { return x.a < y.a; });
            std::vector<char> used(N, 0);
            for (const auto& c : cands) {
                const int ia = c.ia, ib = c.ib;
                if (used[ia] || used[ib]) continue;
                used[ia] = used[ib] = 1;
                const double ma = o.mass[ia], mb = o.mass[ib], mab = ma + mb;
                const double r_apo = c.a * (1.0 + c.e);
                double xcm[3], vcm[3];
                for (int k = 0; k < 3; k++) {
                    xcm[k] = (ma * h_pos(ia, k) + mb * h_pos(ib, k)) / mab;
                    vcm[k] = (ma * h_vel(ia, k) + mb * h_vel(ib, k)) / mab;
                }
                bool close_guard = false;
                double pert_out = 0.0, m_p = 0.0, Rw[3] = {0, 0, 0}, Vw[3] = {0, 0, 0};
                double min_t_fly = DBL_MAX;
                const double r_guard2 = 9.0 * r_apo * r_apo;
                for (int k = 0; k < N; k++) {
                    if (k == ia || k == ib) continue;
                    const double mk = o.mass[k];
                    if (!(mk > 0.0)) continue;
                    double d0[3], v0[3], d2 = 0.0, v2k = 0.0;
                    for (int q = 0; q < 3; q++) {
                        d0[q] = h_pos(k, q) - xcm[q];
                        v0[q] = h_vel(k, q) - vcm[q];
                        d2 += d0[q] * d0[q];
                        v2k += v0[q] * v0[q];
                    }
                    if (d2 <= r_guard2) { close_guard = true; break; }
                    if (v2k > 0.0) min_t_fly = std::min(min_t_fly, std::sqrt(d2 / v2k));
                    for (int q = 0; q < 3; q++) {
                        Rw[q] += mk * d0[q];
                        Vw[q] += mk * v0[q];
                    }
                    m_p += mk;
                    pert_out += mab * mk / (d2 * std::sqrt(d2));
                }
                if (close_guard) continue;
                if (d.ex.vindep) {
                    for (int q = 0; q < d.ex.n_pm; q++) {
                        const double mp = d.ex.pm_m[q];
                        if (!(mp > 0.0)) continue;
                        double d0[3], d2 = d.ex.pm_eps2, v2k = 0.0;
                        for (int k = 0; k < 3; k++) {
                            d0[k] = d.ex.pm_x[q][k] - xcm[k];
                            d2 += d0[k] * d0[k];
                            v2k += vcm[k] * vcm[k];
                        }
                        if (d2 <= r_guard2) { close_guard = true; break; }
                        if (v2k > 0.0) min_t_fly = std::min(min_t_fly, std::sqrt(d2 / v2k));
                        for (int k = 0; k < 3; k++) {
                            Rw[k] += mp * d0[k];
                            Vw[k] += mp * (-vcm[k]);
                        }
                        m_p += mp;
                        pert_out += mab * mp / (d2 * std::sqrt(d2));
                    }
                }
                if (close_guard) continue;
                if (d.n_pert > 0) {
                    for (int q = 0; q < d.n_pert; q++) {
                        const double mp = o.perturbers[10 * q];
                        if (!(mp > 0.0)) continue;
                        double d0[3], v0[3], d2 = d.ex.pm_eps2, v2k = 0.0;
                        for (int k = 0; k < 3; k++) {
                            const double px = o.perturbers[10 * q + 1 + k]
                                            + tt * (o.perturbers[10 * q + 4 + k] + 0.5 * tt * o.perturbers[10 * q + 7 + k]);
                            const double pv = o.perturbers[10 * q + 4 + k] + tt * o.perturbers[10 * q + 7 + k];
                            d0[k] = px - xcm[k];
                            v0[k] = pv - vcm[k];
                            d2 += d0[k] * d0[k];
                            v2k += v0[k] * v0[k];
                        }
                        if (d2 <= r_guard2) { close_guard = true; break; }
                        if (v2k > 0.0) min_t_fly = std::min(min_t_fly, std::sqrt(d2 / v2k));
                        for (int k = 0; k < 3; k++) {
                            Rw[k] += mp * d0[k];
                            Vw[k] += mp * v0[k];
                        }
                        m_p += mp;
                        pert_out += mab * mp / (d2 * std::sqrt(d2));
                    }
                }
                if (close_guard) continue;
                if (tnorm > 0.0) pert_out += mab * tnorm / G;
                if (o.options.sdar_ext_tidal > 0.0) pert_out += mab * o.options.sdar_ext_tidal;
                double kappa = 1.0;
                if (pert_out <= 0.0) {
                    // Truly isolated unperturbed 2-body system: slow down up to 1 / sqrt(sdar_kref)
                    kappa = o.options.sdar_kref > 0.0 ? std::min(1e4, 1.0 / std::sqrt(o.options.sdar_kref)) : 1.0;
                } else {
                    const double kappa_org = o.options.sdar_kref * (ma * mb / (r_apo * r_apo * r_apo)) / pert_out;
                    double kappa_max = kappa_org;
                    if (m_p > 0.0) {
                        const double Rn = std::sqrt(Rw[0]*Rw[0] + Rw[1]*Rw[1] + Rw[2]*Rw[2]) / m_p;
                        const double Vn = std::sqrt(Vw[0]*Vw[0] + Vw[1]*Vw[1] + Vw[2]*Vw[2]) / m_p;
                        if (Vn > 0.0) kappa_max = std::min(kappa_max, o.options.sdar_c * Rn / (c.P * Vn));
                    }
                    if (min_t_fly < DBL_MAX)
                        kappa_max = std::min(kappa_max, 0.25 * min_t_fly / c.P);
                    kappa = std::min(kappa_org, kappa_max);
                }
                if (o.options.sdar_ext_share > 0.0 && o.options.sdar_ext_tidal > 0.0 && kappa > 1.0) {
                    const double est = 2.0 * M_PI * (ma * mb / mab) * G * o.options.sdar_ext_tidal * c.a * c.a;
                    if (est > o.options.sdar_ext_share) kappa = 1.0;
                }
                double kappa_old = 1.0;
                for (const auto& old_b : h_sd_active)
                    if (old_b.ia == ia && old_b.ib == ib) { kappa_old = old_b.kappa; break; }
                if (!(kappa > 1.0)) continue;
                // Hysteresis deadband: avoid micro-jumps when kappa stays within [0.85, 1.25] * kappa_old
                if (kappa_old > 1.0 && kappa >= 0.85 * kappa_old && kappa <= 1.25 * kappa_old)
                    kappa = kappa_old;
                next_active.push_back({ia, ib, kappa});
                next_period.push_back(c.P);
                o.perf.max_slowdown_factor = std::max(o.perf.max_slowdown_factor, kappa);
                o.perf.applied_slowdown_factor = std::max(o.perf.applied_slowdown_factor, kappa);
            }
        }

        bool same = (next_active.size() == h_sd_active.size());
        if (same) {
            for (size_t q = 0; q < next_active.size(); q++) {
                if (next_active[q].ia != h_sd_active[q].ia || next_active[q].ib != h_sd_active[q].ib ||
                    next_active[q].kappa != h_sd_active[q].kappa) {
                    same = false;
                    break;
                }
            }
        }
        if (same) return false;

        // Compute exact delta H_sd = sum_b (1/kappa_new - 1/kappa_old) E_b using MST edge relative state
        double dH_sd = 0.0;
        for (const auto& old_b : h_sd_active) {
            double k_new = 1.0;
            for (const auto& nb : next_active)
                if (nb.ia == old_b.ia && nb.ib == old_b.ib) { k_new = nb.kappa; break; }
            if (k_new != old_b.kappa) {
                const double Eb = pair_energy(old_b.ia, old_b.ib, h_pos, h_vel, have_pv);
                dH_sd += (1.0 / k_new - 1.0 / old_b.kappa) * Eb;
            }
        }
        for (size_t q = 0; q < next_active.size(); q++) {
            const auto& nb = next_active[q];
            double k_old = 1.0;
            for (const auto& old_b : h_sd_active)
                if (old_b.ia == nb.ia && old_b.ib == nb.ib) { k_old = old_b.kappa; break; }
            if (k_old == 1.0) {
                const double Eb = pair_energy(nb.ia, nb.ib, h_pos, h_vel, have_pv);
                dH_sd += (1.0 / nb.kappa - 1.0) * Eb;
            }
            if (nb.kappa < k_old) {
                min_p_eff_out = std::min(min_p_eff_out, nb.kappa * next_period[q]);
            }
        }
        // Any pair that dropped to kappa = 1: cap physical step by its true orbital period too
        if (!clear) {
            for (const auto& old_b : h_sd_active) {
                bool still = false;
                for (const auto& nb : next_active)
                    if (nb.ia == old_b.ia && nb.ib == old_b.ib) { still = true; break; }
                if (!still) {
                    const double Eb = pair_energy(old_b.ia, old_b.ib, h_pos, h_vel, have_pv);
                    if (Eb < 0.0) {
                        const double ma = o.mass[old_b.ia], mb = o.mass[old_b.ib];
                        const double mu = G * (ma + mb);
                        const double a = -G * ma * mb / (2.0 * Eb);
                        const double P = 2.0 * M_PI * std::sqrt(a * a * a / mu);
                        min_p_eff_out = std::min(min_p_eff_out, P);
                    }
                }
            }
        }
        o.sd_dE += dH_sd;
        h_sd_active.swap(next_active);
        upload_sd_views();
        if (d.n_sd == 0) {
            // Clear partner array on device just in case, though n_sd == 0 gates all reads
            auto hp = Kokkos::create_mirror_view(d.sd_partner);
            for (int i = 0; i < N; i++) hp(i) = -1;
            Kokkos::deep_copy(d.sd_partner, hp);
        }
        return true;
    }

#ifdef MSTAR_HAVE_MPI
    // ---- MPI sharing (System::set_mpi_fcomm). Every task runs the whole integration; with share set, the O(N^2)
    // loops are divided over the tasks of comm. No floating-point sum is divided: a body's force sum is computed by
    // one task in the serial order, the searches are minima, so the result is bitwise that of one task.
    MPI_Comm comm = MPI_COMM_NULL;
    int mrank = 0, msize = 1;
    bool share = false;
    Kokkos::View<double*, Mem> fbuf;   // 4 doubles per (slot, i): Newtonian acc, u
    // host copy of fbuf for the messages (the same view when Mem is host memory): device engines exchange through it,
    // so any MPI library works; 4 (gbs_kmax + 2) N doubles
    typename Kokkos::View<double*, Mem>::host_mirror_type fbuf_h;
    std::vector<int> fcnt, fdsp;
    // MPI-3/MPI-4 intra-node shared-memory window cached across run() calls on the same communicator
    MPI_Comm win_parent_comm = MPI_COMM_NULL;
    MPI_Comm shm_comm = MPI_COMM_NULL;
    MPI_Win shm_win = MPI_WIN_NULL;
    double* shm_base = nullptr;
    size_t win_cap = 0;
    int shm_phase = 0;

    static bool mpi_shm_enabled() {
        static const bool on = [] {
            const char* e = std::getenv("MSTAR_MPI_SHM");
            return !e || std::atoi(e) != 0;
        }();
        return on;
    }
    void free_shm_win() {
        int init = 0, fin = 0;
        if (shm_win != MPI_WIN_NULL || shm_comm != MPI_COMM_NULL) {
            MPI_Initialized(&init);
            MPI_Finalized(&fin);
            if (init && !fin) {
                if (shm_win != MPI_WIN_NULL) {
                    MPI_Win_unlock_all(shm_win);
                    MPI_Win_free(&shm_win);
                }
                if (shm_comm != MPI_COMM_NULL) {
                    MPI_Comm_free(&shm_comm);
                }
            }
        }
        shm_win = MPI_WIN_NULL;
        shm_comm = MPI_COMM_NULL;
        shm_base = nullptr;
        win_cap = 0;
        shm_phase = 0;
        win_parent_comm = MPI_COMM_NULL;
    }
    void ensure_shm_win(MPI_Comm c, size_t need) {
        const size_t dbl_need = 2 * need;
        if (!mpi_shm_enabled()) {
            if (shm_win != MPI_WIN_NULL || shm_comm != MPI_COMM_NULL) free_shm_win();
            return;
        }
        if (c == win_parent_comm && dbl_need <= win_cap) return;
        free_shm_win();
        win_parent_comm = c;
        MPI_Comm_split_type(c, MPI_COMM_TYPE_SHARED, mrank, MPI_INFO_NULL, &shm_comm);
        int shm_size = 1, shm_rank = 0;
        MPI_Comm_size(shm_comm, &shm_size);
        MPI_Comm_rank(shm_comm, &shm_rank);
        if (shm_size == msize) {
            MPI_Info info = MPI_INFO_NULL;
            MPI_Info_create(&info);
            MPI_Info_set(info, "alloc_shared_noncontig", "false");
#if defined(MPI_VERSION) && MPI_VERSION >= 4
            MPI_Info_set(info, "mpi_assert_memory_alloc_kinds", "system");
#endif
            void* base_ptr = nullptr;
            const MPI_Aint alloc_bytes = shm_rank == 0 ? (MPI_Aint)(dbl_need * sizeof(double)) : 0;
            MPI_Win_allocate_shared(alloc_bytes, (int)sizeof(double), info, shm_comm, &base_ptr, &shm_win);
            MPI_Info_free(&info);
            if (shm_rank > 0) {
                MPI_Aint sz0 = 0;
                int disp0 = 0;
                MPI_Win_shared_query(shm_win, 0, &sz0, &disp0, &base_ptr);
            }
            shm_base = static_cast<double*>(base_ptr);
            MPI_Win_lock_all(MPI_MODE_NOCHECK, shm_win);
            win_cap = dbl_need;
            shm_phase = 0;
        } else {
            MPI_Comm_free(&shm_comm);
            shm_comm = MPI_COMM_NULL;
            shm_base = nullptr;
            win_cap = dbl_need;
        }
    }
    static std::uint64_t fnv(std::uint64_t h, const void* q, size_t n) {
        const unsigned char* c = (const unsigned char*)q;
        for (size_t b = 0; b < n; b++) { h ^= c[b]; h *= 1099511628211ULL; }
        return h;
    }
    template <class T> static std::uint64_t fnv_vec(std::uint64_t h, const std::vector<T>& v) {
        const std::uint64_t n = v.size();
        h = fnv(h, &n, sizeof(n));
        return v.empty() ? h : fnv(h, v.data(), v.size() * sizeof(T));
    }
    // all tasks hold the same value, or every task throws
    void verify_same(const char* what, std::uint64_t h) {
        const double t0 = wall();
        std::int64_t b[2] = {(std::int64_t)h, ~(std::int64_t)h};
        MPI_Allreduce(MPI_IN_PLACE, b, 2, MPI_INT64_T, MPI_MIN, comm);
        o.perf.t_comm += wall() - t0;
        if (b[0] != ~b[1]) throw std::runtime_error(std::string("MSTAR MPI: the tasks disagree on ") + what);
    }
    std::uint64_t state_hash() const {
        std::uint64_t h = 1469598103934665603ULL;
        const int nn[2] = {o.num_particles, o.num_pn_particles};
        h = fnv(h, nn, sizeof(nn));
        h = fnv(h, &o.time, sizeof(double));
        h = fnv_vec(h, o.mass); h = fnv_vec(h, o.pos); h = fnv_vec(h, o.vel); h = fnv_vec(h, o.spin);
        h = fnv_vec(h, o.collision_radius);
        return h;
    }
    // call entry: sharing is decided here from the particle number and stays for the call (mergers do not change it)
    void mpi_begin(MPI_Comm c, int min_n, double time_interval) {
        share = false;
        o.perf.mpi_tasks = 1;
        if (c == MPI_COMM_NULL) return;
        int size = 1;
        MPI_Comm_size(c, &size);
        if (size < 2 || o.num_particles < min_n || o.num_particles < 2) return;
        comm = c;
        msize = size;
        MPI_Comm_rank(c, &mrank);
        share = true;
        o.perf.mpi_tasks = size;
        fcnt.assign(size, 0);
        fdsp.assign(size, 0);
        const size_t need = (size_t)4 * (o.options.gbs_kmax + 2) * o.num_particles;
        ensure_shm_win(c, need);
        constexpr bool host_acc = std::is_same<Exec, HostExecSpace>::value ||
                                  Kokkos::SpaceAccessibility<Kokkos::HostSpace, Mem>::accessible;
        if (!(shm_base != nullptr && host_acc) && fbuf.extent(0) < need) {
            fbuf = Kokkos::View<double*, Mem>("mstar_fbuf", need);
            if (shm_base == nullptr) fbuf_h = Kokkos::create_mirror_view(fbuf);
        }
        // same input and same thread count (the force sum is a team reduction: its order follows the team size)
        const Options& q = o.options;
        std::uint64_t h = state_hash();
        const int threads = Exec().concurrency();
        h = fnv(h, &threads, sizeof(int));
        h = fnv(h, &time_interval, sizeof(double));
        const double od[] = {q.gbs_relative_tolerance, q.gbs_absolute_tolerance, q.output_time_relative_tolerance,
                             q.output_time_absolute_tolerance, q.star_star_softening, q.softening_kink_eta,
                             q.softening_kink_error_ratio, q.bh_merger_distance_in_Rs, q.slowdown_factor,
                             q.sdar_kref, q.sdar_c, q.sdar_coll_factor, q.sdar_ext_tidal, q.sdar_ext_share, o.constants.G,
                             o.constants.c, q.extra.pm_eps2, o.stop_collisions.c, q.gbs_growth_fac1};
        const long oi[] = {q.gbs_kmax, (long)q.PN_flags, q.steps_between_mst_reconstruction, q.max_tree_distance, q.max_step_count,
                           q.softening_kink_landing, q.contact_landing, q.no_star_star_gravity, q.enable_bh_mergers,
                           q.enable_bh_merger_kicks, q.enable_external_tide, q.device_tree_everywhere, q.device_tree_min_n,
                           q.experimental_slowdown, q.slowdown_i, q.slowdown_j, q.enable_sdar, q.extra.vindep, q.extra.n_pm, q.extra.track_work,
                           q.extra.remove_mean, q.extra.vdep, o.stop_collisions.bh_max_single,
                           q.tree_sweep, q.gbs_error_norm, q.gbs_error_diag, q.team_rows_max_n, q.gbs_growth_limit};
        h = fnv(h, od, sizeof(od));
        h = fnv(h, oi, sizeof(oi));
        h = fnv(h, q.external_tidal_tensor, sizeof(q.external_tidal_tensor));
        h = fnv(h, q.extra.A, sizeof(q.extra.A)); h = fnv(h, q.extra.x0, sizeof(q.extra.x0));
        h = fnv(h, q.extra.pm_m, sizeof(q.extra.pm_m)); h = fnv(h, q.extra.pm_x, sizeof(q.extra.pm_x));
        h = fnv(h, q.extra.D, sizeof(q.extra.D));
        h = fnv_vec(h, o.perturbers); h = fnv_vec(h, o.stop_collisions.radius); h = fnv_vec(h, o.stop_collisions.is_bh);
        verify_same("the input of run() (state, options, Kokkos threads)", h);
    }
    void mpi_end() {
        if (!share) return;
        share = false;
        verify_same("the final state", state_hash());
    }
    // this task's part of the index range [begin, end), by stride: begin + mrank, + msize, ...
    int stride_count(int begin, int end) const { return begin + mrank < end ? (end - begin - mrank + msize - 1) / msize : 0; }
    template <class T> void all_min(T& v, MPI_Datatype type) {
        const double t0 = wall();
        MPI_Allreduce(MPI_IN_PLACE, &v, 1, type, MPI_MIN, comm);
        o.perf.t_comm += wall() - t0;
    }

    // launch_force with the (slot, i) list cut into one contiguous block per task; the Newtonian sums are exchanged
    // and every task applies the extra accelerations (they also fill aext) to all bodies itself
    void launch_force_shared(int slot0, int nslots) {
        const Dev dd = d;
        const int N = d.N;
        const long L = (long)nslots * N;
        const long L0 = L * mrank / msize, L1 = L * (mrank + 1) / msize;
        constexpr bool host_accessible = std::is_same<Exec, HostExecSpace>::value ||
                                         Kokkos::SpaceAccessibility<Kokkos::HostSpace, Mem>::accessible;
        if (shm_base != nullptr) {
            double* const cur_shm = shm_base + (shm_phase ? (win_cap / 2) : 0);
            shm_phase ^= 1;
            if constexpr (host_accessible) {
                force_kernel(slot0, L0, L1, true, cur_shm);
                Kokkos::fence();
                const double t0 = wall();
                if (o.options.mpi_time_detail) {
                    MPI_Barrier(shm_comm);
                    o.perf.t_wait += wall() - t0;
                }
                MPI_Win_sync(shm_win);
                MPI_Barrier(shm_comm);
                MPI_Win_sync(shm_win);
                o.perf.t_comm += wall() - t0;
                Kokkos::View<const double*, Mem, Kokkos::MemoryTraits<Kokkos::Unmanaged>> fb_shm(cur_shm, (size_t)(4 * L));
                Kokkos::parallel_for("mstar_force_fill", Kokkos::RangePolicy<Exec>(0, (int)L), KOKKOS_LAMBDA(int lr) {
                    const int s = slot0 + lr / N, i = lr % N;
                    double ai[3] = {fb_shm(4 * lr), fb_shm(4 * lr + 1), fb_shm(4 * lr + 2)};
                    dd.extra_vindep(s, i, ai);
                    dd.acc(s, i, 0) = ai[0]; dd.acc(s, i, 1) = ai[1]; dd.acc(s, i, 2) = ai[2];
                    dd.u(s, i) = fb_shm(4 * lr + 3);
                });
                o.perf.launches += 2;
                return;
            } else {
                const Kokkos::View<double*, Mem> fb = fbuf;
                force_kernel(slot0, L0, L1, true);
                Kokkos::fence();
                const double t0 = wall();
                if (o.options.mpi_time_detail) {
                    MPI_Barrier(shm_comm);
                    o.perf.t_wait += wall() - t0;
                }
                using HostUnmgd = Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
                if (L1 > L0) {
                    HostUnmgd shm_own(cur_shm + 4 * L0, (size_t)(4 * (L1 - L0)));
                    Kokkos::deep_copy(shm_own, Kokkos::subview(fb, std::make_pair((size_t)(4 * L0), (size_t)(4 * L1))));
                }
                MPI_Win_sync(shm_win);
                MPI_Barrier(shm_comm);
                MPI_Win_sync(shm_win);
                if (L > 0) {
                    HostUnmgd shm_all(cur_shm, (size_t)(4 * L));
                    Kokkos::deep_copy(Kokkos::subview(fb, std::make_pair((size_t)0, (size_t)(4 * L))), shm_all);
                }
                o.perf.t_comm += wall() - t0;
                Kokkos::parallel_for("mstar_force_fill", Kokkos::RangePolicy<Exec>(0, (int)L), KOKKOS_LAMBDA(int lr) {
                    const int s = slot0 + lr / N, i = lr % N;
                    double ai[3] = {fb(4 * lr), fb(4 * lr + 1), fb(4 * lr + 2)};
                    dd.extra_vindep(s, i, ai);
                    dd.acc(s, i, 0) = ai[0]; dd.acc(s, i, 1) = ai[1]; dd.acc(s, i, 2) = ai[2];
                    dd.u(s, i) = fb(4 * lr + 3);
                });
                o.perf.launches += 2;
                return;
            }
        }
        const Kokkos::View<double*, Mem> fb = fbuf;
        force_kernel(slot0, L0, L1, true);
        Kokkos::fence();
        for (int q = 0; q < msize; q++) {
            const long a0 = L * q / msize, a1 = L * (q + 1) / msize;
            fcnt[q] = (int)(4 * (a1 - a0));
            fdsp[q] = (int)(4 * a0);
        }
        const double t0 = wall();
        if (o.options.mpi_time_detail) {
            MPI_Barrier(comm);
            o.perf.t_wait += wall() - t0;
        }
        // through the host copy (no copies when fbuf is host memory): this task's block out, all blocks back in
        const auto own = std::make_pair((size_t)(4 * L0), (size_t)(4 * L1)), all = std::make_pair((size_t)0, (size_t)(4 * L));
        Kokkos::deep_copy(Kokkos::subview(fbuf_h, own), Kokkos::subview(fb, own));
        MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, fbuf_h.data(), fcnt.data(), fdsp.data(), MPI_DOUBLE, comm);
        Kokkos::deep_copy(Kokkos::subview(fb, all), Kokkos::subview(fbuf_h, all));
        o.perf.t_comm += wall() - t0;
        Kokkos::parallel_for("mstar_force_fill", Kokkos::RangePolicy<Exec>(0, (int)L), KOKKOS_LAMBDA(int lr) {
            const int s = slot0 + lr / N, i = lr % N;
            double ai[3] = {fb(4 * lr), fb(4 * lr + 1), fb(4 * lr + 2)};
            dd.extra_vindep(s, i, ai);
            dd.acc(s, i, 0) = ai[0]; dd.acc(s, i, 1) = ai[1]; dd.acc(s, i, 2) = ai[2];
            dd.u(s, i) = fb(4 * lr + 3);
        });
        o.perf.launches += 2;
    }
#endif

    // Newtonian force sums of the (slot, i) entries lr in [L0, L1), lr = (s - slot0) N + i: one team per entry, the j
    // loop a team reduction (A100: 3.3 ms per GBS step at N = 1024 against 18.5 ms with one thread per (slot, i) and a
    // sequential j loop; deterministic for a fixed team size). to_buf: the 4 sums (acc, u) into fbuf at 4 lr (MPI
    // sharing); else the extra accelerations added and acc, u written. One kernel for both, so that both get the same
    // team size (Kokkos::AUTO depends on the kernel) and the sums the same order: shared results are bitwise those of
    // one task on device engines too.
    void force_kernel(int slot0, long L0, long L1, bool to_buf, double* out_buf = nullptr) {
        if (L1 <= L0) return;
        const Dev dd = d;
        const int N = d.N;
#ifdef MSTAR_HAVE_MPI
        double* const out_ptr = out_buf ? out_buf : fbuf.data();
#else
        (void)out_buf;
#endif
        if constexpr (std::is_same<Exec, HostExecSpace>::value) {
            const bool plain = !dd.ss_mod && dd.n_sd == 0;
            const double G = dd.G;
            const double* __restrict__ mp = dd.mass.data();
            Kokkos::parallel_for("mstar_force_host", Kokkos::RangePolicy<Exec>(0, (int)(L1 - L0)),
                                 KOKKOS_LAMBDA(int idx) {
                const long lr = L0 + idx;
                const int s = slot0 + (int)(lr / N), i = (int)(lr % N);
                const double* __restrict__ px = &dd.posx(s, 0);
                const double* __restrict__ py = &dd.posy(s, 0);
                const double* __restrict__ pz = &dd.posz(s, 0);
                const double xi0 = px[i], xi1 = py[i], xi2 = pz[i];
                const int pbeg = dd.prox_off(i), pend = dd.prox_off(i + 1);
                double ax = 0, ay = 0, az = 0, ui = 0;
                int p = pbeg, j = 0;
                auto do_cart_span = [&](int j_end) {
                    if (plain) {
                        const int hi1 = j_end < i ? j_end : i;
                        for (int jj = j; jj < hi1; jj++) {
                            const double d0 = px[jj] - xi0, d1 = py[jj] - xi1, d2 = pz[jj] - xi2;
                            const double r2 = d0 * d0 + d1 * d1 + d2 * d2;
                            const double invr = 1.0 / sqrt(r2);
                            const double Ginvr3 = G * invr * invr * invr;
                            const double mj = mp[jj];
                            ax += mj * (d0 * Ginvr3); ay += mj * (d1 * Ginvr3); az += mj * (d2 * Ginvr3);
                        }
                        const int lo2 = j > i + 1 ? j : i + 1;
                        for (int jj = lo2; jj < j_end; jj++) {
                            const double d0 = px[jj] - xi0, d1 = py[jj] - xi1, d2 = pz[jj] - xi2;
                            const double r2 = d0 * d0 + d1 * d1 + d2 * d2;
                            const double invr = 1.0 / sqrt(r2);
                            const double Ginvr3 = G * invr * invr * invr;
                            const double mj = mp[jj];
                            ui += mj * invr;
                            ax += mj * (d0 * Ginvr3); ay += mj * (d1 * Ginvr3); az += mj * (d2 * Ginvr3);
                        }
                        j = j_end;
                    } else {
                        for (; j < j_end; j++) {
                            if (j == i) continue;
                            const double d0 = px[j] - xi0, d1 = py[j] - xi1, d2 = pz[j] - xi2;
                            const double r2 = d0 * d0 + d1 * d1 + d2 * d2;
                            double invr, Ginvr3;
                            if (!dd.pair_kernel(i, j, r2, invr, Ginvr3)) continue;
                            const double mj = mp[j];
                            if (j > i) ui += mj * invr;
                            ax += mj * (d0 * Ginvr3); ay += mj * (d1 * Ginvr3); az += mj * (d2 * Ginvr3);
                        }
                    }
                };
                while (p < pend) {
                    const int j_prox = dd.prox_nbr(p);
                    do_cart_span(j_prox);
                    const int dlen = dd.prox_len(p);
                    double d0 = 0, d1 = 0, d2 = 0;
                    for (int l = 0; l < dlen; l++) {
                        const int code = dd.prox_ep(p, l);
                        const int e = (code > 0 ? code : -code) - 1;
                        const double sg = code > 0 ? 1.0 : -1.0;
                        d0 += sg * dd.epos(s, e, 0);
                        d1 += sg * dd.epos(s, e, 1);
                        d2 += sg * dd.epos(s, e, 2);
                    }
                    const double r2 = d0 * d0 + d1 * d1 + d2 * d2;
                    double invr, Ginvr3;
                    if (dd.pair_kernel(i, j, r2, invr, Ginvr3)) {
                        const double mj = mp[j];
                        if (j > i) ui += mj * invr;
                        ax += mj * (d0 * Ginvr3); ay += mj * (d1 * Ginvr3); az += mj * (d2 * Ginvr3);
                    }
                    j++;
                    p++;
                }
                do_cart_span(N);
#ifdef MSTAR_HAVE_MPI
                if (to_buf) { out_ptr[4 * lr] = ax; out_ptr[4 * lr + 1] = ay; out_ptr[4 * lr + 2] = az; out_ptr[4 * lr + 3] = ui; return; }
#endif
                double ai[3] = {ax, ay, az};
                dd.extra_vindep(s, i, ai);
                dd.acc(s, i, 0) = ai[0]; dd.acc(s, i, 1) = ai[1]; dd.acc(s, i, 2) = ai[2];
                dd.u(s, i) = ui;
            });
            return;
        }
        Kokkos::parallel_for("mstar_force", Kokkos::TeamPolicy<Exec>((int)(L1 - L0), Kokkos::AUTO),
                             KOKKOS_LAMBDA(const Team& t) {
            const long lr = L0 + t.league_rank();
            const int s = slot0 + (int)(lr / N), i = (int)(lr % N);
            const double* __restrict__ px = &dd.posx(s, 0);
            const double* __restrict__ py = &dd.posy(s, 0);
            const double* __restrict__ pz = &dd.posz(s, 0);
            const double xi0 = px[i], xi1 = py[i], xi2 = pz[i];
            const int pbeg = dd.prox_off(i), pend = dd.prox_off(i + 1);
            Acc4 a;
            Kokkos::parallel_reduce(Kokkos::TeamThreadRange(t, N), [&](int j, Acc4& sum) {
                if (j == i) return;
                double dr[3], r2;
                int p = pbeg;
                for (; p < pend && dd.prox_nbr(p) < j; p++) {}
                if (p < pend && dd.prox_nbr(p) == j) {
                    const int dlen = dd.prox_len(p);
                    double d0 = 0, d1 = 0, d2 = 0;
                    for (int l = 0; l < dlen; l++) {
                        const int code = dd.prox_ep(p, l);
                        const int e = (code > 0 ? code : -code) - 1;
                        const double sg = code > 0 ? 1.0 : -1.0;
                        d0 += sg * dd.epos(s, e, 0); d1 += sg * dd.epos(s, e, 1); d2 += sg * dd.epos(s, e, 2);
                    }
                    dr[0] = d0; dr[1] = d1; dr[2] = d2;
                    r2 = d0 * d0 + d1 * d1 + d2 * d2;
                } else {
                    const double d0 = px[j] - xi0, d1 = py[j] - xi1, d2 = pz[j] - xi2;
                    dr[0] = d0; dr[1] = d1; dr[2] = d2;
                    r2 = d0 * d0 + d1 * d1 + d2 * d2;
                }
                double invr, Ginvr3;
                if (!dd.pair_kernel(i, j, r2, invr, Ginvr3)) return;
                const double mj = dd.mass(j);
                if (j > i) sum.u += mj * invr;
                sum.x += mj * (dr[0] * Ginvr3);
                sum.y += mj * (dr[1] * Ginvr3);
                sum.z += mj * (dr[2] * Ginvr3);
            }, Kokkos::Sum<Acc4>(a));
            Kokkos::single(Kokkos::PerTeam(t), [&]() {
#ifdef MSTAR_HAVE_MPI
                if (to_buf) { out_ptr[4 * lr] = a.x; out_ptr[4 * lr + 1] = a.y; out_ptr[4 * lr + 2] = a.z; out_ptr[4 * lr + 3] = a.u; return; }
#endif
                double ai[3] = {a.x, a.y, a.z};
                dd.extra_vindep(s, i, ai);
                dd.acc(s, i, 0) = ai[0]; dd.acc(s, i, 1) = ai[1]; dd.acc(s, i, 2) = ai[2];
                dd.u(s, i) = a.u;
            });
        });
    }

    // Forces (acc, u) of nslots consecutive slots from slot0: one team per (slot, i)
    void launch_force(int slot0, int nslots) {
        const double tf0 = wall();
#ifdef MSTAR_HAVE_MPI
        if (share) {
            launch_force_shared(slot0, nslots);
            o.perf.t_force += wall() - tf0;
            return;
        }
#endif
        force_kernel(slot0, 0, (long)nslots * d.N, false);
        o.perf.launches++;
        o.perf.t_force += wall() - tf0;
    }
    // T, U (from u), B = U - T of slot s, and the result vector
    void launch_energy(int s) {
        const Dev dd = d;
        Kokkos::parallel_for("mstar_energy", Kokkos::TeamPolicy<Exec>(1, Kokkos::AUTO),
                             KOKKOS_LAMBDA(const Team& t) {
            const double T = dd.team_T(t, s);
            dd.team_U(t, s);
            Kokkos::single(Kokkos::PerTeam(t), [&]() {
                dd.scal(s, S_T) = T;
                dd.scal(s, S_B) = dd.scal(s, S_U) - T;
            });
        });
        o.perf.launches++;
    }
    // compute_total_energy for slot s (forces kernel for u, then T, U)
    void total_energy(int s) {
        launch_force(s, 1);
        launch_energy(s);
    }

    // first colliding pair (smallest i N + j) of slot s into ckey; dt_step from the times of slots s and s_prev
    void launch_collision(int s, int s_prev) {
        const Dev dd = d;
        const int N = d.N;
        const Kokkos::View<long, Mem> key = ckey;
        if (!coll_on) {
            Kokkos::parallel_for("mstar_coll0", Kokkos::RangePolicy<Exec>(0, 1), KOKKOS_LAMBDA(int) { key() = -1; });
            o.perf.launches++;
            return;
        }
        const auto body = KOKKOS_LAMBDA(int i, long& mn) {
            const double dts = s_prev >= 0 ? dd.scal(s, S_TIME) - dd.scal(s_prev, S_TIME) : 0.0;
            for (int j = i + 1; j < N; j++) {
                double rsep, rc;
                int ty;
                if (dd.cmode == 2 ? dd.pair_contact(s, s_prev, i, j) : dd.pair_collides(s, i, j, fabs(dts), rsep, rc, ty)) {
                    const long kq = (long)i * N + j;
                    if (kq < mn) mn = kq;
                    break;
                }
            }
        };
#ifdef MSTAR_HAVE_MPI
        if (share) {
            const int i0 = mrank, st = msize;
            long loc = Kokkos::reduction_identity<long>::min();
            Kokkos::parallel_reduce("mstar_coll_share", Kokkos::RangePolicy<Exec>(0, stride_count(0, N)),
                                    KOKKOS_LAMBDA(int q, long& mn) { body(i0 + q * st, mn); }, Kokkos::Min<long>(loc));
            all_min(loc, MPI_LONG);
            Kokkos::deep_copy(key, loc);
            o.perf.launches++;
            return;
        }
#endif
        Kokkos::parallel_reduce("mstar_coll", Kokkos::RangePolicy<Exec>(0, N), body, Kokkos::Min<long, Mem>(key));
        o.perf.launches++;
    }
    // collision result of slot s into res(7..10)
    void launch_collision_res(int s, int s_prev) {
        const Dev dd = d;
        const int N = d.N;
        const Kokkos::View<long, Mem> key = ckey;
        const V<double*> r = res;
        Kokkos::parallel_for("mstar_cres", Kokkos::RangePolicy<Exec>(0, 1), KOKKOS_LAMBDA(int) {
            const long kq = key();
            r(7) = -1;
            if (kq < 0 || kq == Kokkos::reduction_identity<long>::min()) return;
            const int i = (int)(kq / N), j = (int)(kq % N);
            const double dts = s_prev >= 0 ? dd.scal(s, S_TIME) - dd.scal(s_prev, S_TIME) : 0.0;
            double rsep = 0, rc = 0;
            int ty = 0;
            if (dd.cmode == 1) dd.pair_collides(s, i, j, fabs(dts), rsep, rc, ty);
            r(7) = (double)kq; r(8) = rsep; r(9) = rc; r(10) = ty;
        });
        o.perf.launches++;
    }

    // First crossing (fraction of the step) of a softening-kernel break point that needs a landing, by a softened pair
    // between slot s_prev (step start) and slot s (step end), into kink (2: none); integration.c softening_kink_theta
    void launch_kink(int s, int s_prev) {
        const Dev dd = d;
        const int N = d.N;
        const Kokkos::View<double, Mem> th = kink;
        if (!kink_on) return;
        const double tol = o.options.gbs_relative_tolerance * o.options.softening_kink_error_ratio;
        const auto body = KOKKOS_LAMBDA(int i, double& mn) {
            const double dt = dd.scal(s, S_TIME) - dd.scal(s_prev, S_TIME);
            for (int j = i + 1; j < N; j++) {
                double dr0[3], dv0[3], dr1[3], dv1[3];
                for (int k = 0; k < 3; k++) {
                    dr0[k] = dd.pos(s_prev, j, k) - dd.pos(s_prev, i, k);
                    dv0[k] = dd.vel(s_prev, j, k) - dd.vel(s_prev, i, k);
                    dr1[k] = dd.pos(s, j, k) - dd.pos(s, i, k);
                    dv1[k] = dd.vel(s, j, k) - dd.vel(s, i, k);
                }
                const double GM = dd.G * (dd.mass(i) + dd.mass(j));
                const double t = detail::softening_kink_theta(dr0, dv0, dr1, dv1, dt, dd.soft, GM, tol);
                if (t < mn) mn = t;
            }
        };
#ifdef MSTAR_HAVE_MPI
        if (share) {
            const int i0 = dd.Npn + mrank, st = msize;
            double loc = Kokkos::reduction_identity<double>::min();
            Kokkos::parallel_reduce("mstar_kink_share", Kokkos::RangePolicy<Exec>(0, stride_count(dd.Npn, N)),
                                    KOKKOS_LAMBDA(int q, double& mn) { body(i0 + q * st, mn); }, Kokkos::Min<double>(loc));
            all_min(loc, MPI_DOUBLE);
            Kokkos::deep_copy(th, loc);
            o.perf.launches++;
            return;
        }
#endif
        Kokkos::parallel_reduce("mstar_kink", Kokkos::RangePolicy<Exec>(dd.Npn, N), body, Kokkos::Min<double, Mem>(th));
        o.perf.launches++;
    }

    // First contact crossing (fraction of the step, 2: none) of a non-PN pair with collision radii between slot s_prev
    // (step start) and slot s (step end), and its pair key: r^2 over the step is the cubic Hermite interpolant of the end
    // values and slopes (as for the softening kink), so a contact inside the step (also a grazing passage that leaves
    // contact again before the step ends) is located instead of being found only at the step end
    void launch_contact_theta(int s, int s_prev) {
        const Dev dd = d;
        const int N = d.N;
        const Kokkos::View<double, Mem> th = cth;
        const Kokkos::View<long, Mem> key = cthkey;
        if (!cland_on) return;
        auto theta_of = [=] KOKKOS_FUNCTION (int i, int j) -> double {
            if (i < dd.Npn || !(dd.crad(i) > 0) || !(dd.crad(j) > 0)) return 2.0;
            detail::HermiteR2 p{0, 0, 0, 0};
            const double dt = dd.scal(s, S_TIME) - dd.scal(s_prev, S_TIME);
            for (int k = 0; k < 3; k++) {
                const double r0 = dd.pos(s_prev, j, k) - dd.pos(s_prev, i, k), v0 = dd.vel(s_prev, j, k) - dd.vel(s_prev, i, k);
                const double r1 = dd.pos(s, j, k) - dd.pos(s, i, k), v1 = dd.vel(s, j, k) - dd.vel(s, i, k);
                p.g0 += r0 * r0; p.g1 += r1 * r1; p.d0 += r0 * v0; p.d1 += r1 * v1;
            }
            p.d0 *= 2 * dt;
            p.d1 *= 2 * dt;
            const double rc = dd.crad(i) + dd.crad(j);
            if (!(p.g0 > rc * rc)) return 2.0;   // the start is already in contact: the step-end rule handles it
            return p.first_crossing(rc * rc);
        };
        const auto body_th = KOKKOS_LAMBDA(int i, double& mn) {
            for (int j = i + 1; j < N; j++) { const double t = theta_of(i, j); if (t < mn) mn = t; }
        };
        const auto body_key = KOKKOS_LAMBDA(int i, long& mn) {
            const double tmin = th();
            if (!(tmin < 2.0)) return;
            for (int j = i + 1; j < N; j++)
                if (theta_of(i, j) <= tmin) { const long kq = (long)i * N + j; if (kq < mn) mn = kq; break; }
        };
#ifdef MSTAR_HAVE_MPI
        if (share) {
            const int i0 = mrank, st = msize, n = stride_count(0, N);
            double loc = Kokkos::reduction_identity<double>::min();
            Kokkos::parallel_reduce("mstar_cth_share", Kokkos::RangePolicy<Exec>(0, n),
                                    KOKKOS_LAMBDA(int q, double& mn) { body_th(i0 + q * st, mn); }, Kokkos::Min<double>(loc));
            all_min(loc, MPI_DOUBLE);
            Kokkos::deep_copy(th, loc);   // the pair search below needs the earliest crossing of all tasks
            long lock = Kokkos::reduction_identity<long>::min();
            Kokkos::parallel_reduce("mstar_cthkey_share", Kokkos::RangePolicy<Exec>(0, n),
                                    KOKKOS_LAMBDA(int q, long& mn) { body_key(i0 + q * st, mn); }, Kokkos::Min<long>(lock));
            all_min(lock, MPI_LONG);
            Kokkos::deep_copy(key, lock);
            o.perf.launches += 2;
            return;
        }
#endif
        Kokkos::parallel_reduce("mstar_cth", Kokkos::RangePolicy<Exec>(0, N), body_th, Kokkos::Min<double, Mem>(th));
        Kokkos::parallel_reduce("mstar_cthkey", Kokkos::RangePolicy<Exec>(0, N), body_key, Kokkos::Min<long, Mem>(key));
        o.perf.launches += 2;
    }

    // estimate_initial_timestep on slot s
    double initial_timestep(int s) {
        const Dev dd = d;
        double t2min = DBL_MAX;
        const int N = d.N;
        const auto body = KOKKOS_LAMBDA(int i, double& mn) {
            const double mi = dd.mass(i);
            const int Li = dd.level(i);
            for (int j = i + 1; j < N; j++) {
                if (dd.no_ss && i >= dd.Npn && j >= dd.Npn) continue;
                const double mj = dd.mass(j);
                const int Lj = dd.level(j);
                double r2 = 0, v2 = 0;
                int path[MAX_ND], sign[MAX_ND], dd_ = 0;
                bool proximity = false;
                if (abs(Li - Lj) < dd.Nd) proximity = dd.prox(j, i, dd_, path, sign);
                if (proximity) {
                    for (int k = 0; k < 3; k++) {
                        double dr = 0, dv = 0;
                        for (int l = 0; l < dd_; l++) {
                            dr += sign[l] * dd.epos(s, path[l], k);
                            dv += sign[l] * dd.evel(s, path[l], k);
                        }
                        r2 += dr * dr;
                        v2 += dv * dv;
                    }
                } else {
                    for (int k = 0; k < 3; k++) {
                        const double dr = dd.pos(s, j, k) - dd.pos(s, i, k);
                        r2 += dr * dr;
                        const double dv = dd.vel(s, j, k) - dd.vel(s, i, k);
                        v2 += dv * dv;
                    }
                }
                const double invr = softened_inverse_r(sqrt(r2), i < dd.Npn || j < dd.Npn ? 0. : dd.soft);
                double t2 = 1. / (invr * (invr * v2 + dd.G * (mi + mj)));
                if (dd.n_sd > 0 && dd.sd_partner(i) == j) {
                    const double sdi = dd.sd_inv_p(i);
                    t2 /= (sdi * sdi);
                }
                mn = t2 < mn ? t2 : mn;
            }
        };
#ifdef MSTAR_HAVE_MPI
        if (share) {
            const int i0 = mrank, st = msize;
            Kokkos::parallel_reduce("mstar_dt0_share", Kokkos::RangePolicy<Exec>(0, stride_count(0, N)),
                                    KOKKOS_LAMBDA(int q, double& mn) { body(i0 + q * st, mn); }, Kokkos::Min<double>(t2min));
            all_min(t2min, MPI_DOUBLE);
        } else
#endif
        Kokkos::parallel_reduce("mstar_dt0", Kokkos::RangePolicy<Exec>(0, N), body, Kokkos::Min<double>(t2min));
        o.perf.launches++;
        return 0.05 * std::sqrt(t2min);
    }

    // One GBS step attempt with fictitious step H: all k rows from the base slot, extrapolation, candidate state.
    // Returns after one device->host copy of res.
    void gbs_step(double H) {
        const int k = gbs_k, N = d.N, bs = bslot;
        const Dev dd = d;
        bool team_rows = N <= (std::is_same<Exec, HostExecSpace>::value ? o.options.team_rows_max_n : o.options.team_rows_max_n_device);
#ifdef MSTAR_HAVE_MPI
        if (share) team_rows = false;   // the shared force launches belong to the staged path
#endif
        if (team_rows) {
            Kokkos::parallel_for("mstar_rows_team", Kokkos::TeamPolicy<Exec>(k, Kokkos::AUTO),
                                 KOKKOS_LAMBDA(const Team& t) {
                const int ri = t.league_rank(), s = ri, nsub = 2 * (ri + 1);
                const double h = H / nsub;
                dd.team_copy(t, bs, s);
                dd.team_set_aux(t, s);
                dd.team_drift(t, s, h / 2);
                for (int st = 0; st < nsub; st++) {
                    dd.team_force(t, s);
                    dd.team_kick(t, s, h);
                    dd.team_drift(t, s, st == nsub - 1 ? h / 2 : h);
                }
                dd.team_pack(t, s, ri);
            });
            o.perf.launches++;
        } else {
            Kokkos::parallel_for("mstar_rows_start", Kokkos::TeamPolicy<Exec>(k, Kokkos::AUTO),
                                 KOKKOS_LAMBDA(const Team& t) {
                const int ri = t.league_rank(), s = ri;
                const double h = H / (2 * (ri + 1));
                dd.team_copy(t, bs, s);
                dd.team_set_aux(t, s);
                dd.team_drift(t, s, h / 2);
            });
            o.perf.launches++;
            for (int st = 0; st < 2 * k; st++) {
                const int ri0 = st / 2;   // rows with 2 (ri + 1) > st
                launch_force(ri0, k - ri0);
                Kokkos::parallel_for("mstar_rows_kd", Kokkos::TeamPolicy<Exec>(k - ri0, Kokkos::AUTO),
                                     KOKKOS_LAMBDA(const Team& t) {
                    const int ri = ri0 + t.league_rank(), s = ri, nsub = 2 * (ri + 1);
                    const double h = H / nsub;
                    dd.team_U(t, s);
                    dd.team_kick(t, s, h);
                    const bool last = st == nsub - 1;
                    dd.team_drift(t, s, last ? h / 2 : h);
                    if (last) dd.team_pack(t, s, ri);
                });
                o.perf.launches++;
            }
        }
        // extrapolation (gbs_extrapolate / extrapolate_single_variable)
        const Kokkos::View<ErrVal, Mem> errv = errview;
        const double atol = o.options.gbs_absolute_tolerance, otol = o.options.output_time_absolute_tolerance;
        const int KR = d.kmax;
        const int nv = d.nvars;
        other_norm_ok = false;
        if (o.options.gbs_error_norm != 0 || o.options.gbs_error_diag) {
            // the same extrapolation by 3-vector (variable 0, the time, alone; then root position, root velocity,
            // edge positions, edge velocities, spins; last B and W), with both error measures
            const int ngroups = 1 + (nv - 1) / 3 + 1;
            ErrVal2 e2;
            Kokkos::parallel_reduce("mstar_extrap_vec", Kokkos::RangePolicy<Exec>(0, ngroups),
                                    KOKKOS_LAMBDA(int g, ErrVal2& e) {
                const int v0 = g == 0 ? 0 : (g == ngroups - 1 ? nv : 1 + 3 * (g - 1));
                const int nc = g == 0 ? 1 : (g == ngroups - 1 ? 3 : 3);
                double res[3], raw[3], dr[3], dl[3], norm2 = 0;   // raw: the last row, the scale of the C rule
                for (int c = 0; c < nc; c++) {
                    const int v = v0 + c;
                    double tt[MAX_K];
                    for (int j = 0; j < k; j++) tt[j] = dd.data(j, v);
                    raw[c] = tt[k - 1];
                    for (int j = 0; j < k - 1; j++) {
                        for (int i = k - 1; i >= j + 1; i--) {
                            const double ratio = (double)(2 * (i + 1)) / (double)(2 * (i - j));
                            const double nterm = ratio * ratio;
                            tt[i] = (nterm * tt[i] - tt[i - 1]) / (nterm - 1.0);
                        }
                    }
                    res[c] = tt[k - 1];
                    dr[c] = fabs(tt[k - 1] - tt[k - 2]);
                    dl[c] = fabs(tt[k - 2] - tt[k - 3]);
                    norm2 += raw[c] * raw[c];
                    if (v >= nv || Kokkos::isfinite(res[c])) dd.data(KR, v) = res[c];
                }
                if (v0 >= nv) return;   // B, W: extrapolated, not error controlled
                for (int c = 0; c < nc; c++)
                    if (!Kokkos::isfinite(res[c])) { e.bad = 1; return; }
                double vscal = sqrt(norm2) + atol;
                if (g == 0) vscal += otol;
                for (int c = 0; c < nc; c++) {
                    double yscal = fabs(raw[c]) + atol;
                    if (g == 0) yscal += otol;
                    if (dr[c] / yscal > e.c0) e.c0 = dr[c] / yscal;
                    if (dl[c] / yscal > e.c1) e.c1 = dl[c] / yscal;
                    if (dr[c] / vscal > e.v0) e.v0 = dr[c] / vscal;
                    if (dl[c] / vscal > e.v1) e.v1 = dl[c] / vscal;
                }
            }, Kokkos::Sum<ErrVal2>(e2));
            const bool vec = o.options.gbs_error_norm != 0;
            ErrVal use;
            use.e0 = vec ? e2.v0 : e2.c0;
            use.e1 = vec ? e2.v1 : e2.c1;
            use.bad = e2.bad;
            Kokkos::deep_copy(errv, use);
            other_norm_ok = !e2.bad && (vec ? e2.c0 : e2.v0) < o.options.gbs_relative_tolerance;
            o.perf.launches++;
        } else
        Kokkos::parallel_reduce("mstar_extrap", Kokkos::RangePolicy<Exec>(0, d.nvars + 3),
                                KOKKOS_LAMBDA(int v, ErrVal& e) {
            double tt[MAX_K];
            for (int j = 0; j < k; j++) tt[j] = dd.data(j, v);
            double yscal = fabs(tt[k - 1]) + atol;
            if (v == 0) yscal += otol;
            for (int j = 0; j < k - 1; j++) {
                for (int i = k - 1; i >= j + 1; i--) {
                    const double ratio = (double)(2 * (i + 1)) / (double)(2 * (i - j));
                    const double nterm = ratio * ratio;
                    tt[i] = (nterm * tt[i] - tt[i - 1]) / (nterm - 1.0);
                }
            }
            const double result = tt[k - 1];
            if (v >= nv) { dd.data(KR, v) = result; return; }   // B, W: extrapolated, not error controlled
            if (!Kokkos::isfinite(result)) { e.bad = 1; return; }
            dd.data(KR, v) = result;
            const double er = fabs(tt[k - 1] - tt[k - 2]) / yscal;
            const double el = fabs(tt[k - 2] - tt[k - 3]) / yscal;
            if (er > e.e0) e.e0 = er;
            if (el > e.e1) e.e1 = el;
        }, Kokkos::Sum<ErrVal, Mem>(errv));
        o.perf.launches++;
        // candidate state from the extrapolated row (computed whether or not the step converged; garbage when the
        // extrapolation was not finite, then discarded)
        const int cs = cslot;
        {
            Kokkos::parallel_for("mstar_unpack", Kokkos::TeamPolicy<Exec>(1, Kokkos::AUTO),
                                 KOKKOS_LAMBDA(const Team& t) { dd.team_unpack(t, cs, KR); });
            o.perf.launches++;
            total_energy(cs);
            launch_collision(cs, bs);
            launch_collision_res(cs, bs);
            launch_kink(cs, bs);
            launch_contact_theta(cs, bs);
            const Kokkos::View<double, Mem> th = kink;
            const bool kon = kink_on;
            const Kokkos::View<double, Mem> cthv = cth;
            const Kokkos::View<long, Mem> cthk = cthkey;
            const bool clon = cland_on;
            const V<double*> r = res;
            const int Npn = d.Npn;
            Kokkos::parallel_for("mstar_res", Kokkos::RangePolicy<Exec>(0, 1), KOKKOS_LAMBDA(int) {
                r(0) = dd.scal(cs, S_T);
                r(1) = dd.scal(cs, S_U);
                r(2) = dd.scal(cs, S_TIME);
                r(3) = errv().e0;
                r(4) = errv().e1;
                r(5) = errv().bad;
                r(6) = dd.data(KR, nv);
                r(11) = dd.data(KR, nv + 1);
                r(15) = dd.data(KR, nv + 2);
                r(12) = kon && th() < 2.0 ? th() : 2.0;
                r(13) = clon && cthv() < 2.0 ? cthv() : 2.0;
                r(14) = clon && cthv() < 2.0 ? (double)cthk() : -1.0;
                for (int i = 0; i < Npn; i++)
                    for (int q = 0; q < 3; q++) r(RES_PN + 3 * i + q) = dd.pos(cs, i, q);
            });
            o.perf.launches++;
            const double t0 = wall();
            Kokkos::deep_copy(h_res, res);
            o.perf.t_sync += wall() - t0;
        }
        last_err.e0 = h_res(3);
        last_err.e1 = h_res(4);
        last_err.bad = h_res(5) != 0;
#ifdef MSTAR_HAVE_MPI
        if (share) {   // a task that differs here would take another order or step next and stall the others
            std::uint64_t h = fnv(1469598103934665603ULL, &k, sizeof(int));
            h = fnv(h, &H, sizeof(double));
            h = fnv(h, h_res.data(), 8 * sizeof(double));
            if (h_res(7) >= 0) h = fnv(h, h_res.data() + 8, 3 * sizeof(double));   // 8..10 are set with a collision only
            h = fnv(h, h_res.data() + 11, (h_res.extent(0) - 11) * sizeof(double));
            verify_same("the result of a GBS step", h);
        }
#endif
    }
    ErrVal last_err;
    bool other_norm_ok = false;   // gbs_error_diag: the last step is within tolerance by the other error rule
    Kokkos::View<ErrVal, Mem> errview;
};

// ---------------------------------------------------------------------------------------------------------------

struct System::Impl {
    Engine<ExecSpace>* dev = nullptr;       // device engine (the default execution space)
    Engine<HostExecSpace>* host = nullptr;  // host engine (small groups; the only one in host builds)
#ifdef MSTAR_HAVE_MPI
    MPI_Comm comm = MPI_COMM_NULL;          // set_mpi_fcomm
    bool own_comm = false;
#endif
};

#ifdef MSTAR_HAVE_MPI
namespace {
MPI_Comm g_default_comm = MPI_COMM_NULL;   // MpiSession: communicator of Systems without their own
int g_default_min_n = 128;                 // Options::mpi_min_n < 0
// run_on between the entry and exit checks of the sharing tasks
template <class Exec>
bool run_shared(System& S, Engine<Exec>& im, double time_interval, MPI_Comm comm);
}  // namespace
void System::set_mpi_fcomm(int fortran_comm) {
    impl_->comm = MPI_Comm_f2c((MPI_Fint)fortran_comm);
    impl_->own_comm = true;
}
void System::clear_mpi_comm() {
    impl_->comm = MPI_COMM_NULL;
    impl_->own_comm = false;
}
bool mpi_enabled() { return true; }
MpiSession::MpiSession(int& argc, char**& argv) {
    int on = 0;
    MPI_Initialized(&on);
    if (!on) {
        MPI_Init(&argc, &argv);
        owns_ = true;
    }
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    g_default_comm = MPI_COMM_WORLD;
    if (const char* e = std::getenv("MSTAR_MPI_MIN_N")) g_default_min_n = std::atoi(e);
}
MpiSession::~MpiSession() {
    g_default_comm = MPI_COMM_NULL;
    g_default_min_n = 128;
    int off = 0;
    MPI_Finalized(&off);
    if (owns_ && !off) MPI_Finalize();
}
#else
void System::set_mpi_fcomm(int) { throw std::runtime_error("MSTAR: built without MPI (MSTAR_ENABLE_MPI)"); }
void System::clear_mpi_comm() {}
bool mpi_enabled() { return false; }
MpiSession::MpiSession(int&, char**&) {}
MpiSession::~MpiSession() {}
#endif

System::System(int num_pn, int num_other) : impl_(new Impl) { reset(num_pn, num_other); }
System::~System() {
    delete impl_->dev;
    if ((void*)impl_->host != (void*)impl_->dev) delete impl_->host;
    delete impl_;
}
void System::reset(int num_pn, int num_other) {
    if (num_pn < 0 || num_other < 0) throw std::invalid_argument("MSTAR: negative particle count");
    perf = PerformanceCounters();
    mergers.clear();
    perturbers.clear();
    collision_radius.clear();
    stop_collisions = StopCollisions();
    pn_dB = ext_work = sd_dE = 0;
    time = 0;
    num_particles = num_pn + num_other;
    num_pn_particles = num_pn;
    const int n = num_particles;
    mass.assign(n, 0.0);
    pos.assign(3 * n, 0.0);
    vel.assign(3 * n, 0.0);
    spin.assign(3 * num_pn, 0.0);
    extra_index.resize(n);
    for (int i = 0; i < n; i++) extra_index[i] = i;
}

void System::set_particle(int i, double m, const double x[3], const double v[3]) {
    mass.at(i) = m;
    for (int k = 0; k < 3; k++) { pos.at(3 * i + k) = x[k]; vel.at(3 * i + k) = v[k]; }
}

void System::into_com_frame(double cp[3], double cv[3]) {
    double M = 0;
    for (int k = 0; k < 3; k++) cp[k] = cv[k] = 0;
    for (int i = 0; i < num_particles; i++) {
        M += mass[i];
        for (int k = 0; k < 3; k++) { cp[k] += mass[i] * pos[3 * i + k]; cv[k] += mass[i] * vel[3 * i + k]; }
    }
    for (int k = 0; k < 3; k++) { cp[k] /= M; cv[k] /= M; }
    for (int i = 0; i < num_particles; i++)
        for (int k = 0; k < 3; k++) { pos[3 * i + k] -= cp[k]; vel[3 * i + k] -= cv[k]; }
}

double System::external_tide_potential() const {
    if (!options.enable_external_tide) return 0;
    const double* t = options.external_tidal_tensor;
    const double T[3][3] = {{t[0], t[3], t[5]}, {t[3], t[1], t[4]}, {t[5], t[4], t[2]}};
    double U = 0;
    for (int i = 0; i < num_particles; i++) {
        const double* x = &pos[3 * i];
        double a[3];
        for (int k = 0; k < 3; k++) a[k] = T[k][0] * x[0] + T[k][1] * x[1] + T[k][2] * x[2];
        U += 0.5 * mass[i] * (a[0] * x[0] + a[1] * x[1] + a[2] * x[2]);
    }
    return U;
}

double System::energy() const {
    const double G = constants.G, h = options.star_star_softening;
    const int n = num_particles, npn = num_pn_particles;
    double T = 0, U = 0;
    for (int i = 0; i < n; i++) {
        const double* v = &vel[3 * i];
        T += 0.5 * mass[i] * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        for (int j = i + 1; j < n; j++) {
            const bool ss = i >= npn && j >= npn;
            if (ss && options.no_star_star_gravity) continue;
            double r2 = 0;
            for (int k = 0; k < 3; k++) r2 += (pos[3 * i + k] - pos[3 * j + k]) * (pos[3 * i + k] - pos[3 * j + k]);
            U += G * mass[i] * mass[j] * softened_inverse_r(std::sqrt(r2), ss ? h : 0.0);
        }
    }
    return T - U - external_tide_potential();
}

namespace {
int num_gbs_substeps(int row) { return 2 * row; }
int gbs_total_cost(int k) {
    int sum = 1;
    for (int i = 1; i <= k; ++i) sum += num_gbs_substeps(i);
    return k < 1 ? 0 : sum;
}
double gbs_new_stepsize_fac(double scaled_err, int k) { return 0.94 * std::pow(0.65 / scaled_err, 1.0 / (2 * k - 1)); }

void trivial_propagation(System& S, double dt) {
    for (int i = 0; i < S.num_particles; ++i)
        for (int k = 0; k < 3; ++k) S.pos[3 * i + k] += S.vel[3 * i + k] * dt;
}

// ketju_run_integrator on engine im. The time runs from 0 during the call (S.time relative), merger records get the
// absolute time.
template <class Exec>
bool run_on(System& S, Engine<Exec>& im, double time_interval) {
    const double tw0 = wall();
    PerformanceCounters& perf = S.perf;
    const Options& opt = S.options;
    const double t_start = S.time;
    S.pn_dB = 0;
    S.ext_work = 0;
    S.sd_dE = 0;
    S.step_log.clear();
    auto& sc = S.stop_collisions;
    sc.i = sc.j = -1;
    sc.type = 0;
    sc.r_sep = sc.r_coll = 0;
    const bool merge_mode = (int)S.collision_radius.size() == S.num_particles && S.num_particles > 0;
    double collision_dE = 0;   // energy booked by contact collisions
    // contact collisions already present (C: the first in-loop check, contact only)
    if (merge_mode && S.num_particles >= 2 && time_interval > 0)
        detail::star_collisions(S, nullptr, 0, &collision_dE);
    if (S.num_particles < 2) {
        trivial_propagation(S, time_interval);
        S.time = t_start + time_interval;
        perf.t_total += wall() - tw0;
        return true;
    }
    const double initial_collision_dE = collision_dE;
    const double U_tide0 = S.external_tide_potential();
    im.allocate();
    Kokkos::deep_copy(im.d.accvd, 0.0);   // bodies without velocity-dependent forces keep zero
    im.gbs_k = 4;   // the documented minimum order (allocate requires gbs_kmax >= 4)
    S.time = 0;
    im.upload_state(im.bslot);
    int steps_since_reconstruction = 0;
    im.total_energy(im.bslot);
    auto read_scal = [&](int s, int q) {
        double v;
        Kokkos::deep_copy(v, Kokkos::subview(im.d.scal, s, q));
        return v;
    };
    double U = read_scal(im.bslot, S_U);
    double B_now = read_scal(im.bslot, S_B);
    // The uploaded state is already after any contacts present at entry. Recover the energy before those
    // collisions: their work remains included in collision_dE below, exactly once over the whole run call.
    const double initial_E = -B_now - U_tide0 - initial_collision_dE;   // T - U - U_tide at entry
    auto take_collision = [&]() {
        const long kq = (long)im.h_res(7);
        sc.i = (int)(kq / S.num_particles);
        sc.j = (int)(kq % S.num_particles);
        sc.r_sep = im.h_res(8);
        sc.r_coll = im.h_res(9);
        sc.type = (int)im.h_res(10);
    };
    if (im.coll_on && !merge_mode) {   // stop rule: a pair already inside its collision distance
        im.launch_collision(im.bslot, -1);
        im.launch_collision_res(im.bslot, -1);
        Kokkos::deep_copy(im.h_res, im.res);
        if (im.h_res(7) >= 0) {
            take_collision();
            double t;
            im.download_state(im.bslot, t);
            S.time = t_start;
            perf.t_total += wall() - tw0;
            return true;
        }
    }
    if (opt.enable_sdar) {
        double p_eff = DBL_MAX;
        if (im.update_sdar(im.bslot, false, p_eff)) {
            im.total_energy(im.bslot);
            U = read_scal(im.bslot, S_U);
            B_now = read_scal(im.bslot, S_B);
        }
    }
    // state of slot bslot changed on the host (mergers, collisions): upload and restart the step sequence there
    auto reupload = [&](double t_now) {
        im.allocate();
        im.upload_state(im.bslot);
        Kokkos::deep_copy(Kokkos::subview(im.d.scal, im.bslot, (int)S_TIME), t_now);
        steps_since_reconstruction = 0;
        if (opt.enable_sdar) {
            double p_eff = DBL_MAX;
            im.update_sdar(im.bslot, false, p_eff);
        }
        im.total_energy(im.bslot);
        U = read_scal(im.bslot, S_U);
        B_now = read_scal(im.bslot, S_B);
    };
    double dt = std::copysign(1.0, time_interval) * std::fmin(im.initial_timestep(im.bslot), std::fabs(time_interval) / 2);
    double Hstep = dt * U;
    bool finished = false, ok = true;
    int kink_retries = 0;   // consecutive landing retries of the current step
    int contact_retries = 0;   // consecutive contact-landing retries of the current step
    std::vector<double> xp, vp;   // previous accepted state (collision pericentre test)
    do {
        if (opt.enable_bh_mergers && Hstep > 0 && detail::bh_merger_due(S)) {
            // pos holds the current PN positions (upload / res copy); the merger needs the full current state
            if (opt.enable_sdar) { double p_eff; im.update_sdar(im.bslot, true, p_eff); }
            double t_now;
            im.download_state(im.bslot, t_now);
            S.time = t_start + t_now;
            const int num_merged = detail::do_bh_mergers(S);
            S.time = t_now;
            if (num_merged) {
                if (S.num_particles < 2) {
                    trivial_propagation(S, time_interval - t_now);
                    S.time = time_interval;
                    break;
                }
                reupload(t_now);
                if (opt.enable_sdar) {
                    dt = std::copysign(1.0, time_interval) * std::fmin(im.initial_timestep(im.bslot), std::fabs(time_interval - t_now) / 2);
                    Hstep = dt * U;
                }
            } else if (opt.enable_sdar) {
                double p_eff = DBL_MAX;
                if (im.update_sdar(im.bslot, false, p_eff)) {
                    im.total_energy(im.bslot);
                    U = read_scal(im.bslot, S_U);
                    B_now = read_scal(im.bslot, S_B);
                }
            }
        }
        const int k = im.gbs_k;
        const double Hstep_attempted = Hstep;
        im.gbs_step(Hstep);
        const ErrVal err = im.last_err;
        double e0 = err.e0, e1 = err.e1;
        if (err.bad) e0 = opt.gbs_relative_tolerance * 0.65 / std::pow(0.1, 2 * k - 1);
        const double tol = opt.gbs_relative_tolerance;
        const double scaled_err = e0 / tol, scaled_err_lower = e1 / tol;
        const bool converged = e0 < tol;
        int new_k = k;
        double Hstep_new_k;
        if (converged) {
            double H_k = Hstep * gbs_new_stepsize_fac(scaled_err, k);
            const double H_km1 = Hstep * gbs_new_stepsize_fac(scaled_err_lower, k - 1);
            const int A_k = gbs_total_cost(k), A_km1 = gbs_total_cost(k - 1);
            const double W_k = A_k / H_k, W_km1 = A_km1 / H_km1;
            double Hnext = H_k;
            if (W_k / W_km1 < 0.9 && k + 1 <= opt.gbs_kmax) {
                new_k = k + 1;
                Hnext = (H_k * gbs_total_cost(k + 1)) / A_k;
            } else if (W_km1 / W_k < 0.9 && k > 4) {
                new_k = k - 1;
                Hnext = H_km1;
            }
            if (opt.gbs_growth_limit == 1) {
                // ODEX: a small error estimate is not trusted to predict a much larger step
                const double gk = std::pow(1.0 / opt.gbs_growth_fac1, 1.0 / (2 * k - 1));
                const double gkm1 = std::pow(1.0 / opt.gbs_growth_fac1, 1.0 / (2 * (k - 1) - 1));
                const double Hk_cap = std::fabs(H_k / Hstep) > gk ? gk * Hstep : H_k;
                const double Hkm1_cap = std::fabs(H_km1 / Hstep) > gkm1 ? gkm1 * Hstep : H_km1;
                if (new_k == k + 1) Hnext = (Hk_cap * gbs_total_cost(k + 1)) / A_k;
                else if (new_k == k - 1) Hnext = Hkm1_cap;
                else Hnext = Hk_cap;
                H_k = Hk_cap;
            }
            if (Hnext / Hstep > 5.0) Hnext = 5.0 * Hstep;
            if (H_k / Hstep > 5.0) H_k = 5.0 * Hstep;
            Hstep_new_k = Hnext;
            Hstep = H_k;
        } else {
            double f = gbs_new_stepsize_fac(scaled_err, k);
            if (f > 0.7) f = 0.7;
            if (f < 1e-3) f = 1e-3;
            Hstep *= f;
            Hstep_new_k = Hstep;
        }
        if (opt.log_steps) {
            const double rec[5] = {(double)k, Hstep_attempted, scaled_err, converged ? 1.0 : 0.0, (double)new_k};
            S.step_log.insert(S.step_log.end(), rec, rec + 5);
        }
        // step_total_work
        {
            const double n = S.num_particles, npn = S.num_pn_particles;
            perf.total_work += gbs_total_cost(k) * (.5 * n * (opt.no_star_star_gravity ? npn : n - 1)
                                                    + (npn * (npn - 1) * (opt.PN_flags & PN_THREEBODY ? npn - 2 : 1)));
        }
        // a softened pair crossed a kernel break point inside the converged step: repeat it ending on the crossing
        // (integration.c: the same rule)
        bool kink_retry = false;
        if (converged && im.kink_on && kink_retries < 20) {
            const double theta = im.h_res(12), eta = opt.softening_kink_eta;
            if (theta >= eta && theta < 1 - eta) {
                kink_retry = true;
                kink_retries += 1;
                perf.kink_landings += 1;
                Hstep = theta * Hstep_attempted;
            }
        }
        if (converged && !kink_retry) kink_retries = 0;
        // contact collisions (collision_radius, contact_landing): a pair reaching r = R1 + R2 inside the converged step
        // repeats it ending on the contact (the kink rule and eta); a contact within eta of the step start merges the
        // pair at the accepted start state, so the collision happens at contact and not up to a step later
        bool contact_retry = false;
        long contact_key = -1;
        if (converged && !kink_retry && im.cland_on) {
            const double theta = im.h_res(13), eta = opt.softening_kink_eta;
            if (theta < 2.0 && im.h_res(14) >= 0) {
                if (theta < eta) contact_key = (long)im.h_res(14);
                else if (theta < 1 - eta && contact_retries < 20) {
                    contact_retry = true;
                    contact_retries += 1;
                    perf.contact_landings += 1;
                    Hstep = theta * Hstep_attempted;
                }
            }
        }
        if (converged && !kink_retry && !contact_retry) contact_retries = 0;
        if (contact_key >= 0) {
            if (opt.enable_sdar) { double p_eff; im.update_sdar(im.bslot, true, p_eff); }
            const int N = im.d.N, i = (int)(contact_key / N), j = (int)(contact_key % N);
            double t_now;
            im.download_state(im.bslot, t_now);
            S.time = t_start + t_now;
            detail::merge_contact_pair(S, i, j, &collision_dE);
            S.time = t_now;
            if (S.num_particles < 2) {
                trivial_propagation(S, time_interval - t_now);
                S.time = time_interval;
                break;
            }
            reupload(t_now);
            if (opt.enable_sdar) {
                dt = std::copysign(1.0, time_interval) * std::fmin(im.initial_timestep(im.bslot), std::fabs(time_interval - t_now) / 2);
                Hstep = dt * U;
            } else {
                Hstep = Hstep_attempted;
            }
            continue;
        }
        if (converged && !kink_retry && !contact_retry) {
            std::swap(im.bslot, im.cslot);
            if (im.d.n_sd > 0) perf.sdar_active_steps += 1;
            if (im.work_on) {
                if (im.d.n_sd > 0) S.pn_dB += im.h_res(15);   // physical PN + extra work ledger (excludes SDAR dw_sd)
                else S.pn_dB += im.h_res(6) - B_now;          // exact 0-ulp path when n_sd == 0
            }
            if (im.d.track_vi) S.ext_work += im.h_res(11);     // of the velocity-independent extra forces
            U = im.h_res(1);
            B_now = im.h_res(1) - im.h_res(0);
            S.time = im.h_res(2);
            for (int i = 0; i < S.num_pn_particles; i++)
                for (int q = 0; q < 3; q++) S.pos[3 * i + q] = im.h_res(im.RES_PN + 3 * i + q);
            perf.successful_steps += 1;
            steps_since_reconstruction += 1;
            bool stop = false;
            bool merged_after_step = false;
            if (im.h_res(7) >= 0 && !merge_mode) {   // stop rule: collision at the end of this step
                take_collision();
                stop = true;
            } else if (im.h_res(7) >= 0) {
                // contact collision (C: checked on each accepted state, pericentre test against the previous one)
                if (opt.enable_sdar) { double p_eff; im.update_sdar(im.bslot, true, p_eff); }
                double t_now, t_prev;
                im.download_pv(im.cslot, xp, vp, t_prev);
                im.download_state(im.bslot, t_now);
                std::function<double(int, int)> rvp = [&](int i, int j) {
                    double s = 0;
                    for (int q = 0; q < 3; q++) s += (xp[3 * j + q] - xp[3 * i + q]) * (vp[3 * j + q] - vp[3 * i + q]);
                    return s;
                };
                S.time = t_start + t_now;
                const int num = detail::star_collisions(S, &rvp, t_now - t_prev, &collision_dE);
                S.time = t_now;
                if (num) {
                    merged_after_step = true;
                    if (S.num_particles < 2) {
                        trivial_propagation(S, time_interval - t_now);
                        S.time = time_interval;
                        break;
                    }
                    reupload(t_now);
                } else if (opt.enable_sdar) {
                    double p_eff = DBL_MAX;
                    if (im.update_sdar(im.bslot, false, p_eff)) {
                        im.total_energy(im.bslot);
                        U = read_scal(im.bslot, S_U);
                        B_now = read_scal(im.bslot, S_B);
                    }
                }
            }
            const double remaining_time = time_interval - S.time;
            if (stop) {
                finished = true;
            } else if (std::fabs(remaining_time / time_interval) < opt.output_time_relative_tolerance
                       || std::fabs(remaining_time) < opt.output_time_absolute_tolerance) {
                finished = true;
            } else {
                if (opt.enable_sdar) {
                    if (!merged_after_step && steps_since_reconstruction >= opt.steps_between_mst_reconstruction) {
                        im.rebuild_tree(im.bslot);
                        steps_since_reconstruction = 0;
                    }
                    if (!merged_after_step) {
                        double p_eff = DBL_MAX;
                        if (im.update_sdar(im.bslot, false, p_eff)) {
                            const double U_old = U;
                            im.total_energy(im.bslot);
                            U = read_scal(im.bslot, S_U);
                            B_now = read_scal(im.bslot, S_B);
                            if (U_old > 0.0 && U > 0.0) {
                                const double ur = U / U_old;
                                Hstep *= ur;
                                Hstep_new_k *= ur;
                            }
                            if (p_eff < DBL_MAX && U > 0.0) {
                                const double H_cap = U * (0.25 * p_eff / (2.0 * M_PI));
                                if (std::fabs(Hstep) > H_cap) Hstep = std::copysign(H_cap, Hstep);
                                if (std::fabs(Hstep_new_k) > H_cap) Hstep_new_k = std::copysign(H_cap, Hstep_new_k);
                            }
                        }
                    }
                    if (merged_after_step) {
                        dt = std::copysign(1.0, time_interval) * std::fmin(im.initial_timestep(im.bslot), std::fabs(remaining_time) / 2);
                        Hstep = dt * U;
                    } else {
                        bool change_order = false;
                        if (std::fabs(remaining_time) < std::fabs(Hstep / U) || time_interval * remaining_time < 0) {
                            Hstep = U * remaining_time;
                            if (new_k < k) {
                                change_order = true;
                                if (std::fabs(Hstep_new_k) < std::fabs(Hstep)) Hstep = std::copysign(Hstep_new_k, Hstep);
                            }
                        } else if (new_k != k && std::fabs(remaining_time) > std::fabs(Hstep_new_k / U)) {
                            change_order = true;
                            Hstep = Hstep_new_k;
                        }
                        if (change_order) im.gbs_k = new_k;
                    }
                } else {
                    bool change_order = false;
                    if (std::fabs(remaining_time) < std::fabs(Hstep / U) || time_interval * remaining_time < 0) {
                        Hstep = U * remaining_time;
                        if (new_k < k) {
                            change_order = true;
                            if (std::fabs(Hstep_new_k) < std::fabs(Hstep)) Hstep = std::copysign(Hstep_new_k, Hstep);
                        }
                    } else if (new_k != k && std::fabs(remaining_time) > std::fabs(Hstep_new_k / U)) {
                        change_order = true;
                        Hstep = Hstep_new_k;
                    }
                    if (change_order) im.gbs_k = new_k;
                    if (steps_since_reconstruction >= opt.steps_between_mst_reconstruction) {
                        im.rebuild_tree(im.bslot);
                        steps_since_reconstruction = 0;
                    }
                }
            }
        } else if (!converged) {
            perf.failed_steps += 1;
            if (im.other_norm_ok) perf.failed_steps_other_norm += 1;
        }
        if (!finished && opt.max_step_count > 0 && perf.failed_steps + perf.successful_steps >= opt.max_step_count) {
            ok = false;
            break;
        }
    } while (!finished);
    if (S.num_particles >= 2) {
        if (opt.enable_sdar) {
            double p_eff = DBL_MAX;
            if (im.update_sdar(im.bslot, true, p_eff)) {
                im.total_energy(im.bslot);
                B_now = read_scal(im.bslot, S_B);
            }
        }
        double t;
        im.download_state(im.bslot, t);
        S.time = t;
    }
    S.time += t_start;
    // error of the conserved energy T - U - U_tide net of the collision and SDAR jump bookings (B = U - T, U softened as
    // integrated); with PN forces this is not the error (also not after BH mergers)
    const double E_end = S.num_particles >= 2 ? -B_now - S.external_tide_potential() : S.energy();
    perf.relative_energy_error = (E_end - initial_E - collision_dE - S.sd_dE) / initial_E;
    perf.t_total += wall() - tw0;
    return ok;
}
}  // namespace

bool System::run(double time_interval) {
    if ((int)mass.size() != num_particles || (int)pos.size() != 3 * num_particles || (int)vel.size() != 3 * num_particles
        || (int)spin.size() != 3 * num_pn_particles || (int)extra_index.size() < num_particles)
        throw std::invalid_argument("MSTAR: state arrays do not match num_particles / num_pn_particles");
    if (!collision_radius.empty() && (int)collision_radius.size() != num_particles)
        throw std::invalid_argument("MSTAR: collision_radius must be empty or have num_particles entries");
#ifdef MSTAR_HAVE_MPI
    const MPI_Comm comm = impl_->own_comm ? impl_->comm : g_default_comm;
    if (options.host_engine || std::is_same<ExecSpace, HostExecSpace>::value) {
        if (!impl_->host) impl_->host = new Engine<HostExecSpace>(*this);
        return run_shared(*this, *impl_->host, time_interval, comm);
    }
    if (!impl_->dev) impl_->dev = new Engine<ExecSpace>(*this);
    return run_shared(*this, *impl_->dev, time_interval, comm);
#else
    if (options.host_engine || std::is_same<ExecSpace, HostExecSpace>::value) {
        if (!impl_->host) impl_->host = new Engine<HostExecSpace>(*this);
        return run_on(*this, *impl_->host, time_interval);
    }
    if (!impl_->dev) impl_->dev = new Engine<ExecSpace>(*this);
    return run_on(*this, *impl_->dev, time_interval);
#endif
}

#ifdef MSTAR_HAVE_MPI
namespace {
template <class Exec>
bool run_shared(System& S, Engine<Exec>& im, double time_interval, MPI_Comm comm) {
    im.mpi_begin(comm, S.options.mpi_min_n >= 0 ? S.options.mpi_min_n : g_default_min_n, time_interval);
    bool ok = false;
    try {
        ok = run_on(S, im, time_interval);
    } catch (...) {
        im.share = false;
        throw;
    }
    im.mpi_end();
    return ok;
}
}  // namespace
#endif

void measure_launch_latency(int reps, double& us_launch_fence, double& us_reduce_readback, double& us_async_launch) {
    Kokkos::View<double*, ExecSpace::memory_space> v("lat", 1);
    Kokkos::fence();
    double t0 = wall();
    for (int r = 0; r < reps; r++) {
        Kokkos::parallel_for("lat_empty", Kokkos::RangePolicy<ExecSpace>(0, 1), KOKKOS_LAMBDA(int) { v(0) += 1; });
        Kokkos::fence();
    }
    us_launch_fence = (wall() - t0) / reps * 1e6;
    t0 = wall();
    for (int r = 0; r < reps; r++) {
        double s = 0;
        Kokkos::parallel_reduce("lat_red", Kokkos::RangePolicy<ExecSpace>(0, 32), KOKKOS_LAMBDA(int i, double& a) { a += v(0) + i; }, s);
    }
    us_reduce_readback = (wall() - t0) / reps * 1e6;
    Kokkos::fence();
    t0 = wall();
    for (int r = 0; r < reps; r++)
        Kokkos::parallel_for("lat_async", Kokkos::RangePolicy<ExecSpace>(0, 1), KOKKOS_LAMBDA(int) { v(0) += 1; });
    Kokkos::fence();
    us_async_launch = (wall() - t0) / reps * 1e6;
}

void initialize(int& argc, char** argv) { Kokkos::initialize(argc, argv); }
void finalize() { Kokkos::finalize(); }
bool is_initialized() { return Kokkos::is_initialized(); }
ScopeGuard::ScopeGuard(int& argc, char** argv) {
    if (!Kokkos::is_initialized() && !Kokkos::is_finalized()) {
        Kokkos::initialize(argc, argv);
        owns_ = true;
    }
}
ScopeGuard::~ScopeGuard() {
    if (owns_) Kokkos::finalize();
}
const char* execution_space_name() { return ExecSpace::name(); }
const char* host_execution_space_name() { return HostExecSpace::name(); }

}  // namespace mstar
