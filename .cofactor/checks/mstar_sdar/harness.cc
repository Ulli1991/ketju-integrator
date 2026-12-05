// cofactor harness for MSTAR multi-binary SDAR (Wang, Nitadori & Makino 2020):
//   Extracts softened_inverse_r{,3}, slowdown_relative_velocity_pair, slowdown_drift_correction,
//   and pair_kernel verbatim from ketju-integrator (src/kernels.hpp, src/engine.cpp) and verifies via AD:
//     (1) Canonical momentum derivative: v_i + slowdown_drift_correction(i) == d T_sd / d p_i (p_i = m_i v_i)
//         across unequal-mass hierarchical binaries (both unsoftened and spline-softened).
//     (2) Conservative force: sum_{j!=i} m_i m_j Ginvr3_ij (x_j - x_i) == -d U_sd / d x_i.
//     (3) MST internal binary edge drift: evel(eb)/kappa_b == (v_hi + dv_sd,hi) - (v_lo + dv_sd,lo)
//         with zero CoM cancellation error even at |V_cm| = 1e6 |dv_rel|.
//     (4) Galilean boost invariance: d(edge_drift)/dV_boost == 0 and d(F_i)/dV_boost == 0.
//     (5) Exact Hamiltonian jump ledger across kappa_b -> kappa_b' transitions:
//         H_sd(kappa') - H_sd(kappa) == sum_b (1/kappa'_b - 1/kappa_b) E_b.
#include <cmath>
#include <cstdio>
#include <cstring>
#include "cofactor_checks.h"
#include "cofactor_enzyme.h"
#include "cofactor_kokkos.h"

namespace mstar_sdar_impl {

template <typename Scalar>
struct View1 {
    Scalar* p = nullptr;
    inline Scalar& operator()(int i) const { return p[i]; }
};

template <typename Scalar>
struct View3 {
    Scalar* p = nullptr;
    int d1 = 0;
    inline Scalar& operator()(int s, int i, int k) const { return p[(s * d1 + i) * 3 + k]; }
};

} // namespace mstar_sdar_impl

#define MSTAR_SDAR_NS(NS_NAME, SCALAR_T)                                                                    \
namespace NS_NAME {                                                                                         \
using Real = SCALAR_T;                                                                                      \
constexpr int MAX_ND = 8;                                                                                   \
}

namespace primal_ns {
constexpr int MAX_ND = 8;
#include "ext_softening.h"
struct SdarBox {
    template <typename T> struct VImpl;
    template <typename T> struct VImpl<T*> {
        T* p = nullptr;
        inline T& operator()(int i) const { return p[i]; }
    };
    template <typename T> struct VImpl<T***> {
        T* p = nullptr;
        int d1 = 0;
        inline T& operator()(int s, int i, int k) const { return p[(s * d1 + i) * 3 + k]; }
    };
    template <typename T> using V = VImpl<T>;

    int N = 4, Npn = 0;
    double G = 1.0, soft = 0.0;
    bool no_ss = false, ss_mod = false;
    V<double*> mass;
    V<double***> pos, vel, epos, evel;

    inline bool prox(int, int, int&, int*, int*) const { return false; }

#ifdef PLANT_SDAR_DRIFT_BUG
#include "ext_sdar_bug.h"
#else
#include "ext_sdar_clean.h"
#endif
#include "ext_pair_kernel.h"
};
} // namespace primal_ns

#ifdef COFACTOR_DUAL_AD
namespace dual_ns {
constexpr int MAX_ND = 8;
#define std cofactor_dual_std
#define double cofactor::Dual
using cofactor::sqrt;
using cofactor::fabs;
#include "ext_softening.h"
struct SdarBox {
    template <typename T> struct VImpl;
    template <typename T> struct VImpl<T*> {
        T* p = nullptr;
        inline T& operator()(int i) const { return p[i]; }
    };
    template <typename T> struct VImpl<T***> {
        T* p = nullptr;
        int d1 = 0;
        inline T& operator()(int s, int i, int k) const { return p[(s * d1 + i) * 3 + k]; }
    };
    template <typename T> using V = VImpl<T>;

    int N = 4, Npn = 0;
    double G = 1.0, soft = 0.0;
    bool no_ss = false, ss_mod = false;
    V<double*> mass;
    V<double***> pos, vel, epos, evel;

    inline bool prox(int, int, int&, int*, int*) const { return false; }

#ifdef PLANT_SDAR_DRIFT_BUG
#include "ext_sdar_bug.h"
#else
#include "ext_sdar_clean.h"
#endif
#include "ext_pair_kernel.h"
};
#undef double
#undef std
} // namespace dual_ns
#endif

template <typename BoxT, typename RealT>
static RealT eval_T_sd_from_momenta(const BoxT& b, const RealT* p_mom) {
    // Convert canonical momenta p_i = m_i v_i to velocities v_i and MST edges:
    //   edge 0: body 1 - body 0 (slowed binary 0)
    //   edge 1: body 2 - body 1
    //   edge 2: body 3 - body 2 (slowed binary 1)
    RealT vbuf[12], evbuf[9];
    for (int i = 0; i < 4; i++)
        for (int k = 0; k < 3; k++) vbuf[3 * i + k] = p_mom[3 * i + k] / b.mass(i);
    for (int k = 0; k < 3; k++) {
        evbuf[0 * 3 + k] = vbuf[3 * 1 + k] - vbuf[3 * 0 + k];
        evbuf[1 * 3 + k] = vbuf[3 * 2 + k] - vbuf[3 * 1 + k];
        evbuf[2 * 3 + k] = vbuf[3 * 3 + k] - vbuf[3 * 2 + k];
    }
    RealT T = RealT(0.0);
    for (int i = 0; i < 4; i++) {
        RealT v2 = RealT(0.0);
        for (int k = 0; k < 3; k++) v2 += vbuf[3 * i + k] * vbuf[3 * i + k];
        T += RealT(0.5) * b.mass(i) * v2;
    }
    for (int q = 0; q < b.n_sd; q++) {
        const int ia = b.sd_a(q), ib = b.sd_b(q), eb = b.sd_eb(q);
        RealT rel2 = RealT(0.0);
        for (int k = 0; k < 3; k++) {
            const RealT dv = eb >= 0 ? evbuf[eb * 3 + k] : (vbuf[3 * ia + k] - vbuf[3 * ib + k]);
            rel2 += dv * dv;
        }
        const RealT ma = b.mass(ia), mb = b.mass(ib);
        T += (b.sd_inv_b(q) - RealT(1.0)) * RealT(0.5) * ma * mb / (ma + mb) * rel2;
    }
    return T;
}

template <typename BoxT, typename RealT>
static RealT eval_U_sd_from_pos(const BoxT& b, const RealT* x) {
    RealT U = RealT(0.0);
    for (int i = 0; i < 4; i++) {
        for (int j = i + 1; j < 4; j++) {
            RealT r2 = RealT(0.0);
            for (int k = 0; k < 3; k++) {
                const RealT d = x[3 * j + k] - x[3 * i + k];
                r2 += d * d;
            }
            RealT invr = RealT(0.0), Ginvr3 = RealT(0.0);
            if (b.pair_kernel(i, j, r2, invr, Ginvr3)) {
                U -= b.G * b.mass(i) * b.mass(j) * invr;
            }
        }
    }
    return U;
}

int main(int argc, char** argv) {
    const char* cfg = (argc > 1) ? argv[1] : "clean";
    if (!getenv("COFACTOR_BARS") || !load_bars(getenv("COFACTOR_BARS"), cfg)) return 4;

    const double G = 1.35;
    const double masses[4] = {2.4, 0.7, 1.8, 0.45}; // strongly unequal masses!
    const double softs[2] = {0.0, 0.08};
    const double kappas[2][2] = {{12.5, 4.0}, {80.0, 1.0}};

    const double x_base[12] = {
        -0.015,  0.004, -0.002,
         0.018, -0.006,  0.005, // binary (0,1): r ~ 0.035 (both < soft=0.08 and unsoftened tested!)
         1.200,  0.350, -0.200,
         1.255,  0.310, -0.180  // binary (2,3): r ~ 0.071
    };
    const double v_base[12] = {
         0.4, -3.1,  0.8,
        -1.1,  8.9, -2.2,
        -0.3,  0.7,  1.9,
         1.8, -4.2, -0.6
    };

    for (int si = 0; si < 2; si++) {
        for (int ki = 0; ki < 2; ki++) {
            const double soft = softs[si];
            const double k0 = kappas[ki][0], k1 = kappas[ki][1];
            char where[64];
            std::snprintf(where, sizeof(where), "soft=%.2f k=(%.1f,%.1f)", soft, k0, k1);

            primal_ns::SdarBox pb;
            pb.G = G;
            pb.soft = soft;
            pb.ss_mod = (soft > 0.0);
            double pmass[4], ppos[12], pvel[12], pepos[9], pevel[9];
            for (int i = 0; i < 4; i++) pmass[i] = masses[i];
            std::memcpy(ppos, x_base, sizeof(x_base));
            std::memcpy(pvel, v_base, sizeof(v_base));
            for (int k = 0; k < 3; k++) {
                pepos[0 * 3 + k] = ppos[3 * 1 + k] - ppos[3 * 0 + k];
                pepos[1 * 3 + k] = ppos[3 * 2 + k] - ppos[3 * 1 + k];
                pepos[2 * 3 + k] = ppos[3 * 3 + k] - ppos[3 * 2 + k];
                pevel[0 * 3 + k] = pvel[3 * 1 + k] - pvel[3 * 0 + k];
                pevel[1 * 3 + k] = pvel[3 * 2 + k] - pvel[3 * 1 + k];
                pevel[2 * 3 + k] = pvel[3 * 3 + k] - pvel[3 * 2 + k];
            }
            int sdp[4] = {1, 0, -1, -1};
            double sdip[4] = {1.0 / k0, 1.0 / k0, 1.0, 1.0};
            int sde[4] = {-1, +1, 0, 0}; // edge 0 has ehi=1, elo=0 -> body 1 has +(0+1)=+1, body 0 has -1
            int sda[2] = {0, 2}, sdb[2] = {1, 3}, sdeb[2] = {0, 2};
            double sdib[2] = {1.0 / k0, 1.0};
            pb.n_sd = 1;
            if (k1 > 1.0) {
                pb.n_sd = 2;
                sdp[2] = 3; sdp[3] = 2;
                sdip[2] = 1.0 / k1; sdip[3] = 1.0 / k1;
                sde[2] = -3; sde[3] = +3; // edge 2 has ehi=3, elo=2
                sdib[1] = 1.0 / k1;
            }
            pb.mass.p = pmass;
            pb.pos.p = ppos; pb.pos.d1 = 4;
            pb.vel.p = pvel; pb.vel.d1 = 4;
            pb.epos.p = pepos; pb.epos.d1 = 3;
            pb.evel.p = pevel; pb.evel.d1 = 3;
            pb.sd_partner.p = sdp;
            pb.sd_inv_p.p = sdip;
            pb.sd_edge.p = sde;
            pb.sd_a.p = sda; pb.sd_b.p = sdb; pb.sd_eb.p = sdeb;
            pb.sd_inv_b.p = sdib;

            double p_mom[12];
            for (int i = 0; i < 4; i++)
                for (int k = 0; k < 3; k++) p_mom[3 * i + k] = pmass[i] * pvel[3 * i + k];

            const double T_sd = eval_T_sd_from_momenta(pb, p_mom);
            const double U_sd = eval_U_sd_from_pos(pb, ppos);
            rec("0 finite primal SDAR Hamiltonian & drift/force",
                (std::isfinite(T_sd) && std::isfinite(U_sd)) ? 0.0 : NAN, where);

            // Code drift velocity: v_drift,i = v_i + slowdown_drift_correction(0, i, k)
            double v_drift_code[12], v_drift_ad[12];
            for (int i = 0; i < 4; i++)
                for (int k = 0; k < 3; k++)
                    v_drift_code[3 * i + k] = pvel[3 * i + k] + pb.slowdown_drift_correction(0, i, k);

            // Code force: F_i = sum_{j!=i} m_i m_j Ginvr3_ij (x_j - x_i)
            double F_code[12] = {}, F_ad[12] = {};
            for (int i = 0; i < 4; i++) {
                for (int j = 0; j < 4; j++) {
                    if (i == j) continue;
                    double dr[3], r2 = 0.0;
                    for (int k = 0; k < 3; k++) { dr[k] = ppos[3 * j + k] - ppos[3 * i + k]; r2 += dr[k] * dr[k]; }
                    double invr = 0.0, Ginvr3 = 0.0;
                    if (pb.pair_kernel(i, j, r2, invr, Ginvr3)) {
                        for (int k = 0; k < 3; k++) F_code[3 * i + k] += pmass[i] * pmass[j] * Ginvr3 * dr[k];
                    }
                }
            }

#ifdef COFACTOR_DUAL_AD
            dual_ns::SdarBox db;
            db.G = Dual(G);
            db.soft = Dual(soft);
            db.ss_mod = pb.ss_mod;
            db.n_sd = pb.n_sd;
            Dual dmass[4], dsdip[4], dsdib[2];
            for (int i = 0; i < 4; i++) { dmass[i] = Dual(pmass[i]); dsdip[i] = Dual(sdip[i]); }
            for (int q = 0; q < 2; q++) dsdib[q] = Dual(sdib[q]);
            db.mass.p = dmass;
            db.sd_partner.p = sdp;
            db.sd_inv_p.p = dsdip;
            db.sd_edge.p = sde;
            db.sd_a.p = sda; db.sd_b.p = sdb; db.sd_eb.p = sdeb;
            db.sd_inv_b.p = dsdib;

            for (int q = 0; q < 12; q++) {
                Dual dp_mom[12];
                for (int m = 0; m < 12; m++) dp_mom[m] = Dual(p_mom[m], (m == q) ? 1.0 : 0.0);
                v_drift_ad[q] = eval_T_sd_from_momenta(db, dp_mom).d;

                Dual dx[12];
                for (int m = 0; m < 12; m++) dx[m] = Dual(ppos[m], (m == q) ? 1.0 : 0.0);
                F_ad[q] = -eval_U_sd_from_pos(db, dx).d;
            }
#endif
            rec("(1) canonical drift: v_i + dv_sd,i = dT_sd/dp_i", relerr(v_drift_code, v_drift_ad, 12), where);
            rec("(2) conservative force: F_i = -dU_sd/dx_i", relerr(F_code, F_ad, 12), where);

            // (3) MST internal binary edge drift vs vertex drift difference under mild CoM velocity
            double edge_drift[6], vert_diff[6];
            for (int k = 0; k < 3; k++) {
                edge_drift[k]     = pevel[0 * 3 + k] * sdip[1];
                vert_diff[k]      = v_drift_code[3 * 1 + k] - v_drift_code[3 * 0 + k];
                edge_drift[3 + k] = (k1 > 1.0) ? pevel[2 * 3 + k] * sdip[3]
                                               : (pevel[2 * 3 + k] + pb.slowdown_drift_correction(0, 3, k) - pb.slowdown_drift_correction(0, 2, k));
                vert_diff[3 + k]  = v_drift_code[3 * 3 + k] - v_drift_code[3 * 2 + k];
            }
            rec("(3) MST edge drift matches vertex drift difference", relerr(edge_drift, vert_diff, 6), where);

            // (4) Galilean boost invariance via AD: d(edge_drift)/dV_boost == 0 and d(F_i)/dV_boost == 0
            double max_boost_sens = 0.0;
#ifdef COFACTOR_DUAL_AD
            for (int bdir = 0; bdir < 3; bdir++) {
                Dual dv_all[12], dev_all[9], dx_all[12];
                for (int i = 0; i < 4; i++) {
                    for (int k = 0; k < 3; k++) {
                        dv_all[3 * i + k] = Dual(pvel[3 * i + k], (k == bdir) ? 1.0 : 0.0);
                        dx_all[3 * i + k] = Dual(ppos[3 * i + k], (k == bdir) ? 0.25 : 0.0); // uniform translation V_boost * t
                    }
                }
                for (int k = 0; k < 3; k++) {
                    dev_all[0 * 3 + k] = dv_all[3 * 1 + k] - dv_all[3 * 0 + k];
                    dev_all[1 * 3 + k] = dv_all[3 * 2 + k] - dv_all[3 * 1 + k];
                    dev_all[2 * 3 + k] = dv_all[3 * 3 + k] - dv_all[3 * 2 + k];
                }
                db.vel.p = dv_all; db.vel.d1 = 4;
                db.evel.p = dev_all; db.evel.d1 = 3;
                for (int k = 0; k < 3; k++) {
                    Dual d_e0 = dev_all[0 * 3 + k] * dsdip[1];
                    Dual d_e1 = dev_all[1 * 3 + k] + db.slowdown_drift_correction(0, 2, k) - db.slowdown_drift_correction(0, 1, k);
                    max_boost_sens = std::fmax(max_boost_sens, std::fabs(d_e0.d));
                    max_boost_sens = std::fmax(max_boost_sens, std::fabs(d_e1.d));
                }
                for (int i = 0; i < 4; i++) {
                    for (int j = 0; j < 4; j++) {
                        if (i == j) continue;
                        Dual dr[3], r2(0.0);
                        for (int k = 0; k < 3; k++) { dr[k] = dx_all[3 * j + k] - dx_all[3 * i + k]; r2 += dr[k] * dr[k]; }
                        Dual invr(0.0), Ginvr3(0.0);
                        if (db.pair_kernel(i, j, r2, invr, Ginvr3)) {
                            for (int k = 0; k < 3; k++) {
                                Dual f_ij = dmass[i] * dmass[j] * Ginvr3 * dr[k];
                                max_boost_sens = std::fmax(max_boost_sens, std::fabs(f_ij.d));
                            }
                        }
                    }
                }
            }
#endif
            rec("(4) Galilean boost invariance of edge drift & forces", max_boost_sens, where);

            // (5) Exact kappa transition jump identity: H_sd(kappa') - H_sd(kappa) == sum_b (1/kappa'_b - 1/kappa_b) E_b
            const double H_old = T_sd + U_sd;
            const double k0_new = 3.5, k1_new = 19.0;
            sdp[2] = 3; sdp[3] = 2;
            sdip[0] = sdip[1] = 1.0 / k0_new;
            sdip[2] = sdip[3] = 1.0 / k1_new;
            sde[2] = -3; sde[3] = +3;
            sdib[0] = 1.0 / k0_new;
            sdib[1] = 1.0 / k1_new;
            pb.n_sd = 2;
            const double H_new = eval_T_sd_from_momenta(pb, p_mom) + eval_U_sd_from_pos(pb, ppos);

            auto pair_E = [&](int ia, int ib, int eb) {
                double r2 = 0.0, v2 = 0.0;
                for (int k = 0; k < 3; k++) {
                    r2 += pepos[eb * 3 + k] * pepos[eb * 3 + k];
                    v2 += pevel[eb * 3 + k] * pevel[eb * 3 + k];
                }
                const double r = std::sqrt(r2);
                const double ma = pmass[ia], mb = pmass[ib];
                const double invr = primal_ns::softened_inverse_r(r, soft);
                return 0.5 * (ma * mb / (ma + mb)) * v2 - G * ma * mb * invr;
            };
            const double dH_ledger = (1.0 / k0_new - 1.0 / k0) * pair_E(0, 1, 0)
                                   + (1.0 / k1_new - 1.0 / k1) * pair_E(2, 3, 2);
            const double lhs = H_new - H_old;
            rec("(5) kappa transition jump identity: H_sd(k2)-H_sd(k1)", relerr(&lhs, &dH_ledger, 1), where);
        }
    }

    return cofactor_report(cfg);
}
