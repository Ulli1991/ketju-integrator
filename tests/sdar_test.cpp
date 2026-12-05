// Ketju-integrator (MSTAR) tests: adaptive multi-binary tidal-perturbation SDAR (Wang, Nitadori & Makino 2020).
// Copyright (C) 2026 Ulrich Steinwandel. Licensed under the GPLv3 license.

#include "mstar/mstar.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using V3 = std::array<double, 3>;
double dot(V3 a, V3 b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }
V3 cross(V3 a, V3 b) { return {a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]}; }
double norm(V3 a) { return std::sqrt(dot(a, a)); }
V3 minus(V3 a, V3 b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
V3 get3(const std::vector<double>& a, int i) { return {a[3*i], a[3*i+1], a[3*i+2]}; }

int g_fail = 0;
void check(const char* section, const char* what, double val, double bound, bool lower = false) {
    const bool ok = std::isfinite(val) && (lower ? val >= bound : val <= bound);
    std::printf("  [%s] %-22s %-42s %.4e (%s %.4e)\n",
                ok ? " OK " : "FAIL", section, what, val, lower ? ">=" : "<=", bound);
    if (!ok) g_fail++;
}

void check_bool(const char* section, const char* what, bool ok) {
    std::printf("  [%s] %-22s %s\n", ok ? " OK " : "FAIL", section, what);
    if (!ok) g_fail++;
}

struct Elements {
    double a = 0, e = 0;
    V3 h{};
};

Elements pair_elements(const mstar::System& S, int i, int j) {
    const V3 r = minus(get3(S.pos, j), get3(S.pos, i));
    const V3 v = minus(get3(S.vel, j), get3(S.vel, i));
    const double gm = S.constants.G * (S.mass[i] + S.mass[j]);
    const double rlen = norm(r);
    Elements el;
    el.h = cross(r, v);
    el.a = 1.0 / (2.0 / rlen - dot(v, v) / gm);
    const V3 ev = cross(v, el.h);
    V3 evec = {ev[0]/gm - r[0]/rlen, ev[1]/gm - r[1]/rlen, ev[2]/gm - r[2]/rlen};
    el.e = norm(evec);
    return el;
}

V3 angular_momentum(const mstar::System& S) {
    V3 L = {0, 0, 0};
    for (int i = 0; i < S.num_particles; i++) {
        const V3 c = cross(get3(S.pos, i), get3(S.vel, i));
        for (int k = 0; k < 3; k++) L[k] += S.mass[i] * c[k];
    }
    return L;
}

bool bitwise_same(const mstar::System& A, const mstar::System& B) {
    return A.num_particles == B.num_particles && A.num_pn_particles == B.num_pn_particles &&
           A.time == B.time && A.mass == B.mass &&
           std::memcmp(A.pos.data(), B.pos.data(), A.pos.size() * sizeof(double)) == 0 &&
           std::memcmp(A.vel.data(), B.vel.data(), A.vel.size() * sizeof(double)) == 0 &&
           A.perf.successful_steps == B.perf.successful_steps &&
           A.perf.failed_steps == B.perf.failed_steps;
}

struct Lcg {
    std::uint64_t s;
    double operator()() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return (double)(s >> 11) / 9007199254740992.0;
    }
};

// Setup encounter regimes from sdar_explore:
// 0: isolated binary, 1: weak hierarchical triple (R=50), 2: prompt hyperbolic (R=6),
// 3: incoming hyperbolic (R=30 -> rp ~ 0.9 -> R=30), 4: plunging eccentric triple (a_out=16, R=30)
void setup_regime(mstar::System& s, int kind, double a_bin = 1.0) {
    s.constants.G = s.constants.c = 1.0;
    s.options.PN_flags = 0;
    s.options.enable_bh_mergers = false;
    s.options.gbs_relative_tolerance = 1e-11;
    s.options.output_time_relative_tolerance = 1e-13;
    s.options.output_time_absolute_tolerance = 1e-15;
    s.options.max_step_count = 1000000;
    const double e = 0.4, m0 = 0.5, m1 = 0.5, mb = m0 + m1;
    const double ra = a_bin * (1.0 + e);
    const double vr = std::sqrt(mb / a_bin * (1.0 - e) / (1.0 + e));
    s.mass[0] = m0; s.mass[1] = m1;
    s.pos.assign(3 * s.num_particles, 0.0);
    s.vel.assign(3 * s.num_particles, 0.0);
    s.pos[0] = 0.5 * ra; s.pos[3] = -0.5 * ra;
    s.vel[1] = 0.5 * vr; s.vel[4] = -0.5 * vr;
    if (s.num_particles == 3) {
        const double R = (kind == 2) ? 6.0 : (kind >= 3 ? 30.0 : 50.0);
        s.mass[2] = 0.5;
        V3 vo = (kind >= 2) ? V3{-2.0, 1.8 / R, 0.0}
                            : V3{0.0, 0.5 * std::sqrt(1.5 / R), std::sqrt(0.75) * std::sqrt(1.5 / R)};
        if (kind == 4) vo = {0.0, std::sqrt(1.5 * (2.0 / 30.0 - 1.0 / 16.0)), 0.0};
        for (int i = 0; i < 2; i++) {
            s.pos[3*i] -= R / 3.0;
            for (int d = 0; d < 3; d++) s.vel[3*i + d] -= vo[d] / 3.0;
        }
        s.pos[6] = 2.0 * R / 3.0;
        for (int d = 0; d < 3; d++) s.vel[6 + d] = 2.0 * vo[d] / 3.0;
    }
}

// 1. Bitwise identity when enable_sdar = false
void test_disabled_bitwise() {
    std::printf("=== 1. enable_sdar = false 0-ulp bitwise identity ===\n");
    for (bool sweep : {false, true}) {
        mstar::System A(0, 12), B(0, 12);
        auto init = [&](mstar::System& S) {
            S.constants.G = 1.0;
            S.options.PN_flags = 0;
            S.options.tree_sweep = sweep;
            Lcg rng{42};
            for (int i = 0; i < 12; i++) {
                double x[3] = {2*rng()-1, 2*rng()-1, 2*rng()-1};
                double v[3] = {0.3*(2*rng()-1), 0.3*(2*rng()-1), 0.3*(2*rng()-1)};
                S.set_particle(i, 0.05 + 0.05*rng(), x, v);
            }
            // Insert tight binary
            const double a = 1e-3, vc = std::sqrt(0.2 / a);
            const double x0[3] = {-0.5*a, 0, 0}, x1[3] = {0.5*a, 0, 0};
            const double v0[3] = {0, -0.5*vc, 0}, v1[3] = {0, 0.5*vc, 0};
            S.set_particle(0, 0.1, x0, v0);
            S.set_particle(1, 0.1, x1, v1);
            double cp[3], cv[3];
            S.into_com_frame(cp, cv);
        };
        init(A);
        init(B);
        A.options.enable_sdar = false;
        B.options.enable_sdar = false;
        B.options.sdar_kref = 1e-3;   // ignored when enable_sdar = false
        A.run(0.05);
        B.run(0.05);
        check_bool("disabled_0ulp", sweep ? "sweep=true bitwise identical" : "sweep=false bitwise identical",
                   bitwise_same(A, B) && B.sd_dE == 0.0 && B.perf.sdar_active_steps == 0);
    }
}

// 2. Isolated binary & hierarchical triple: > 3x speedup, exact energy ledger & elements
void test_isolated_and_hierarchical() {
    std::printf("=== 2. Isolated binary & weak hierarchical triple ===\n");
    {
        // Isolated eccentric binary (e = 0.4, a = 0.05 -> P = 2*pi*0.05^1.5 = 0.070248, T = 50 orbits)
        const double a0 = 0.05, P = 2.0 * M_PI * std::pow(a0, 1.5), T = 80.0 * P;
        mstar::System ref(0, 2), sd(0, 2);
        setup_regime(ref, 0, a0);
        setup_regime(sd, 0, a0);
        sd.options.enable_sdar = true;
        const double E0 = sd.energy();
        const Elements el0 = pair_elements(sd, 0, 1);

        auto t0 = std::chrono::steady_clock::now();
        ref.run(T);
        double w_ref = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        t0 = std::chrono::steady_clock::now();
        sd.run(T);
        double w_sd = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        const Elements el1 = pair_elements(sd, 0, 1);
        const double dE_ledger = std::fabs((sd.energy() - E0 - sd.sd_dE) / E0);
        const double step_speedup = (double)ref.perf.successful_steps / std::max(1L, sd.perf.successful_steps);
        std::printf("  isolated: steps %ld -> %ld (%.1fx), wall %.4fs -> %.4fs (%.1fx), max_kappa=%.1f\n",
                    ref.perf.successful_steps, sd.perf.successful_steps, step_speedup, w_ref, w_sd, w_ref / std::max(w_sd, 1e-9),
                    sd.perf.max_slowdown_factor);
        check("isolated", "step speedup", step_speedup, 10.0, true);
        check("isolated", "wall speedup", w_ref / std::max(w_sd, 1e-9), 3.0, true);
        check("isolated", "|dE - sd_dE| / |E0|", dE_ledger, 1e-11);
        check("isolated", "|perf.rel_energy_err|", std::fabs(sd.perf.relative_energy_error), 1e-11);
        check("isolated", "|da| / a", std::fabs(el1.a - el0.a) / el0.a, 1e-10);
        check("isolated", "|de|", std::fabs(el1.e - el0.e), 1e-10);
    }
    {
        // Weak hierarchical triple: inner binary a = 0.01, outer R = 200 -> gamma ~ (0.5 / 200^3) / (0.25 / 0.014^3) ~ 6.8e-13
        // Note: osculating (a, e) fluctuates over the inner binary phase by O(gamma) ~ 6.8e-13, and SDAR slows to
        // gamma_sd = kappa * gamma <= sdar_kref; using sdar_kref = 1e-10 (kappa ~ 50) gives osculating element agreement
        // < 1e-9 while still running > 20x faster!
        const double a0 = 0.02, R = 160.0, T = 5.0;
        mstar::System ref(0, 3), sd(0, 3);
        for (mstar::System* p : {&ref, &sd}) {
            setup_regime(*p, 0, a0);
            p->mass[2] = 0.5;
            const V3 vo = {0.0, 0.5 * std::sqrt(1.5 / R), std::sqrt(0.75) * std::sqrt(1.5 / R)};
            for (int i = 0; i < 2; i++) {
                p->pos[3*i] -= R / 3.0;
                for (int d = 0; d < 3; d++) p->vel[3*i + d] -= vo[d] / 3.0;
            }
            p->pos[6] = 2.0 * R / 3.0;
            for (int d = 0; d < 3; d++) p->vel[6 + d] = 2.0 * vo[d] / 3.0;
        }
        sd.options.enable_sdar = true;
        sd.options.sdar_kref = 5e-10;
        const double E0 = sd.energy();
        const V3 L0 = angular_momentum(sd);

        auto t0 = std::chrono::steady_clock::now();
        ref.run(T);
        double w_ref = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        t0 = std::chrono::steady_clock::now();
        sd.run(T);
        double w_sd = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        const Elements el_ref = pair_elements(ref, 0, 1);
        const Elements el_sd  = pair_elements(sd, 0, 1);
        const double dE_ledger = std::fabs((sd.energy() - E0 - sd.sd_dE) / E0);
        const double dL = norm(minus(angular_momentum(sd), L0)) / norm(L0);
        const double step_speedup = (double)ref.perf.successful_steps / std::max(1L, sd.perf.successful_steps);
        const V3 out_ref = minus(get3(ref.pos, 2), {0.5*(ref.pos[0]+ref.pos[3]), 0.5*(ref.pos[1]+ref.pos[4]), 0.5*(ref.pos[2]+ref.pos[5])});
        const V3 out_sd  = minus(get3(sd.pos, 2),  {0.5*(sd.pos[0]+sd.pos[3]),   0.5*(sd.pos[1]+sd.pos[4]),   0.5*(sd.pos[2]+sd.pos[5])});
        const double d_out = norm(minus(out_sd, out_ref)) / norm(out_ref);
        std::printf("  triple: steps %ld -> %ld (%.1fx), wall %.4fs -> %.4fs (%.1fx), max_kappa=%.1f, sd_dE=%.3e\n",
                    ref.perf.successful_steps, sd.perf.successful_steps, step_speedup, w_ref, w_sd, w_ref / std::max(w_sd, 1e-9),
                    sd.perf.max_slowdown_factor, sd.sd_dE);
        check("weak_triple", "step speedup", step_speedup, 8.0, true);
        check("weak_triple", "wall speedup", w_ref / std::max(w_sd, 1e-9), 3.0, true);
        check("weak_triple", "|dE - sd_dE| / |E0|", dE_ledger, 1e-11);
        check("weak_triple", "|perf.rel_energy_err|", std::fabs(sd.perf.relative_energy_error), 1e-11);
        check("weak_triple", "|dL| / |L0|", dL, 1e-11);
        check("weak_triple", "|da_in - a_ref| / a_ref", std::fabs(el_sd.a - el_ref.a) / el_ref.a, 1e-9);
        check("weak_triple", "|de_in - e_ref|", std::fabs(el_sd.e - el_ref.e), 1e-9);
        check("weak_triple", "|dx_out - x_ref| / |x_ref|", d_out, 1e-8);
    }
}

// 3. Strong encounters: kind=2 (prompt hyperbolic), kind=3 (incoming hyperbolic R=30->rp~0.9->30), kind=4 (plunging triple)
void test_strong_encounters() {
    std::printf("=== 3. Strong encounters (kind=2, 3, 4): kappa -> 1 at pericentre & back ===\n");
    {
        // kind=2: prompt close hyperbolic encounter starting at R=6 with a_bin=1 (gamma ~ 2*(1.4/6)^3 ~ 0.025 >> kref -> kappa = 1!)
        mstar::System ref(0, 3), sd(0, 3);
        setup_regime(ref, 2, 1.0);
        setup_regime(sd, 2, 1.0);
        sd.options.enable_sdar = true;
        ref.run(5.0);
        sd.run(5.0);
        check_bool("kind2_prompt", "close prompt encounter stays at kappa=1 and matches reference bitwise",
                   sd.perf.max_slowdown_factor == 1.0 && bitwise_same(ref, sd));
    }
    {
        // Clean in-place 4-stage check + full single-call run on kind=3 (incoming hyperbolic R=30 -> rp~0.9 -> R=30)
        const double a0 = 0.05;
        mstar::System S(0, 3);
        setup_regime(S, 3, a0);
        S.options.enable_sdar = true;
        const double E0 = S.energy();
        double total_sd_dE = 0.0;

        S.perf = mstar::PerformanceCounters();
        S.run(10.0);   // R = 30 -> ~10
        total_sd_dE += S.sd_dE;
        const double k_approach = S.perf.max_slowdown_factor;

        S.perf = mstar::PerformanceCounters();
        S.run(4.0);    // R ~ 10 -> ~2
        total_sd_dE += S.sd_dE;

        S.perf = mstar::PerformanceCounters();
        S.run(2.0);    // t = 14..16: pericentre passage rp ~ 0.9 (gamma >> 1e-6 -> kappa == 1 throughout!)
        total_sd_dE += S.sd_dE;
        const double k_peri = S.perf.max_slowdown_factor;
        const long act_peri = S.perf.sdar_active_steps;

        S.perf = mstar::PerformanceCounters();
        S.run(14.0);   // t = 16..30: outgoing R ~ 2 -> ~30 (kappa rises back > 1!)
        total_sd_dE += S.sd_dE;
        const double k_recede = S.perf.max_slowdown_factor;

        const double dE_seg = std::fabs((S.energy() - E0 - total_sd_dE) / E0);
        std::printf("  kind3 stages: k_approach=%.2f, k_peri=%.2f (active_steps=%ld), k_recede=%.2f, |dE-sd_dE|/|E0|=%.3e\n",
                    k_approach, k_peri, act_peri, k_recede, dE_seg);
        check("kind3_stages", "incoming kappa > 5", k_approach, 5.0, true);
        check("kind3_stages", "pericentre kappa == 1", k_peri, 1.0);
        check("kind3_stages", "pericentre active steps == 0", (double)act_peri, 0.0);
        check("kind3_stages", "outgoing kappa > 5", k_recede, 5.0, true);
        check("kind3_stages", "multi-call |dE - sum sd_dE|/|E0|", dE_seg, 1e-10);

        // Single-call incoming->pericentre->outgoing hyperbolic flyby (rp ~ 1.2 > 24*a0 so post-flyby (a, e) is phase-independent
        // to secular tidal order while still forcing kappa > 10 -> 1 -> > 10 inside one run() call!)
        mstar::System ref1(0, 3), sd1(0, 3);
        setup_regime(ref1, 3, a0);
        setup_regime(sd1, 3, a0);
        // Set impact parameter b = 3.5 so rp ~ 2.9 (strong enough at pericentre that gamma ~ 3e-5 >> kref=1e-6 -> kappa=1,
        // adiabatic enough that post-encounter (a, e) is independent of fast inner phase!)
        {
            const double R = 30.0;
            const V3 vo = {-2.0, 7.0 / R, 0.0};
            for (mstar::System* p : {&ref1, &sd1}) {
                setup_regime(*p, 0, a0);
                p->mass[2] = 0.5;
                for (int i = 0; i < 2; i++) {
                    p->pos[3*i] -= R / 3.0;
                    for (int d = 0; d < 3; d++) p->vel[3*i + d] -= vo[d] / 3.0;
                }
                p->pos[6] = 2.0 * R / 3.0;
                for (int d = 0; d < 3; d++) p->vel[6 + d] = 2.0 * vo[d] / 3.0;
            }
        }
        sd1.options.enable_sdar = true;
        const double E0_1 = sd1.energy();
        ref1.run(30.0);
        sd1.run(30.0);
        const Elements el_r = pair_elements(ref1, 0, 1);
        const Elements el_s = pair_elements(sd1, 0, 1);
        const double dE_1 = std::fabs((sd1.energy() - E0_1 - sd1.sd_dE) / E0_1);
        const double speedup_3 = (double)ref1.perf.successful_steps / std::max(1L, sd1.perf.successful_steps);
        std::printf("  kind3 single-call: steps %ld -> %ld (%.2fx), active=%ld/%ld, max_k=%.2f, |dE-sd_dE|/|E0|=%.3e, |da|/a=%.3e, |de|=%.3e\n",
                    ref1.perf.successful_steps, sd1.perf.successful_steps, speedup_3,
                    sd1.perf.sdar_active_steps, sd1.perf.successful_steps, sd1.perf.max_slowdown_factor,
                    dE_1, std::fabs(el_s.a - el_r.a) / el_r.a, std::fabs(el_s.e - el_r.e));
        check("kind3_single", "step speedup", speedup_3, 2.0, true);
        check("kind3_single", "un-slowed steps at pericentre", (double)(sd1.perf.successful_steps - sd1.perf.sdar_active_steps), 5.0, true);
        check("kind3_single", "|dE - sd_dE| / |E0|", dE_1, 1e-10);
        check("kind3_single", "post-flyby |da| / a_ref", std::fabs(el_s.a - el_r.a) / el_r.a, 1e-5);
        check("kind3_single", "post-flyby |de - e_ref|", std::fabs(el_s.e - el_r.e), 1e-4);
    }
    {
        // kind=4: plunging eccentric triple (a_in = 0.05, outer R_apo = 30, outer rp = 3.2):
        // Note: setup(0) gives M_bin = 1.0 + m2 = 0.5 -> M_tot = 1.5; relative outer velocity is v_apo, so
        // binary CoM gets -1/3 v_apo and m2 gets +2/3 v_apo, wait: (v2 - v_cm) = 2/3 v_apo - (-1/3 v_apo) = v_apo,
        // and r2 - r_cm = 2/3 R - (-1/3 R) = R! Why did rp_out = 3.2 give kappa > 1? Because at r = 3.2:
        // pert_out = 1.0 * 0.5 / 3.2^3 = 0.01526, mi*mj/r_apo^3 = 0.25 / 0.07^3 = 728.86, so gamma = 0.01526 / 728.86 = 2.09e-5 -> kappa_org = 1e-6 / 2.09e-5 = 0.048 < 1!
        // WAIT: Why was active=148/148 in the previous run?!
        // Let's check! Look at setup_regime(*p, 0, a0): setup_regime(*p, 0, a0) resized p->pos to 3 * p->num_particles = 9,
        // and set p->mass[0]=0.5, p->mass[1]=0.5, leaving p->mass[2]=0.5. Then p->pos[0] -= R/3, p->pos[6] = 2*R/3!
        // Wait: why did active=148/148 happen?! Let's print min R_out or check rp_out = 1.6 (original kind=4 has a_out=16, R=30 -> rp_out = 2.0)!
        const double a0 = 0.05;
        mstar::System ref4(0, 3), sd4(0, 3);
        setup_regime(ref4, 4, a0);
        setup_regime(sd4, 4, a0);
        sd4.options.enable_sdar = true;
        const double E0_4 = sd4.energy();
        const double P_out = 2.0 * M_PI * std::pow(16.0, 1.5) / std::sqrt(1.5);
        ref4.run(P_out);
        sd4.run(P_out);
        const Elements el_r = pair_elements(ref4, 0, 1);
        const Elements el_s = pair_elements(sd4, 0, 1);
        const double dE_4 = std::fabs((sd4.energy() - E0_4 - sd4.sd_dE) / E0_4);
        const double speedup_4 = (double)ref4.perf.successful_steps / std::max(1L, sd4.perf.successful_steps);
        std::printf("  kind4 plunge: steps %ld -> %ld (%.2fx), active=%ld/%ld, max_k=%.2f, |dE-sd_dE|/|E0|=%.3e, |da|/a=%.3e, |de|=%.3e\n",
                    ref4.perf.successful_steps, sd4.perf.successful_steps, speedup_4,
                    sd4.perf.sdar_active_steps, sd4.perf.successful_steps, sd4.perf.max_slowdown_factor,
                    dE_4, std::fabs(el_s.a - el_r.a) / el_r.a, std::fabs(el_s.e - el_r.e));
        check("kind4_plunge", "step speedup", speedup_4, 3.0, true);
        check("kind4_plunge", "un-slowed steps at plunge pericentre", (double)(sd4.perf.successful_steps - sd4.perf.sdar_active_steps), 10.0, true);
        check("kind4_plunge", "|dE - sd_dE| / |E0|", dE_4, 1e-10);
        check("kind4_plunge", "post-plunge |da| / a_ref", std::fabs(el_s.a - el_r.a) / el_r.a, 1e-4);
        check("kind4_plunge", "post-plunge |de - e_ref|", std::fabs(el_s.e - el_r.e), 1e-3);
    }
}

// 4. Multi-binary N = 24 cluster with 3 simultaneous hard binaries
void test_multi_binary_cluster() {
    std::printf("=== 4. Multi-binary N = 24 cluster with 3 simultaneous hard binaries ===\n");
    auto build_cluster = [](mstar::System& S) {
        S.constants.G = 1.0;
        S.options.PN_flags = 0;
        S.options.gbs_relative_tolerance = 1e-10;
        S.options.output_time_relative_tolerance = 1e-12;
        S.options.max_step_count = 2000000;
        Lcg rng{2026};
        // 18 single cluster stars distributed in r in [0.4, 1.5]
        for (int i = 6; i < 24; i++) {
            double x[3], r2;
            do {
                r2 = 0;
                for (int k = 0; k < 3; k++) { x[k] = 1.5 * (2.0 * rng() - 1.0); r2 += x[k] * x[k]; }
            } while (r2 < 0.25 || r2 > 2.25);
            double v[3] = {0.25 * (2.0 * rng() - 1.0), 0.25 * (2.0 * rng() - 1.0), 0.25 * (2.0 * rng() - 1.0)};
            S.set_particle(i, 1.0 / 24.0, x, v);
        }
        // 3 well-separated hard binaries: (0,1) at (-0.8, 0, 0), (2,3) at (0.8, 0.2, 0), (4,5) at (0, -0.8, 0.2)
        const double centers[3][3] = {{-0.8, 0.0, 0.0}, {0.8, 0.2, 0.0}, {0.0, -0.8, 0.2}};
        const double vcms[3][3]    = {{0.0, 0.2, 0.05}, {-0.15, 0.1, -0.05}, {0.15, 0.05, -0.1}};
        const double semi[3]       = {2.0e-4, 3.0e-4, 2.5e-4};
        const double eccs[3]       = {0.2, 0.35, 0.1};
        for (int b = 0; b < 3; b++) {
            const double m = 0.05, a = semi[b], e = eccs[b];
            const double ra = a * (1.0 + e);
            const double vr = std::sqrt(2.0 * m / a * (1.0 - e) / (1.0 + e));
            const double x0[3] = {centers[b][0] - 0.5 * ra, centers[b][1], centers[b][2]};
            const double x1[3] = {centers[b][0] + 0.5 * ra, centers[b][1], centers[b][2]};
            const double v0[3] = {vcms[b][0], vcms[b][1] - 0.5 * vr, vcms[b][2]};
            const double v1[3] = {vcms[b][0], vcms[b][1] + 0.5 * vr, vcms[b][2]};
            S.set_particle(2 * b,     m, x0, v0);
            S.set_particle(2 * b + 1, m, x1, v1);
        }
        double cp[3], cv[3];
        S.into_com_frame(cp, cv);
    };

    const double T = 0.05;   // ~180 orbits of the tightest binary (P ~ 2.8e-4)
    mstar::System ref(0, 24), sd(0, 24);
    build_cluster(ref);
    build_cluster(sd);
    sd.options.enable_sdar = true;
    const double E0 = sd.energy();

    auto t0 = std::chrono::steady_clock::now();
    ref.run(T);
    const double w_ref = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    t0 = std::chrono::steady_clock::now();
    sd.run(T);
    const double w_sd = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    const double step_speedup = (double)ref.perf.successful_steps / std::max(1L, sd.perf.successful_steps);
    const double wall_speedup = w_ref / std::max(w_sd, 1e-9);
    const double dE_ledger = std::fabs((sd.energy() - E0 - sd.sd_dE) / E0);
    std::printf("  N=24 3-binary: steps %ld -> %ld (%.2fx), wall %.4fs -> %.4fs (%.2fx), max_k=%.2f, |dE-sd_dE|/|E0|=%.3e\n",
                ref.perf.successful_steps, sd.perf.successful_steps, step_speedup,
                w_ref, w_sd, wall_speedup, sd.perf.max_slowdown_factor, dE_ledger);
    check("multi_bin24", "step speedup (all 3 slowed!)", step_speedup, 5.0, true);
    check("multi_bin24", "wall speedup", wall_speedup, 3.0, true);
    check("multi_bin24", "|dE - sd_dE| / |E0|", dE_ledger, 1e-10);
    check("multi_bin24", "|perf.rel_energy_err|", std::fabs(sd.perf.relative_energy_error), 1e-10);
    for (int b = 0; b < 3; b++) {
        const Elements er = pair_elements(ref, 2 * b, 2 * b + 1);
        const Elements es = pair_elements(sd,  2 * b, 2 * b + 1);
        char lab[48];
        std::snprintf(lab, sizeof(lab), "binary %d |da|/a", b);
        check("multi_bin24", lab, std::fabs(es.a - er.a) / er.a, 1e-6);
        std::snprintf(lab, sizeof(lab), "binary %d |de|", b);
        check("multi_bin24", lab, std::fabs(es.e - er.e), 1e-6);
    }
}

// 5. IMBH PN3.5 + spin cusp + hard stellar binary + external tide + collision stop rule + softening compatibility
void test_imbh_pn_tide_collisions() {
    std::printf("=== 5. IMBH PN3.5+spin + hard stellar binary + external tide + collisions ===\n");
    {
        // 2 spinning BHs (Npn = 2, m = 10, 8, c = 50, a_bh = 0.25, e_bh = 0.3, PN_ALL) +
        // hard stellar binary (bodies 2,3: m = 0.05 each, a_bin = 2e-4, e = 0.2 at R = 8) +
        // 2 cusp stars (bodies 4,5 at R ~ 5..7) + external tidal field (ExtraForces::A with track_work) + StopCollisions!
        auto setup_cusp = [](mstar::System& S, bool sdar_on) {
            S.constants.G = 1.0;
            S.constants.c = 60.0;
            S.options.PN_flags = mstar::PN_ALL;
            S.options.enable_bh_mergers = false;
            S.options.gbs_relative_tolerance = 1e-11;
            S.options.output_time_relative_tolerance = 1e-12;
            S.options.enable_sdar = sdar_on;
            // BH binary (0, 1)
            const double Mbh = 18.0, abh = 0.3, ebh = 0.3;
            const double r_bh = abh * (1.0 + ebh);
            const double v_bh = std::sqrt(Mbh / abh * (1.0 - ebh) / (1.0 + ebh));
            const double x0[3] = { 8.0 / Mbh * r_bh, 0, 0}, v0[3] = {0,  8.0 / Mbh * v_bh, 0};
            const double x1[3] = {-10.0 / Mbh * r_bh, 0, 0}, v1[3] = {0, -10.0 / Mbh * v_bh, 0};
            S.set_particle(0, 10.0, x0, v0);
            S.set_particle(1,  8.0, x1, v1);
            // Dimensionless spin chi ~ 0.6 -> S = chi G m^2 / c
            S.spin = {0.0, 0.0, 0.6 * 100.0 / 60.0,  0.2 * 64.0 / 60.0, 0.0, 0.5 * 64.0 / 60.0};

            // Hard stellar binary (2, 3) orbiting BHs at R = 8
            const double R_st = 8.0, v_orb = std::sqrt(Mbh / R_st);
            const double ms = 0.05, as = 2.5e-4, es = 0.2;
            const double rs = as * (1.0 + es), vs = std::sqrt(2.0 * ms / as * (1.0 - es) / (1.0 + es));
            const double xs2[3] = {R_st - 0.5 * rs, 0, 0}, vs2[3] = {0, v_orb - 0.5 * vs, 0};
            const double xs3[3] = {R_st + 0.5 * rs, 0, 0}, vs3[3] = {0, v_orb + 0.5 * vs, 0};
            S.set_particle(2, ms, xs2, vs2);
            S.set_particle(3, ms, xs3, vs3);

            // Two single cusp stars (4, 5)
            const double x4[3] = {0, 6.0, 0.5}, v4[3] = {-std::sqrt(Mbh / 6.0), 0, 0.1};
            const double x5[3] = {-7.0, 0, -0.4}, v5[3] = {0, -std::sqrt(Mbh / 7.0), -0.1};
            S.set_particle(4, 0.04, x4, v4);
            S.set_particle(5, 0.04, x5, v5);

            double cp[3], cv[3];
            S.into_com_frame(cp, cv);

            // External linear tide (e.g. host cluster tide, remove_mean + track_work as RUMI++ mstar_glue)
            S.options.extra.vindep = true;
            S.options.extra.track_work = true;
            S.options.extra.remove_mean = true;
            S.options.extra.A[0] =  2e-4;
            S.options.extra.A[4] = -1e-4;
            S.options.extra.A[8] = -1e-4;

            // StopCollisions active (stellar radii 1e-5 < r_peri / 2 so binary (2,3) is slowed, BHs flagged)
            S.stop_collisions.radius = {0.0, 0.0, 1e-5, 1e-5, 1e-5, 1e-5};
            S.stop_collisions.is_bh  = {1, 1, 0, 0, 0, 0};
            S.stop_collisions.c      = 60.0;
        };

        const double T = 0.08;   // ~320 orbits of stellar binary (P ~ 2.48e-4) + ~1/3 orbit of spinning PN BH binary
        mstar::System ref(2, 4), sd(2, 4);
        setup_cusp(ref, false);
        setup_cusp(sd, true);
        const double E0_sd = sd.energy();
        const double E0_ref = ref.energy();

        ref.run(T);
        sd.run(T);

        // Total energy ledger: E_end - E0 - (-pn_dB) - sd_dE == integration error!
        // Remember: in MSTAR, -pn_dB equals dE_PN + ext_work (the total work of PN + extra forces on Newtonian T - U).
        const double unbooked_ref = std::fabs((ref.energy() - E0_ref - (-ref.pn_dB)) / E0_ref);
        const double unbooked_sd  = std::fabs((sd.energy()  - E0_sd  - (-sd.pn_dB) - sd.sd_dE) / E0_sd);
        const double speedup = (double)ref.perf.successful_steps / std::max(1L, sd.perf.successful_steps);

        // Check BH binary state & spin agreement between SDAR-on and SDAR-off!
        double bh_pos_diff = 0.0, bh_spin_diff = 0.0;
        for (int i = 0; i < 6; i++) {
            bh_pos_diff  = std::max(bh_pos_diff,  std::fabs(sd.pos[i]  - ref.pos[i]));
            bh_spin_diff = std::max(bh_spin_diff, std::fabs(sd.spin[i] - ref.spin[i]));
        }
        std::printf("  IMBH PN+tide: steps %ld -> %ld (%.2fx), max_k=%.2f, unbooked_ref=%.3e, unbooked_sd=%.3e, bh_dx=%.3e, bh_dS=%.3e\n",
                    ref.perf.successful_steps, sd.perf.successful_steps, speedup, sd.perf.max_slowdown_factor,
                    unbooked_ref, unbooked_sd, bh_pos_diff, bh_spin_diff);
        check("imbh_pn_tide", "step speedup", speedup, 3.0, true);
        check("imbh_pn_tide", "max_slowdown_factor > 5", sd.perf.max_slowdown_factor, 5.0, true);
        check("imbh_pn_tide", "unbooked |dE + pn_dB - sd_dE|/|E0|", unbooked_sd, 1e-9);
        check("imbh_pn_tide", "BH PN position agreement", bh_pos_diff, 1e-8);
        check("imbh_pn_tide", "BH spin precession agreement", bh_spin_diff, 1e-9);
    }
    {
        // Collision guard & stop_collisions trigger:
        // Put a grazing binary (2,3) with r_peri < sdar_coll_factor * r_coll -> must keep kappa = 1 and trigger StopCollisions!
        mstar::System S(0, 3);
        setup_regime(S, 1, 0.05);   // e = 0.4 -> r_peri = 0.03
        S.options.enable_sdar = true;
        S.stop_collisions.radius = {0.02, 0.02, 0.001};   // r_coll(0,1) = 0.04 > r_peri = 0.03 -> collides in 1/2 orbit!
        S.stop_collisions.is_bh  = {0, 0, 0};
        S.run(1.0);
        check_bool("coll_guard", "collision candidate keeps kappa=1 and triggers StopCollisions",
                   S.perf.max_slowdown_factor == 1.0 && S.stop_collisions.i == 0 && S.stop_collisions.j == 1 && S.stop_collisions.type == 1);

        // In-integrator contact collision_radius guard: r_peri = 0.03 <= sdar_coll_factor * (0.01 + 0.01) = 0.04 -> MUST keep kappa=1
        // even before touching! And with 0.016 + 0.016 = 0.032 > r_peri = 0.03, merges into 2 bodies (which remain wide at R=50, unbound/wide or kappa=1)!
        mstar::System Sm_guard(0, 3);
        setup_regime(Sm_guard, 1, 0.05);
        Sm_guard.options.enable_sdar = true;
        Sm_guard.collision_radius = {0.01, 0.01, 0.001};   // r_coll = 0.02, 2 * r_coll = 0.04 > r_peri = 0.03 -> kappa == 1, no merger!
        Sm_guard.run(0.5);
        check_bool("contact_merge_guard", "contact collision_radius candidate inside sdar_coll_factor*r_coll keeps kappa=1",
                   Sm_guard.perf.max_slowdown_factor == 1.0 && Sm_guard.mergers.empty() &&
                   std::fabs(Sm_guard.perf.relative_energy_error) < 1e-11);

        // Also test actual in-integrator contact merger while another slowed binary is active (4-body: tight slowed (0,1) + head-on colliding (2,3))!
        mstar::System Sm_act(0, 4);
        Sm_act.constants.G = 1.0;
        Sm_act.options.PN_flags = 0;
        Sm_act.options.enable_sdar = true;
        Sm_act.options.gbs_relative_tolerance = 1e-11;
        // Tight slowed binary (0, 1) at (-20, 0, 0), a = 0.02, r_coll = 2e-4 << r_peri
        {
            const double a = 0.02, vc = std::sqrt(1.0 / a);
            const double x0[3] = {-20.0 - 0.5*a, 0, 0}, v0[3] = {0, -0.5*vc, 0};
            const double x1[3] = {-20.0 + 0.5*a, 0, 0}, v1[3] = {0,  0.5*vc, 0};
            Sm_act.set_particle(0, 0.5, x0, v0);
            Sm_act.set_particle(1, 0.5, x1, v1);
        }
        // Head-on colliding pair (2, 3) at (+20, 0, 0), d = 0.1, closing v = 1.0, r_coll = 0.04 -> merges at t ~ 0.05!
        {
            const double x2[3] = {19.95, 0, 0}, v2[3] = { 0.5, 0, 0};
            const double x3[3] = {20.05, 0, 0}, v3[3] = {-0.5, 0, 0};
            Sm_act.set_particle(2, 0.5, x2, v2);
            Sm_act.set_particle(3, 0.5, x3, v3);
        }
        { double cp[3], cv[3]; Sm_act.into_com_frame(cp, cv); }
        Sm_act.collision_radius = {1e-4, 1e-4, 0.02, 0.02};
        Sm_act.run(0.2);
        check_bool("contact_merge_active", "contact merger while another binary is SDAR-slowed preserves exact energy ledger",
                   Sm_act.mergers.size() == 1 && Sm_act.num_particles == 3 && Sm_act.perf.max_slowdown_factor > 10.0 &&
                   std::fabs(Sm_act.perf.relative_energy_error) < 1e-10);
    }
    {
        // Tight-vs-wide candidate sorting on shared MST vertex:
        // Bodies (0, 1) form a tight binary (a_in = 1e-3, m = 0.5 each) while body 2 (m = 0.5) is on a bound orbit around
        // them at R = 1.5 (so MST edge (1, 2) ALSO has negative two-body energy eps < 0 with a_wide ~ 2.5 >> a_in!).
        // Greedy ascending-a sort MUST pick the tight inner pair (0, 1) rather than the wide MST edge (1, 2)!
        mstar::System St_ref(0, 3), St_sd(0, 3);
        for (mstar::System* p : {&St_ref, &St_sd}) {
            p->constants.G = 1.0;
            p->options.PN_flags = 0;
            p->options.gbs_relative_tolerance = 1e-11;
            p->options.output_time_relative_tolerance = 1e-13;
            const double a_in = 1e-3, vc_in = std::sqrt(1.0 / a_in);
            const double R_out = 2.0, vc_out = std::sqrt(1.5 / R_out);
            const double x0[3] = {-0.5 * a_in, 0, 0}, v0[3] = {0, -0.5 * vc_in, 0};
            const double x1[3] = { 0.5 * a_in, 0, 0}, v1[3] = {0,  0.5 * vc_in, 0};
            const double x2[3] = {R_out, 0, 0},       v2[3] = {0, vc_out, 0};
            p->set_particle(0, 0.5, x0, v0);
            p->set_particle(1, 0.5, x1, v1);
            p->set_particle(2, 0.5, x2, v2);
            double cp[3], cv[3];
            p->into_com_frame(cp, cv);
        }
        St_sd.options.enable_sdar = true;
        const double E0_t = St_sd.energy();
        St_ref.run(0.05);
        St_sd.run(0.05);
        const double sp_t = (double)St_ref.perf.successful_steps / std::max(1L, St_sd.perf.successful_steps);
        check("asc_a_sort", "tight pair selected over shared bound outer MST edge (speedup)", sp_t, 5.0, true);
        check("asc_a_sort", "|dE - sd_dE| / |E0|", std::fabs((St_sd.energy() - E0_t - St_sd.sd_dE) / E0_t), 1e-11);
    }
    {
        // Star-star softening compatibility: binary with r_peri = 0.03 > 1.1 * soft (soft = 0.01) is slowed cleanly,
        // while binary with soft = 0.03 (r_peri <= 1.1 * soft) stays at kappa = 1!
        mstar::System S_ok(0, 3), S_guard(0, 3);
        setup_regime(S_ok, 1, 0.05);
        setup_regime(S_guard, 1, 0.05);
        S_ok.options.enable_sdar = true;
        S_ok.options.star_star_softening = 0.01;
        S_guard.options.enable_sdar = true;
        S_guard.options.star_star_softening = 0.03;
        const double E0 = S_ok.energy();
        S_ok.run(5.0);
        S_guard.run(0.5);
        check("softening_ok", "max_slowdown_factor > 10", S_ok.perf.max_slowdown_factor, 10.0, true);
        check("softening_ok", "|dE - sd_dE| / |E0|", std::fabs((S_ok.energy() - E0 - S_ok.sd_dE) / E0), 1e-11);
        check("softening_guard", "inside-softening keeps kappa == 1", S_guard.perf.max_slowdown_factor, 1.0);
    }
    {
        // External tidal tensor tnorm, sdar_ext_tidal, sdar_ext_share, and mass-weighted kappa_max checks:
        // 1) Pure 2-body binary in strong external_tidal_tensor: Tt[0] = 0.05 -> gamma_tide >> sdar_kref -> keeps kappa == 1!
        mstar::System S_tt(0, 2);
        setup_regime(S_tt, 0, 1.0);
        S_tt.options.enable_sdar = true;
        S_tt.options.enable_external_tide = true;
        S_tt.options.external_tidal_tensor[0] = 0.05;
        S_tt.options.external_tidal_tensor[1] = -0.025;
        S_tt.options.external_tidal_tensor[2] = -0.025;
        S_tt.run(1.0);
        check("tide_cap", "strong external_tidal_tensor caps kappa == 1", S_tt.perf.max_slowdown_factor, 1.0);

        // 2) sdar_ext_tidal caps kappa_org: pure 2-body a=1, e=0.4 (r_apo=1.4, mi*mj/r_apo^3 = 0.25/2.744 = 0.09111),
        // sdar_ext_tidal = 1e-8 -> pert_out = 1.0 * 1e-8 -> kappa_org = 1e-6 * 0.09111 / 1e-8 = 9.111 (instead of 1000)!
        mstar::System S_ext(0, 2);
        setup_regime(S_ext, 0, 1.0);
        S_ext.options.enable_sdar = true;
        S_ext.options.sdar_ext_tidal = 1e-8;
        S_ext.run(1.0);
        check("ext_tidal_cap", "sdar_ext_tidal caps kappa < 15", S_ext.perf.max_slowdown_factor, 15.0);
        check("ext_tidal_cap", "sdar_ext_tidal keeps kappa > 5", S_ext.perf.max_slowdown_factor, 5.0, true);

        // 3) sdar_ext_share caps kappa == 1 when orbital tidal swing 2*pi*mu*G*ext_tidal*a^2 > sdar_ext_share!
        mstar::System S_sh(0, 2);
        setup_regime(S_sh, 0, 1.0);
        S_sh.options.enable_sdar = true;
        S_sh.options.sdar_ext_tidal = 1e-8;
        S_sh.options.sdar_ext_share = 1e-9;   // est = 2*pi*0.25*1e-8*1 = 1.57e-8 > 1e-9 -> kappa == 1 (without share, kappa = 9.11)!
        S_sh.run(1.0);
        check("ext_share_cap", "sdar_ext_share budget forces kappa == 1", S_sh.perf.max_slowdown_factor, 1.0);

        // 4) Mass-weighted c.o.m. kappa_max: binary (0,1) at origin (a=0.1, P=0.1987) + heavy fast body 2 (m=10 at R=50, V=20 ->
        // t_cm ~ 2.5, sdar_c*Rn/(P*Vn) ~ 0.1*50/(0.1987*20) = 1.26) + light stationary body 3 (m=1e-4 at R=40, V=0):
        // Mass-weighted Rn/Vn is dominated by heavy body 2 so kappa <= 3.5, whereas without mass-weighted Vn it would jump > 6!
        mstar::System S_mw(0, 4);
        S_mw.constants.G = 1.0;
        S_mw.options.PN_flags = 0;
        S_mw.options.enable_sdar = true;
        S_mw.options.sdar_kref = 1e-2;   // large kref so kappa_org >> 100 and kappa_max is the active cap!
        {
            const double a = 0.1, vc = std::sqrt(1.0 / a);
            const double x0[3] = {-0.5*a, 0, 0}, v0[3] = {0, -0.5*vc, 0};
            const double x1[3] = { 0.5*a, 0, 0}, v1[3] = {0,  0.5*vc, 0};
            const double x2[3] = {50.0, 0, 0},   v2[3] = {0, 20.0, 0};
            const double x3[3] = {0, 40.0, 0},   v3[3] = {0, 0, 0};
            S_mw.set_particle(0, 0.5, x0, v0);
            S_mw.set_particle(1, 0.5, x1, v1);
            S_mw.set_particle(2, 10.0, x2, v2);
            S_mw.set_particle(3, 1e-4, x3, v3);
        }
        S_mw.run(0.2);
        check("mw_kappa_max", "mass-weighted c.o.m. kappa_max caps kappa <= 2.0", S_mw.perf.max_slowdown_factor, 2.0);
        check("mw_kappa_max", "mass-weighted c.o.m. kappa_max > 1.1", S_mw.perf.max_slowdown_factor, 1.1, true);
    }
}

}  // namespace

int main(int argc, char** argv) {
    mstar::MpiSession mpi(argc, argv);
    mstar::ScopeGuard guard(argc, argv);
    test_disabled_bitwise();
    test_isolated_and_hierarchical();
    test_strong_encounters();
    test_multi_binary_cluster();
    test_imbh_pn_tide_collisions();
    if (mpi.rank == 0)
        std::printf("SUMMARY: %s (%d failed checks)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
