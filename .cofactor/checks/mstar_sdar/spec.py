"""mstar_sdar: extract MSTAR softening + multi-binary SDAR drift/pair kernels verbatim from src/kernels.hpp and src/engine.cpp."""
import sys
import extract


def spec(X, B):
    X.functions("ext_softening.h", [
        ("src/kernels.hpp", r"^KOKKOS_INLINE_FUNCTION double softened_inverse_r\(",
         "KOKKOS_INLINE_FUNCTION double softened_inverse_r(double r, double h)"),
        ("src/kernels.hpp", r"^KOKKOS_INLINE_FUNCTION double softened_inverse_r3\(",
         "KOKKOS_INLINE_FUNCTION double softened_inverse_r3(double r, double h)"),
    ])
    X.block(
        "ext_sdar_clean.h",
        "src/engine.cpp",
        "    int n_sd = 0;",
        "    int cmode = 0;",
    )
    X.variant(
        "ext_sdar_clean.h",
        "ext_sdar_bug.h",
        [(
            "return (sd_inv_p(i) - 1.0) * (mj / (mi + mj)) * rel;",
            "return (sd_inv_p(i) - 1.0) * 0.5 * rel; /* PLANTED BUG: equal-mass 1/2 instead of mj/(mi+mj) breaks dT_sd/dp_i */",
        )],
    )
    X.block(
        "ext_pair_kernel.h",
        "src/engine.cpp",
        "    KOKKOS_INLINE_FUNCTION bool pair_kernel(",
        "    // integration.c separation_and_r2:",
    )


if __name__ == "__main__":
    extract.run(spec, sys.argv)
