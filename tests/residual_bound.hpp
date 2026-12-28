// This file is a part of ChASE.
// Copyright (c) 2015-2026, Simulation and Data Laboratory Quantum Materials,
//   Forschungszentrum Juelich GmbH, Germany. All rights reserved.
// License is 3-clause BSD:
// https://github.com/ChASE-library/ChASE

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <limits>

namespace chase
{
namespace test
{

// True if the GPU filter runs with Ozaki-II emulation in this build and run.
inline bool gpuOzakiActive()
{
#if defined(CHASE_ENABLE_OZAKI)
    char const* disable = std::getenv("CHASE_DISABLE_OZAKI");
    return disable == nullptr || std::atoi(disable) == 0;
#else
    return false;
#endif
}

// Upper bound for the absolute residual ||H v_i - lambda_i v_i|| checked by
// the Clement solve tests.
//
// ChASE's residual and tolerance are absolute. The test matrices have
// eigenvalues up to N - 1 in magnitude (about 1000 for N = 1001), so a fixed
// absolute bound can lie below what the arithmetic can deliver:
//
// - A backward-stable solve reaches about c * eps * ||H||. Here ||H|| is
//   estimated by the largest magnitude of the computed Ritz values. With
//   c = 64 the bound is 7.6e-3 in single precision for N = 1001; in double
//   precision it stays far below the usual tolerances.
// - With Ozaki-II emulation, the number of moduli is chosen so that the
//   error of the product with the scaled matrix (H - cI) / e is below the
//   solver tolerance, so the absolute error of H V is about
//   solver_tol * |e| <= solver_tol * ||H||.
//
// The bound is the largest of tol and the applicable terms above. tol is the
// test's absolute bound, solver_tol the tolerance passed to the solver.
template <typename R>
R residualBound(R tol, R solver_tol, R const* ritzv, std::size_t n, bool ozaki)
{
    R scale = R(1);
    for (std::size_t i = 0; i < n; ++i)
        scale = std::max(scale, std::abs(ritzv[i]));

    constexpr R c = R(64);
    R bound = std::max(tol, c * std::numeric_limits<R>::epsilon() * scale);
    if (ozaki)
        bound = std::max(bound, solver_tol * scale);
    return bound;
}

} // namespace test
} // namespace chase
