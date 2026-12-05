/*******************************************************************************

   Computes the sparse Jacobian of the trapezoidal collocation defects of a
   damped pendulum with an unknown damping coefficient, as they appear in
   trajectory optimisation, with the sparse Jacobian drivers in adjoint mode
   (rows coloured) and in forward mode (columns coloured), and the sparse
   Hessian of the Lagrangian with the sparse Hessian driver. The entries are
   checked against the dense Jacobian and Hessian.

   This file is part of XAD, a comprehensive C++ library for
   automatic differentiation.

   Copyright (C) 2010-2026 Xcelerit Computing Ltd.

   This program is free software: you can redistribute it and/or modify
   it under the terms of the GNU Affero General Public License as published
   by the Free Software Foundation, either version 3 of the License, or
   (at your option) any later version.

   This program is distributed in the hope that it will be useful,
   but WITHOUT ANY WARRANTY; without even the implied warranty of
   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
   GNU Affero General Public License for more details.

   You should have received a copy of the GNU Affero General Public License
   along with this program.  If not, see <http://www.gnu.org/licenses/>.

******************************************************************************/

#include <XAD/Hessian.hpp>
#include <XAD/Jacobian.hpp>
#include <XAD/SparseHessian.hpp>
#include <XAD/SparseJacobian.hpp>
#include <XAD/XAD.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <utility>
#include <vector>

// number of collocation intervals and their length
const std::size_t K = 100;
const double H = 0.05;

// derivatives per sweep: 4 rows in adjoint mode, 8 columns in forward mode, 4 columns of the
// Hessian per recording
const unsigned ADJOINT_LANES = 4;
const unsigned FORWARD_LANES = 8;
const unsigned HESSIAN_LANES = 4;

// Inputs: angle theta_k and angular velocity omega_k at the nodes k = 0..K, stored as
// x[2k] = theta_k and x[2k + 1] = omega_k, then the damping coefficient c = x[2K + 2].
// Outputs: for each interval k, the trapezoidal defects of
//   theta' = omega,  omega' = -sin(theta) - c omega.
template <typename T>
std::vector<T> defects(const std::vector<T>& x)
{
    using std::sin;
    const T& c = x[2 * K + 2];
    std::vector<T> d(2 * K);
    for (std::size_t k = 0; k < K; ++k)
    {
        const T& theta0 = x[2 * k];
        const T& omega0 = x[2 * k + 1];
        const T& theta1 = x[2 * k + 2];
        const T& omega1 = x[2 * k + 3];
        d[2 * k] = theta1 - theta0 - 0.5 * H * (omega0 + omega1);
        d[2 * k + 1] =
            omega1 - omega0 - 0.5 * H * (-sin(theta0) - c * omega0 - sin(theta1) - c * omega1);
    }
    return d;
}

// each defect depends on the states at both ends of its interval; the second one also on c
xad::SparsityPattern defectPattern()
{
    std::vector<std::pair<std::size_t, std::size_t>> entries;
    for (std::size_t k = 0; k < K; ++k)
        for (std::size_t row = 2 * k; row < 2 * k + 2; ++row)
        {
            for (std::size_t col = 2 * k; col < 2 * k + 4; ++col) entries.emplace_back(row, col);
            if (row == 2 * k + 1)
                entries.emplace_back(row, 2 * K + 2);
        }
    return xad::SparsityPattern(2 * K, 2 * K + 3, entries);
}

// The Lagrangian of the optimiser, sum_i w_i d_i(x), whose Hessian it needs. The first defect
// of each interval is linear; the second one has the second derivatives -h/2 sin(theta) in the
// angles and h/2 in (c, omega).
template <typename T>
T lagrangian(const std::vector<T>& x, const std::vector<double>& w)
{
    const std::vector<T> d = defects(x);
    T sum = 0.0;
    for (std::size_t i = 0; i < d.size(); ++i) sum += w[i] * d[i];
    return sum;
}

// the lower triangle of the Hessian of the Lagrangian: (theta_k, theta_k) and (c, omega_k)
xad::SparsityPattern lagrangianPattern()
{
    std::vector<std::pair<std::size_t, std::size_t>> entries;
    for (std::size_t k = 0; k <= K; ++k)
    {
        entries.emplace_back(2 * k, 2 * k);
        entries.emplace_back(2 * K + 2, 2 * k + 1);
    }
    return xad::SparsityPattern(2 * K + 3, 2 * K + 3, entries);
}

std::vector<double> makeWeights()
{
    std::vector<double> w(2 * K);
    for (std::size_t i = 0; i < w.size(); ++i) w[i] = 1.0 + 0.01 * double(i);
    return w;
}

std::vector<double> makeInput()
{
    std::vector<double> x(2 * K + 3);
    for (std::size_t k = 0; k <= K; ++k)
    {
        x[2 * k] = 0.8 * std::cos(0.3 * double(k));
        x[2 * k + 1] = -0.2 * std::sin(0.3 * double(k));
    }
    x[2 * K + 2] = 0.1;
    return x;
}

// dense Jacobian with adjoint mode: one adjoint sweep per output
std::vector<std::vector<double>> denseJacobian(const std::vector<double>& x0)
{
    typedef xad::adj<double> mode;
    typedef mode::active_type AD;
    mode::tape_type tape;
    std::vector<AD> x(x0.begin(), x0.end());
    std::function<std::vector<AD>(std::vector<AD>&)> f = [](std::vector<AD>& in)
    { return defects(in); };
    return computeJacobian(x, f);
}

// sparse Jacobian with the active type AD, values in the CSR order of the pattern
template <typename AD>
std::vector<double> sparseJacobian(const std::vector<double>& x0,
                                   const xad::SparseJacobianPlan<AD>& plan)
{
    std::vector<AD> x(x0.begin(), x0.end());
    std::vector<double> values;
    xad::computeSparseJacobian(x, [](std::vector<AD>& in) { return defects(in); }, plan, values);
    return values;
}

// dense Hessian with forward over adjoint mode: one recording per input
std::vector<std::vector<double>> denseHessian(const std::vector<double>& x0,
                                              const std::vector<double>& w)
{
    typedef xad::fwd_adj<double> mode;
    typedef mode::active_type AD;
    mode::tape_type tape;
    std::vector<AD> x(x0.begin(), x0.end());
    std::function<AD(std::vector<AD>&)> f = [&](std::vector<AD>& in) { return lagrangian(in, w); };
    return computeHessian(x, f);
}

// sparse Hessian with the active type AD, values in the CSR order of the pattern
template <typename AD>
std::vector<double> sparseHessian(const std::vector<double>& x0, const std::vector<double>& w,
                                  const xad::SparseHessianPlan<AD>& plan)
{
    std::vector<AD> x(x0.begin(), x0.end());
    std::vector<double> values;
    xad::computeSparseHessian(
        x, [&](std::vector<AD>& in) { return lagrangian(in, w); }, plan, values);
    return values;
}

// prints the largest difference to the dense matrix and returns true if it is small; step names
// what one group of lanes costs: a sweep, or a recording for the Hessian
bool check(const char* name, const char* step, unsigned colours, unsigned lanes,
           const std::vector<double>& values, const xad::SparsityPattern& p,
           const std::vector<std::vector<double>>& dense)
{
    const double TOL = 1e-12;
    double maxErr = 0.0;
    bool ok = true;
    for (std::size_t i = 0; i < p.getRows(); ++i)
        for (std::size_t e = p.getRowStart()[i]; e < p.getRowStart()[i + 1]; ++e)
        {
            const double expected = dense[i][p.getColIndex()[e]];
            const double err = std::abs(values[e] - expected) / std::max(1.0, std::abs(expected));
            // written so that a NaN fails
            ok = ok && err <= TOL;
            maxErr = std::max(maxErr, err);
        }
    const unsigned sweeps = (colours + lanes - 1) / lanes;
    std::cout << name << ": " << colours << " colours, " << sweeps << " " << step
              << (sweeps == 1 ? "" : "s") << ", max relative error " << maxErr
              << (ok ? " (OK)" : " (FAILED)") << "\n";
    return ok;
}

int main()
{
    const std::vector<double> x = makeInput();
    const xad::SparsityPattern p = defectPattern();
    const std::vector<std::vector<double>> dense = denseJacobian(x);
    std::cout << "Jacobian: " << p.getRows() << " x " << p.getCols() << ", " << p.getNumNonZeros()
              << " non-zero entries\n";

    // adjoint mode, 4 rows per sweep: the column of c is shared by every second row, so those
    // rows all need different colours
    typedef xad::AReal<double, ADJOINT_LANES> ADJ;
    xad::Tape<double, ADJOINT_LANES> tape;
    const xad::SparseJacobianPlan<ADJ> rows(p);
    bool ok = check("rows (adjoint)", "sweep", rows.getNumColours(), ADJOINT_LANES,
                    sparseJacobian(x, rows), p, dense);

    // forward mode, 8 columns per evaluation: the states of every other node can share colours
    typedef xad::FReal<double, FORWARD_LANES> FWD;
    const xad::SparseJacobianPlan<FWD> columns(p);
    ok = check("columns (forward)", "sweep", columns.getNumColours(), FORWARD_LANES,
               sparseJacobian(x, columns), p, dense) &&
         ok;

    // Hessian of the Lagrangian, 4 directions per recording: the angles have no neighbours, and
    // the omegas are only coupled through c, so two colours are enough
    const std::vector<double> w = makeWeights();
    const xad::SparsityPattern hp = lagrangianPattern();
    std::cout << "Hessian of the Lagrangian: " << hp.getRows() << " x " << hp.getCols() << ", "
              << hp.getNumNonZeros() << " non-zero entries in the lower triangle\n";
    typedef xad::AReal<xad::FReal<double, HESSIAN_LANES>> FWDADJ;
    xad::Tape<xad::FReal<double, HESSIAN_LANES>> hessianTape;
    const xad::SparseHessianPlan<FWDADJ> hessian(hp);
    ok = check("Hessian (forward over adjoint)", "recording", hessian.getNumColours(),
               HESSIAN_LANES, sparseHessian(x, w, hessian), hp, denseHessian(x, w)) &&
         ok;

    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
