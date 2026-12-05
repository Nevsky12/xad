/*******************************************************************************

   Tests for the star colouring and the sparse Hessian driver.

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
#include <XAD/SparseHessian.hpp>
#include <XAD/XAD.hpp>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <atomic>
#include <cmath>
#include <functional>
#include <random>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

using namespace ::testing;

namespace
{

// f = sum_{i < n - 1} (x_i^2 x_{i+1} + p sin(x_i)), with p = x_{n-1} shared by all terms: a
// tridiagonal Hessian with a dense last row and column
template <class T>
T arrow(std::vector<T>& x)
{
    using std::sin;
    const std::size_t m = x.size() - 1;
    T f = 0.0;
    for (std::size_t i = 0; i < m; ++i) f += x[i] * x[i] * x[i + 1] + x[m] * sin(x[i]);
    return f;
}

// the lower triangle of the Hessian of arrow, or the whole Hessian
xad::SparsityPattern arrowPattern(std::size_t n, bool lower)
{
    std::vector<std::pair<std::size_t, std::size_t>> entries;
    for (std::size_t i = 0; i + 1 < n; ++i)
    {
        entries.emplace_back(i, i);
        entries.emplace_back(i + 1, i);
        entries.emplace_back(n - 1, i);
        if (!lower)
        {
            entries.emplace_back(i, i + 1);
            entries.emplace_back(i, n - 1);
        }
    }
    return xad::SparsityPattern(n, n, entries);
}

// numbers of inputs of arrow in the tests
const std::size_t SIZES[] = {2, 3, 7, 20};

std::vector<double> arrowPoint(std::size_t n)
{
    std::vector<double> x(n);
    for (std::size_t j = 0; j < n; ++j) x[j] = 0.3 + 0.1 * std::sin(1.7 * double(j));
    return x;
}

// the entries of the pattern, from the dense Hessian of arrow
std::vector<double> arrowReference(const std::vector<double>& point, const xad::SparsityPattern& p)
{
    typedef xad::AReal<xad::FReal<double>> AD;
    xad::Tape<xad::FReal<double>> tape;
    std::vector<AD> x(point.begin(), point.end());
    std::function<AD(std::vector<AD>&)> f = arrow<AD>;
    std::vector<std::vector<double>> dense = xad::computeHessian(x, f, &tape);
    std::vector<double> values;
    for (std::size_t i = 0; i < p.getRows(); ++i)
        for (std::size_t k = p.getRowStart()[i]; k < p.getRowStart()[i + 1]; ++k)
            values.push_back(dense[i][p.getColIndex()[k]]);
    return values;
}

template <class AD>
void checkHessian()
{
    for (std::size_t n : SIZES)
        for (bool lower : {true, false})
        {
            const xad::SparsityPattern p = arrowPattern(n, lower);
            const std::vector<double> point = arrowPoint(n);
            const std::vector<double> expected = arrowReference(point, p);
            const xad::SparseHessianPlan<AD> plan(p);
            typename AD::tape_type tape;
            std::vector<AD> x(point.begin(), point.end());
            std::vector<double> values(3, -1.0);
            xad::computeSparseHessian(x, arrow<AD>, plan, values, &tape);
            EXPECT_THAT(values, Pointwise(DoubleNear(1e-13), expected)) << "n = " << n;
        }
}

// symmetric pattern of a random graph, with some diagonal entries
xad::SparsityPattern randomSymmetric(std::mt19937& rng, std::size_t n, unsigned density,
                                     bool hub = false)
{
    std::vector<std::pair<std::size_t, std::size_t>> entries;
    for (std::size_t i = 0; i < n; ++i)
    {
        if (rng() % 2 == 0)
            entries.emplace_back(i, i);
        // vertex 0 adjacent to all others, so that it is coloured last
        if (hub && i > 0)
        {
            entries.emplace_back(i, 0);
            entries.emplace_back(0, i);
        }
        for (std::size_t j = 0; j < i; ++j)
            if (rng() % density == 0)
            {
                entries.emplace_back(i, j);
                entries.emplace_back(j, i);
            }
    }
    return xad::SparsityPattern(n, n, entries);
}

}  // namespace

TEST(SparseHessian, StarColouringIsValid)
{
    std::mt19937 rng(1729);
    for (int trial = 0; trial < 200; ++trial)
    {
        const std::size_t n = 1 + rng() % 25;
        const xad::SparsityPattern p =
            randomSymmetric(rng, n, 2 + unsigned(trial % 5), trial % 4 == 0);
        const xad::detail::StarColouring c(p);
        const std::vector<std::size_t>& start = p.getRowStart();
        const std::vector<std::size_t>& col = p.getColIndex();
        auto adjacent = [&](std::size_t a, std::size_t b)
        { return a != b && std::binary_search(&col[start[a]], &col[0] + start[a + 1], b); };
        for (std::size_t a = 0; a < n; ++a)
            for (std::size_t k = start[a]; k < start[a + 1]; ++k)
            {
                const std::size_t b = col[k];
                ASSERT_NE(xad::detail::NO_COLOUR, c.colour[a]);
                if (a == b)
                    continue;
                // neighbours have different colours
                EXPECT_NE(c.colour[a], c.colour[b]);
                // no path a - b - x - y on two colours
                for (std::size_t f = start[b]; f < start[b + 1]; ++f)
                {
                    const std::size_t x = col[f];
                    if (x == a || x == b || c.colour[x] != c.colour[a])
                        continue;
                    for (std::size_t h = start[x]; h < start[x + 1]; ++h)
                    {
                        const std::size_t y = col[h];
                        EXPECT_FALSE(y != a && y != b && y != x && c.colour[y] == c.colour[b])
                            << a << " " << b << " " << x << " " << y;
                    }
                }
            }
        // every entry (i, j) is read in a row r from a colour g, where the other index is the
        // only vertex of colour g that is r or one of its neighbours
        std::vector<int> reads(p.getNumNonZeros(), 0);
        for (unsigned g = 0; g < c.numColours; ++g)
            for (std::size_t q = c.readStart[g]; q < c.readStart[g + 1]; ++q)
            {
                const std::size_t e = c.readEntry[q], r = c.readRow[q];
                const std::size_t i =
                    std::size_t(std::upper_bound(start.begin(), start.end(), e) - start.begin()) -
                    1;
                const std::size_t j = col[e];
                ASSERT_TRUE(r == i || r == j);
                const std::size_t other = r == i ? j : i;
                EXPECT_EQ(g, c.colour[other]);
                for (std::size_t m = c.groupStart[g]; m < c.groupStart[g + 1]; ++m)
                {
                    const std::size_t v = c.members[m];
                    if (v != other)
                    {
                        EXPECT_FALSE(v == r || adjacent(r, v));
                    }
                }
                ++reads[e];
            }
        EXPECT_THAT(reads, Each(1));
    }
}

TEST(SparseHessian, ColourCounts)
{
    // diagonal: 1; arrowhead without the tridiagonal part: 2; tridiagonal: 3
    std::vector<std::pair<std::size_t, std::size_t>> diagonal, star, tridiagonal;
    for (std::size_t i = 0; i < 10; ++i)
    {
        diagonal.emplace_back(i, i);
        star.emplace_back(9, i);
        if (i > 0)
            tridiagonal.emplace_back(i, i - 1);
    }
    EXPECT_EQ(1u, xad::detail::StarColouring(xad::SparsityPattern(10, 10, diagonal)).numColours);
    EXPECT_EQ(2u, xad::detail::StarColouring(xad::SparsityPattern(10, 10, star)).numColours);
    EXPECT_EQ(3u, xad::detail::StarColouring(xad::SparsityPattern(10, 10, tridiagonal)).numColours);
    EXPECT_EQ(4u, xad::SparseHessianPlan<xad::AReal<xad::FReal<double>>>(arrowPattern(20, true))
                      .getNumColours());
}

TEST(SparseHessian, MatchesDense)
{
    checkHessian<xad::AReal<xad::FReal<double>>>();
    checkHessian<xad::AReal<xad::FReal<double, 4>>>();
    checkHessian<xad::ARealDirect<xad::FRealDirect<double>>>();
}

TEST(SparseHessian, RandomPatternsInSeveralRecordings)
{
    // f = sum over the edges (i, j) of x_i x_j sin(x_i), plus sum of x_i^3 / 6; with 4 directions,
    // a pattern of more than 4 colours needs several recordings
    typedef xad::AReal<xad::FReal<double, 4>> AD;
    typedef xad::AReal<xad::FReal<double>> AD1;
    std::mt19937 rng(42);
    int severalRecordings = 0;
    for (int trial = 0; trial < 40; ++trial)
    {
        const std::size_t n = 2 + rng() % 14;
        // the complete graph needs one colour per vertex; odd trials pass the upper triangle
        const xad::SparsityPattern full = randomSymmetric(rng, n, trial % 10 == 0 ? 1 : 3);
        std::vector<std::pair<std::size_t, std::size_t>> edges, triangle;
        for (std::size_t i = 0; i < n; ++i)
        {
            triangle.emplace_back(i, i);
            for (std::size_t k = full.getRowStart()[i]; k < full.getRowStart()[i + 1]; ++k)
                if (full.getColIndex()[k] < i)
                {
                    edges.emplace_back(i, full.getColIndex()[k]);
                    if (trial % 2 == 0)
                        triangle.emplace_back(i, full.getColIndex()[k]);
                    else
                        triangle.emplace_back(full.getColIndex()[k], i);
                }
        }
        auto f = [&](std::vector<AD>& x) -> AD
        {
            AD s = 0.0;
            for (std::size_t i = 0; i < x.size(); ++i) s += x[i] * x[i] * x[i] / 6.0;
            for (const auto& e : edges) s += x[e.first] * x[e.second] * sin(x[e.first]);
            return s;
        };
        std::function<AD1(std::vector<AD1>&)> f1 = [&](std::vector<AD1>& x) -> AD1
        {
            AD1 s = 0.0;
            for (std::size_t i = 0; i < x.size(); ++i) s += x[i] * x[i] * x[i] / 6.0;
            for (const auto& e : edges) s += x[e.first] * x[e.second] * sin(x[e.first]);
            return s;
        };
        const std::vector<double> point = arrowPoint(n);
        std::vector<AD1> x1(point.begin(), point.end());
        std::vector<std::vector<double>> dense;
        {
            xad::Tape<xad::FReal<double>> tape1;
            dense = xad::computeHessian(x1, f1, &tape1);
        }
        const xad::SparsityPattern p(n, n, triangle);
        const xad::SparseHessianPlan<AD> plan(p);
        severalRecordings += plan.getNumColours() > 4;
        xad::Tape<xad::FReal<double, 4>> tape;
        std::vector<AD> x(point.begin(), point.end());
        std::vector<double> values;
        xad::computeSparseHessian(x, f, plan, values, &tape);
        std::vector<double> expected;
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t k = p.getRowStart()[i]; k < p.getRowStart()[i + 1]; ++k)
                expected.push_back(dense[i][p.getColIndex()[k]]);
        EXPECT_THAT(values, Pointwise(DoubleNear(1e-12), expected)) << "trial " << trial;
    }
    EXPECT_GT(severalRecordings, 5);
}

TEST(SparseHessian, EmptyRowsAndProblems)
{
    // input 1 is unused, the pattern of input 2 holds its diagonal only
    typedef xad::AReal<xad::FReal<double>> AD;
    xad::Tape<xad::FReal<double>> tape;
    auto foo = [](std::vector<AD>& x) { return x[0] * x[0] * x[0] + x[2] * x[2]; };
    const xad::SparsityPattern p(3, 3, {{0, 0}, {2, 2}});
    std::vector<AD> x = {1.0, 2.0, 3.0};
    std::vector<double> values;
    xad::computeSparseHessian(x, foo, xad::SparseHessianPlan<AD>(p), values, &tape);
    EXPECT_THAT(values, ElementsAre(6.0, 2.0));

    std::vector<AD> none;
    int calls = 0;
    xad::computeSparseHessian(
        none,
        [&](std::vector<AD>&) -> AD
        {
            ++calls;
            return AD(0.0);
        },
        xad::SparseHessianPlan<AD>(xad::SparsityPattern()), values, &tape);
    EXPECT_TRUE(values.empty());
    EXPECT_EQ(0, calls);
}

TEST(SparseHessian, RejectsInvalidInput)
{
    typedef xad::AReal<xad::FReal<double>> AD;
    EXPECT_THROW(xad::SparseHessianPlan<AD>(xad::SparsityPattern(2, 3, {{0, 0}})), xad::OutOfRange);
    const xad::SparseHessianPlan<AD> plan(arrowPattern(4, true));
    std::vector<AD> x(3, 1.0);
    std::vector<double> values;
    xad::Tape<xad::FReal<double>> tape;
    EXPECT_THROW(xad::computeSparseHessian(x, arrow<AD>, plan, values, &tape), xad::OutOfRange);
    x.resize(4, 1.0);
    tape.deactivate();
    EXPECT_THROW(xad::computeSparseHessian(x, arrow<AD>, plan, values, &tape),
                 xad::NoTapeException);
}

TEST(SparseHessian, TemporaryTapeWithoutActiveTape)
{
    typedef xad::AReal<xad::FReal<double>> AD;
    const xad::SparsityPattern p = arrowPattern(7, true);
    const std::vector<double> point = arrowPoint(7);
    std::vector<AD> x(point.begin(), point.end());
    std::vector<double> values;
    xad::computeSparseHessian(x, arrow<AD>, xad::SparseHessianPlan<AD>(p), values);
    EXPECT_THAT(values, Pointwise(DoubleNear(1e-13), arrowReference(point, p)));
}

TEST(SparseHessian, FunctionMayChangeItsArguments)
{
    typedef xad::AReal<xad::FReal<double, 4>> AD;
    const xad::SparsityPattern p = arrowPattern(7, false);
    const std::vector<double> point = arrowPoint(7);
    const std::vector<double> expected = arrowReference(point, p);
    xad::Tape<xad::FReal<double, 4>> tape;
    std::vector<AD> x(point.begin(), point.end());
    std::vector<double> values;
    auto scramble = [](std::vector<AD>& v) -> AD
    {
        std::vector<AD> copy(v);
        std::swap(v[0], v[1]);
        v[2] = 7.0;
        return arrow(copy);
    };
    xad::computeSparseHessian(x, scramble, xad::SparseHessianPlan<AD>(p), values, &tape);
    EXPECT_THAT(values, Pointwise(DoubleNear(1e-13), expected));
}

TEST(SparseHessian, RegisteredInputsAreIndependent)
{
    // x holds the same registered variable twice; H of x0^2 x1 is ((2 x1, 2 x0), (2 x0, 0))
    typedef xad::AReal<xad::FReal<double>> AD;
    xad::Tape<xad::FReal<double>> tape;
    AD a = 1.5;
    tape.registerInput(a);
    std::vector<AD> x = {a, a};
    auto foo = [](std::vector<AD>& v) { return v[0] * v[0] * v[1]; };
    std::vector<double> values;
    xad::computeSparseHessian(
        x, foo, xad::SparseHessianPlan<AD>(xad::SparsityPattern(2, 2, {{0, 0}, {1, 0}, {1, 1}})),
        values, &tape);
    EXPECT_THAT(values, ElementsAre(3.0, 3.0, 0.0));
}

// With linear slots, a destroyed variable does not free its slot, so live-slot tracking never
// lets the tape rewind, and every call takes new slots.
#if !(defined(XAD_LINEAR_SLOTS) && defined(XAD_TAPE_TRACK_LIVE_SLOTS))
TEST(SparseHessian, RepeatedCallsReuseSlots)
{
    typedef xad::AReal<xad::FReal<double>> AD;
    const xad::SparseHessianPlan<AD> plan(arrowPattern(10, true));
    xad::Tape<xad::FReal<double>> tape;
    std::vector<AD> x(10, 0.5);
    std::vector<double> values;
    xad::computeSparseHessian(x, arrow<AD>, plan, values, &tape);
    const std::size_t memory = tape.getMemory();
    for (int r = 0; r < 200; ++r) xad::computeSparseHessian(x, arrow<AD>, plan, values, &tape);
    EXPECT_EQ(memory, tape.getMemory());
}

TEST(SparseHessian, RepeatedFailuresReuseSlots)
{
    typedef xad::AReal<xad::FReal<double>> AD;
    const xad::SparseHessianPlan<AD> plan(arrowPattern(10, true));
    xad::Tape<xad::FReal<double>> tape;
    std::vector<AD> x(10, 0.5);
    std::vector<double> values;
    auto fails = [](std::vector<AD>& v) -> AD
    {
        AD unused = v[0] * v[1];
        (void)unused;
        throw std::runtime_error("model failed");
    };
    xad::computeSparseHessian(x, arrow<AD>, plan, values, &tape);
    const std::size_t memory = tape.getMemory();
    for (int r = 0; r < 200; ++r)
        EXPECT_THROW(xad::computeSparseHessian(x, fails, plan, values, &tape), std::runtime_error);
    xad::computeSparseHessian(x, arrow<AD>, plan, values, &tape);
    EXPECT_EQ(memory, tape.getMemory());
}
#endif

TEST(SparseHessian, ConstantOrInputAsResult)
{
    // the Hessian is zero; the tangents already set in x are ignored
    typedef xad::AReal<xad::FReal<double, 4>> AD;
    const xad::SparseHessianPlan<AD> plan(arrowPattern(3, true));
    xad::Tape<xad::FReal<double, 4>> tape;
    std::vector<AD> x = {1.0, 2.0, 3.0};
    xad::detail::lane(derivative(value(x[0])), 0) = 5.0;
    std::vector<double> values(5, -1.0);
    xad::computeSparseHessian(x, [](std::vector<AD>&) { return AD(3.0); }, plan, values, &tape);
    EXPECT_THAT(values, Each(0.0));
    values.assign(5, -1.0);
    xad::computeSparseHessian(x, [](std::vector<AD>& v) { return v[1]; }, plan, values, &tape);
    EXPECT_THAT(values, Each(0.0));
}

TEST(SparseHessian, TapeIsReusableAfterAThrowingFunction)
{
    typedef xad::AReal<xad::FReal<double>> AD;
    const xad::SparsityPattern p = arrowPattern(5, true);
    const std::vector<double> point = arrowPoint(5);
    const std::vector<double> expected = arrowReference(point, p);
    const xad::SparseHessianPlan<AD> plan(p);
    xad::Tape<xad::FReal<double>> tape;
    std::vector<AD> x(point.begin(), point.end());
    std::vector<double> values;
    auto fails = [](std::vector<AD>& v) -> AD
    {
        AD unused = v[0] * v[1];
        (void)unused;
        throw std::runtime_error("model failed");
    };
    EXPECT_THROW(xad::computeSparseHessian(x, fails, plan, values, &tape), std::runtime_error);
    xad::computeSparseHessian(x, arrow<AD>, plan, values, &tape);
    EXPECT_THAT(values, Pointwise(DoubleNear(1e-13), expected));
}

#ifndef XAD_NO_THREADLOCAL
// without thread-local tapes, only one tape can be active at a time
TEST(SparseHessian, SharedPlanWithOneTapePerThread)
{
    typedef xad::AReal<xad::FReal<double, 4>> AD;
    const xad::SparsityPattern p = arrowPattern(12, true);
    const std::vector<double> point = arrowPoint(12);
    const std::vector<double> expected = arrowReference(point, p);
    const xad::SparseHessianPlan<AD> plan(p);
    std::atomic<int> failures(0);
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t)
        threads.emplace_back(
            [&]
            {
                xad::Tape<xad::FReal<double, 4>> tape;
                std::vector<AD> x(point.begin(), point.end());
                std::vector<double> values;
                for (int r = 0; r < 20; ++r)
                {
                    xad::computeSparseHessian(x, arrow<AD>, plan, values, &tape);
                    for (std::size_t e = 0; e < values.size(); ++e)
                        if (!(std::abs(values[e] - expected[e]) <= 1e-13))
                            ++failures;
                }
            });
    for (std::thread& t : threads) t.join();
    EXPECT_EQ(0, failures.load());
}
#endif
