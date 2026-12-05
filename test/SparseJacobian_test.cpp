/*******************************************************************************

   Tests for the sparsity pattern, the row colouring and the sparse Jacobian
   drivers.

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

#include <XAD/Jacobian.hpp>
#include <XAD/SparseJacobian.hpp>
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

// y_i = x_{i-1} x_i + sin(x_{i+1}) + p x_i^2 for i < n - 1, with p = x_{n-1} shared by all rows
template <class T>
std::vector<T> chain(std::vector<T>& x)
{
    using std::sin;
    const std::size_t m = x.size() - 1;
    std::vector<T> y(m);
    for (std::size_t i = 0; i < m; ++i)
    {
        T left = i > 0 ? x[i - 1] : T(0.0);
        y[i] = left * x[i] + sin(x[i + 1]) + x[m] * x[i] * x[i];
    }
    return y;
}

xad::SparsityPattern chainPattern(std::size_t n)
{
    std::vector<std::pair<std::size_t, std::size_t>> entries;
    for (std::size_t i = 0; i + 1 < n; ++i)
    {
        if (i > 0)
            entries.emplace_back(i, i - 1);
        entries.emplace_back(i, i);
        entries.emplace_back(i, i + 1);
        entries.emplace_back(i, n - 1);
    }
    return xad::SparsityPattern(n - 1, n, entries);
}

// numbers of inputs of chain in the tests
const std::size_t SIZES[] = {2, 3, 7, 20};

std::vector<double> chainPoint(std::size_t n)
{
    std::vector<double> x(n);
    for (std::size_t j = 0; j < n; ++j) x[j] = 0.3 + 0.1 * std::sin(1.7 * double(j));
    return x;
}

// the entries of the pattern, from the dense Jacobian of chain in adjoint mode
std::vector<double> chainReference(const std::vector<double>& point, const xad::SparsityPattern& p)
{
    typedef xad::AReal<double> AD;
    xad::Tape<double> tape;
    std::vector<AD> x(point.begin(), point.end());
    std::function<std::vector<AD>(std::vector<AD>&)> f = chain<AD>;
    std::vector<std::vector<double>> dense = xad::computeJacobian(x, f, &tape);
    std::vector<double> values;
    for (std::size_t i = 0; i < p.getRows(); ++i)
        for (std::size_t k = p.getRowStart()[i]; k < p.getRowStart()[i + 1]; ++k)
            values.push_back(dense[i][p.getColIndex()[k]]);
    return values;
}

template <class AD>
void checkReverse()
{
    typedef typename xad::detail::SparseMode<AD>::tape_type tape_type;
    for (std::size_t n : SIZES)
    {
        const xad::SparsityPattern p = chainPattern(n);
        const std::vector<double> point = chainPoint(n);
        const std::vector<double> expected = chainReference(point, p);
        const xad::SparseJacobianPlan<AD> plan(p);
        tape_type tape;
        std::vector<AD> x(point.begin(), point.end());
        std::vector<double> values;
        for (int repeat = 0; repeat < 2; ++repeat)
        {
            xad::computeSparseJacobian(x, chain<AD>, plan, values, &tape);
            EXPECT_THAT(values, Pointwise(DoubleNear(1e-14), expected)) << "n = " << n;
        }
    }
}

template <class AD>
void checkForward()
{
    for (std::size_t n : SIZES)
    {
        const xad::SparsityPattern p = chainPattern(n);
        const std::vector<double> point = chainPoint(n);
        const std::vector<double> expected = chainReference(point, p);
        const xad::SparseJacobianPlan<AD> plan(p);
        std::vector<AD> x(point.begin(), point.end());
        // incoming derivatives are ignored
        for (AD& q : x) xad::detail::lane(derivative(q), 0) = 0.5;
        std::vector<double> values;
        xad::computeSparseJacobian(x, chain<AD>, plan, values);
        EXPECT_THAT(values, Pointwise(DoubleNear(1e-14), expected)) << "n = " << n;
    }
}

// greedy colouring by a direct search for the smallest free colour
std::vector<unsigned> referenceColours(const xad::SparsityPattern& p)
{
    std::vector<std::size_t> order;
    for (std::size_t i = 0; i < p.getRows(); ++i)
        if (p.getRowStart()[i] != p.getRowStart()[i + 1])
            order.push_back(i);
    std::sort(order.begin(), order.end(),
              [&](std::size_t a, std::size_t b)
              {
                  const std::size_t la = p.getRowStart()[a + 1] - p.getRowStart()[a];
                  const std::size_t lb = p.getRowStart()[b + 1] - p.getRowStart()[b];
                  return la != lb ? la > lb : a < b;
              });
    std::vector<unsigned> colour(p.getRows(), xad::detail::NO_COLOUR);
    for (std::size_t i : order)
    {
        unsigned c = 0;
        for (bool clash = true; clash; c += clash)
        {
            clash = false;
            for (std::size_t r = 0; r < p.getRows() && !clash; ++r)
            {
                if (colour[r] != c)
                    continue;
                for (std::size_t k = p.getRowStart()[i]; k < p.getRowStart()[i + 1]; ++k)
                    for (std::size_t q = p.getRowStart()[r]; q < p.getRowStart()[r + 1]; ++q)
                        clash = clash || p.getColIndex()[k] == p.getColIndex()[q];
            }
        }
        colour[i] = c;
    }
    return colour;
}

// swaps and overwrites its arguments; y = (x0 x1, x1 + x2)
struct Scramble
{
    template <class T>
    std::vector<T> operator()(std::vector<T>& x) const
    {
        std::swap(x[0], x[2]);
        std::vector<T> y = {x[2] * x[1], x[1] + x[0]};
        x[1] = 0.0;
        return y;
    }
};

template <class AD>
void checkScrambled(const xad::SparsityPattern& p, const std::vector<double>& expected,
                    typename xad::detail::SparseMode<AD>::tape_type* tape)
{
    std::vector<AD> x = {2.0, 3.0, 4.0};
    std::vector<double> values;
    xad::computeSparseJacobian(x, Scramble(), xad::SparseJacobianPlan<AD>(p), values, tape);
    EXPECT_THAT(values, Pointwise(DoubleEq(), expected));
}

}  // namespace

TEST(SparseJacobian, PatternFromPairsIsSortedWithoutRepeats)
{
    xad::SparsityPattern p(3, 4, {{2, 3}, {0, 1}, {2, 0}, {0, 1}});
    EXPECT_EQ(3u, p.getRows());
    EXPECT_EQ(4u, p.getCols());
    EXPECT_EQ(3u, p.getNumNonZeros());
    EXPECT_THAT(p.getRowStart(), ElementsAre(0, 1, 1, 3));
    EXPECT_THAT(p.getColIndex(), ElementsAre(1, 0, 3));

    xad::SparsityPattern t = p.transpose();
    EXPECT_EQ(4u, t.getRows());
    EXPECT_EQ(3u, t.getCols());
    EXPECT_THAT(t.getRowStart(), ElementsAre(0, 1, 2, 2, 3));
    EXPECT_THAT(t.getColIndex(), ElementsAre(2, 0, 2));
    EXPECT_EQ(p.getRowStart(), t.transpose().getRowStart());
    EXPECT_EQ(p.getColIndex(), t.transpose().getColIndex());

    xad::SparsityPattern empty;
    EXPECT_EQ(0u, empty.getRows());
    EXPECT_THAT(empty.getRowStart(), ElementsAre(0));
}

TEST(SparseJacobian, PatternRejectsInvalidInput)
{
    typedef xad::SparsityPattern P;
    EXPECT_THROW(P(2, 2, {{2, 0}}), xad::OutOfRange);
    EXPECT_THROW(P(2, 2, {{0, 2}}), xad::OutOfRange);
    EXPECT_THROW(P::fromCsr(2, 2, {0, 1}, {0}), xad::OutOfRange);        // too few offsets
    EXPECT_THROW(P::fromCsr(2, 2, {1, 1, 1}, {0}), xad::OutOfRange);     // not from 0
    EXPECT_THROW(P::fromCsr(2, 2, {0, 2, 1}, {0}), xad::OutOfRange);     // not to nnz
    EXPECT_THROW(P::fromCsr(2, 2, {0, 2, 1}, {0, 1}), xad::OutOfRange);  // decreasing
    EXPECT_THROW(P::fromCsr(1, 2, {0, 1}, {2}), xad::OutOfRange);        // column out of range
    EXPECT_THROW(P::fromCsr(1, 2, {0, 2}, {1, 0}), xad::OutOfRange);     // unsorted
    EXPECT_THROW(P::fromCsr(1, 2, {0, 2}, {0, 0}), xad::OutOfRange);     // repeated
    EXPECT_THROW(P::fromCsr(std::size_t(-1), 2, {}, {}), xad::OutOfRange);
    EXPECT_NO_THROW(P::fromCsr(2, 2, {0, 0, 2}, {0, 1}));
}

TEST(SparseJacobian, RowColouringMatchesReferenceGreedy)
{
    std::mt19937 rng(1729);
    for (int trial = 0; trial < 200; ++trial)
    {
        const std::size_t m = 1 + rng() % 30, n = 1 + rng() % 30;
        std::vector<std::pair<std::size_t, std::size_t>> entries;
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t j = 0; j < n; ++j)
                if (rng() % 7 == 0 || (trial % 3 == 0 && j == 0))
                    entries.emplace_back(i, j);
        const xad::SparsityPattern p(m, n, entries);
        for (const xad::SparsityPattern& q : {p, p.transpose()})
        {
            const xad::detail::Colouring c(q);
            EXPECT_EQ(referenceColours(q), c.colour);
            // rows sharing a column have different colours
            const xad::SparsityPattern t = q.transpose();
            for (std::size_t j = 0; j < t.getRows(); ++j)
                for (std::size_t a = t.getRowStart()[j]; a < t.getRowStart()[j + 1]; ++a)
                    for (std::size_t b = a + 1; b < t.getRowStart()[j + 1]; ++b)
                        EXPECT_NE(c.colour[t.getColIndex()[a]], c.colour[t.getColIndex()[b]]);
            for (unsigned g = 0; g < c.numColours; ++g)
                for (std::size_t k = c.groupStart[g]; k < c.groupStart[g + 1]; ++k)
                    EXPECT_EQ(g, c.colour[c.members[k]]);
        }
    }
}

TEST(SparseJacobian, ReverseMatchesDense)
{
    checkReverse<xad::AReal<double>>();
    checkReverse<xad::AReal<double, 2>>();
    checkReverse<xad::AReal<double, 4>>();
    checkReverse<xad::ARealDirect<double, 4>>();
}

TEST(SparseJacobian, ForwardMatchesDense)
{
    checkForward<xad::FReal<double>>();
    checkForward<xad::FReal<double, 4>>();
    checkForward<xad::FRealDirect<double, 4>>();
}

TEST(SparseJacobian, ColourCounts)
{
    // the shared parameter column makes all rows clash; columns need 3 colours plus one for it
    const xad::SparsityPattern p = chainPattern(20);
    EXPECT_EQ(19u, xad::SparseJacobianPlan<xad::AReal<double>>(p).getNumColours());
    EXPECT_EQ(4u, xad::SparseJacobianPlan<xad::FReal<double>>(p).getNumColours());
}

TEST(SparseJacobian, FunctionMayChangeItsArguments)
{
    // with one lane, both modes need two sweeps; with two lanes, one
    const xad::SparsityPattern p(2, 3, {{0, 0}, {0, 1}, {1, 1}, {1, 2}});
    const std::vector<double> expected = {3.0, 2.0, 1.0, 1.0};
    std::vector<double> values;
    {
        xad::Tape<double> tape;
        checkScrambled<xad::AReal<double>>(p, expected, &tape);
    }
    {
        xad::Tape<double, 2> tape;
        checkScrambled<xad::AReal<double, 2>>(p, expected, &tape);
    }
    std::vector<xad::FReal<double>> x1 = {2.0, 3.0, 4.0};
    xad::computeSparseJacobian(x1, Scramble(), xad::SparseJacobianPlan<xad::FReal<double>>(p),
                               values);
    EXPECT_THAT(values, Pointwise(DoubleEq(), expected));
    std::vector<xad::FReal<double, 2>> x2 = {2.0, 3.0, 4.0};
    xad::computeSparseJacobian(x2, Scramble(), xad::SparseJacobianPlan<xad::FReal<double, 2>>(p),
                               values);
    EXPECT_THAT(values, Pointwise(DoubleEq(), expected));
}

TEST(SparseJacobian, EmptyRowsColumnsAndProblems)
{
    typedef xad::AReal<double> AD;
    xad::Tape<double> tape;
    // output 1 is constant and input 1 is unused
    auto foo = [](std::vector<AD>& x) { return std::vector<AD>{2.0 * x[0], AD(5.0), x[2]}; };
    const xad::SparsityPattern p(3, 3, {{0, 0}, {2, 2}});
    std::vector<AD> x = {1.0, 2.0, 3.0};
    std::vector<double> values;
    xad::computeSparseJacobian(x, foo, xad::SparseJacobianPlan<AD>(p), values, &tape);
    EXPECT_THAT(values, ElementsAre(2.0, 1.0));

    typedef xad::FReal<double> FD;
    auto bar = [](std::vector<FD>& v) { return std::vector<FD>{2.0 * v[0], FD(5.0), v[2]}; };
    std::vector<FD> xf = {1.0, 2.0, 3.0};
    xad::computeSparseJacobian(xf, bar, xad::SparseJacobianPlan<FD>(p), values);
    EXPECT_THAT(values, ElementsAre(2.0, 1.0));

    std::vector<AD> none;
    xad::computeSparseJacobian(
        none, [](std::vector<AD>&) { return std::vector<AD>(); },
        xad::SparseJacobianPlan<AD>(xad::SparsityPattern()), values, &tape);
    EXPECT_TRUE(values.empty());
}

TEST(SparseJacobian, RejectsMismatchedSizesAndInactiveTape)
{
    typedef xad::AReal<double> AD;
    const xad::SparseJacobianPlan<AD> plan(chainPattern(4));
    std::vector<double> values;
    std::vector<AD> x(4, 0.5), wrong(3, 0.5);
    {
        xad::Tape<double> tape;
        EXPECT_THROW(xad::computeSparseJacobian(wrong, chain<AD>, plan, values, &tape),
                     xad::OutOfRange);
        auto tooMany = [](std::vector<AD>& v) { return v; };
        EXPECT_THROW(xad::computeSparseJacobian(x, tooMany, plan, values, &tape), xad::OutOfRange);
    }
    xad::Tape<double> inactive(false);
    EXPECT_THROW(xad::computeSparseJacobian(x, chain<AD>, plan, values, &inactive), xad::Exception);

    typedef xad::FReal<double> FD;
    std::vector<FD> xf(3, 0.5);
    EXPECT_THROW(xad::computeSparseJacobian(xf, chain<FD>,
                                            xad::SparseJacobianPlan<FD>(chainPattern(4)), values),
                 xad::OutOfRange);
}

TEST(SparseJacobian, TemporaryTapeWithoutActiveTape)
{
    typedef xad::AReal<double> AD;
    const xad::SparsityPattern p = chainPattern(5);
    const std::vector<double> point = chainPoint(5);
    const std::vector<double> expected = chainReference(point, p);
    ASSERT_EQ(nullptr, xad::Tape<double>::getActive());
    std::vector<AD> x(point.begin(), point.end());
    std::vector<double> values;
    xad::computeSparseJacobian(x, chain<AD>, xad::SparseJacobianPlan<AD>(p), values);
    EXPECT_THAT(values, Pointwise(DoubleNear(1e-14), expected));
}

// With linear slots, a destroyed variable does not free its slot, so live-slot tracking never
// lets the tape rewind, and every call takes new slots.
#if !(defined(XAD_LINEAR_SLOTS) && defined(XAD_TAPE_TRACK_LIVE_SLOTS))
TEST(SparseJacobian, RepeatedCallsReuseSlots)
{
    typedef xad::AReal<double> AD;
    const xad::SparseJacobianPlan<AD> plan(chainPattern(10));
    xad::Tape<double> tape;
    std::vector<AD> x(10, 0.5);
    std::vector<double> values;
    xad::computeSparseJacobian(x, chain<AD>, plan, values, &tape);
    const std::size_t memory = tape.getMemory();
    for (int r = 0; r < 200; ++r) xad::computeSparseJacobian(x, chain<AD>, plan, values, &tape);
    EXPECT_EQ(memory, tape.getMemory());
}

TEST(SparseJacobian, RepeatedFailuresReuseSlots)
{
    typedef xad::AReal<double> AD;
    const xad::SparseJacobianPlan<AD> plan(chainPattern(10));
    xad::Tape<double> tape;
    std::vector<AD> x(10, 0.5);
    std::vector<double> values;
    auto fails = [](std::vector<AD>& v) -> std::vector<AD>
    {
        AD unused = v[0] * v[1];
        (void)unused;
        throw std::runtime_error("model failed");
    };
    xad::computeSparseJacobian(x, chain<AD>, plan, values, &tape);
    const std::size_t memory = tape.getMemory();
    for (int r = 0; r < 200; ++r)
        EXPECT_THROW(xad::computeSparseJacobian(x, fails, plan, values, &tape), std::runtime_error);
    xad::computeSparseJacobian(x, chain<AD>, plan, values, &tape);
    EXPECT_EQ(memory, tape.getMemory());
}
#endif

#ifndef XAD_NO_THREADLOCAL
// without thread-local tapes, only one tape can be active at a time
TEST(SparseJacobian, SharedPlanWithOneTapePerThread)
{
    typedef xad::AReal<double, 4> AD;
    const xad::SparsityPattern p = chainPattern(12);
    const std::vector<double> point = chainPoint(12);
    const std::vector<double> expected = chainReference(point, p);
    const xad::SparseJacobianPlan<AD> plan(p);
    std::atomic<int> failures(0);
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t)
        threads.emplace_back(
            [&]
            {
                xad::Tape<double, 4> tape;
                std::vector<AD> x(point.begin(), point.end());
                std::vector<double> values;
                for (int r = 0; r < 20; ++r)
                {
                    xad::computeSparseJacobian(x, chain<AD>, plan, values, &tape);
                    for (std::size_t e = 0; e < values.size(); ++e)
                        if (!(std::abs(values[e] - expected[e]) <= 1e-14))
                            ++failures;
                }
            });
    for (std::thread& t : threads) t.join();
    EXPECT_EQ(0, failures.load());
}
#endif

// y = (x0, x0, 2 x1): with some slot options, the first two outputs share the slot of x0
template <class AD>
std::vector<AD> copies(std::vector<AD>& v)
{
    return std::vector<AD>{v[0], v[0], 2.0 * v[1]};
}

template <class AD>
std::vector<double> jacobianOfCopies()
{
    std::vector<AD> x = {1.5, 2.5};
    std::vector<double> values;
    xad::computeSparseJacobian(
        x, copies<AD>,
        xad::SparseJacobianPlan<AD>(xad::SparsityPattern(3, 2, {{0, 0}, {1, 0}, {2, 1}})), values);
    return values;
}

TEST(SparseJacobian, OutputsMayBeCopiesOfInputs)
{
    EXPECT_THAT(jacobianOfCopies<xad::AReal<double>>(), ElementsAre(1.0, 1.0, 2.0));
    EXPECT_THAT((jacobianOfCopies<xad::AReal<double, 4>>()), ElementsAre(1.0, 1.0, 2.0));
    EXPECT_THAT((jacobianOfCopies<xad::FReal<double, 2>>()), ElementsAre(1.0, 1.0, 2.0));
}

TEST(SparseJacobian, RegisteredInputsAreIndependent)
{
    // x holds the same registered variable twice
    typedef xad::AReal<double> AD;
    xad::Tape<double> tape;
    AD a = 1.5;
    tape.registerInput(a);
    std::vector<AD> x = {a, a};
    auto foo = [](std::vector<AD>& v) { return std::vector<AD>{v[0] + 2.0 * v[1]}; };
    std::vector<double> values;
    xad::computeSparseJacobian(
        x, foo, xad::SparseJacobianPlan<AD>(xad::SparsityPattern(1, 2, {{0, 0}, {0, 1}})), values,
        &tape);
    EXPECT_THAT(values, ElementsAre(1.0, 2.0));
}

TEST(SparseJacobian, NestedTypeKeepsInnerDerivatives)
{
    // J = (x1, x0); its derivative in the direction (1, 0) is (0, 1)
    typedef xad::AReal<xad::FReal<double>> AD;
    xad::Tape<xad::FReal<double>> tape;
    std::vector<AD> x = {2.0, 3.0};
    derivative(value(x[0])) = 1.0;
    auto foo = [](std::vector<AD>& v) { return std::vector<AD>{v[0] * v[1]}; };
    std::vector<xad::FReal<double>> values;
    xad::computeSparseJacobian(
        x, foo, xad::SparseJacobianPlan<AD>(xad::SparsityPattern(1, 2, {{0, 0}, {0, 1}})), values,
        &tape);
    ASSERT_EQ(2u, values.size());
    EXPECT_DOUBLE_EQ(3.0, value(values[0]));
    EXPECT_DOUBLE_EQ(2.0, value(values[1]));
    EXPECT_DOUBLE_EQ(0.0, derivative(values[0]));
    EXPECT_DOUBLE_EQ(1.0, derivative(values[1]));
}

TEST(SparseJacobian, TapeIsReusableAfterAThrowingFunction)
{
    typedef xad::AReal<double> AD;
    const xad::SparsityPattern p = chainPattern(5);
    const std::vector<double> point = chainPoint(5);
    const std::vector<double> expected = chainReference(point, p);
    const xad::SparseJacobianPlan<AD> plan(p);
    xad::Tape<double> tape;
    std::vector<AD> x(point.begin(), point.end());
    std::vector<double> values;
    auto fails = [](std::vector<AD>& v) -> std::vector<AD>
    {
        AD unused = v[0] * v[1];
        (void)unused;
        throw std::runtime_error("model failed");
    };
    EXPECT_THROW(xad::computeSparseJacobian(x, fails, plan, values, &tape), std::runtime_error);
    xad::computeSparseJacobian(x, chain<AD>, plan, values, &tape);
    EXPECT_THAT(values, Pointwise(DoubleNear(1e-14), expected));
}
