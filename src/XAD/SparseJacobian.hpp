/*******************************************************************************

   Sparse Jacobian drivers: rows or columns that share no entry are computed
   together in one compressed sweep, and the entries are read back directly.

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

#pragma once

#include <XAD/SparseColouring.hpp>
#include <XAD/SparsityPattern.hpp>
#include <XAD/XAD.hpp>

#include <algorithm>
#include <memory>
#include <type_traits>
#include <vector>

namespace xad
{
namespace detail
{

// the mode of an active type: adjoint (reverse) or tangent (forward), and its number of lanes
template <class AD>
struct SparseMode;

template <class T, std::size_t N>
struct SparseMode<AReal<T, N>>
{
    typedef T scalar_type;
    typedef Tape<T, N> tape_type;
    static const std::size_t width = N;
    static const bool reverse = true;
};

template <class T, std::size_t N>
struct SparseMode<ARealDirect<T, N>> : SparseMode<AReal<T, N>>
{
};

template <class T, std::size_t N>
struct SparseMode<FReal<T, N>>
{
    typedef T scalar_type;
    static const std::size_t width = N;
    static const bool reverse = false;
};

template <class T, std::size_t N>
struct SparseMode<FRealDirect<T, N>> : SparseMode<FReal<T, N>>
{
};

// lane k of a derivative, which is T with one lane and Vec<T, N> with N lanes
template <class T>
T& lane(T& d, std::size_t)
{
    return d;
}

template <class T, std::size_t N>
T& lane(Vec<T, N>& d, std::size_t k)
{
    return d[k];
}

// for each entry of the transposed pattern t of p, its position in the CSR order of p
inline std::vector<std::size_t> transposedEntries(const SparsityPattern& p,
                                                  const SparsityPattern& t)
{
    std::vector<std::size_t> entry(p.getNumNonZeros());
    std::vector<std::size_t> next(t.getRowStart().begin(), t.getRowStart().end() - 1);
    for (std::size_t i = 0; i < p.getRows(); ++i)
        for (std::size_t k = p.getRowStart()[i]; k < p.getRowStart()[i + 1]; ++k)
            entry[next[p.getColIndex()[k]]++] = k;
    return entry;
}

// fresh active variables with the values of x: copies of registered variables may share their
// slots, and nested values keep their derivatives
template <class AD>
std::vector<AD> freshInputs(const std::vector<AD>& x)
{
    std::vector<AD> v(x.size());
    for (std::size_t j = 0; j < x.size(); ++j) value(v[j]) = value(x[j]);
    return v;
}

struct SparseJacobianPlanAccess;

}  // namespace detail

// The colouring of a Jacobian sparsity pattern for the active type AD, computed once and reused
// for every evaluation. Adjoint types colour the rows: each adjoint sweep gives up to N rows.
// Tangent types colour the columns: each evaluation gives up to N columns. A call of
// computeSparseJacobian takes ceil(getNumColours() / N) sweeps or evaluations. The plan holds no
// numerical state and can be shared between threads.
template <class AD>
class SparseJacobianPlan
{
    typedef detail::SparseMode<AD> mode;

  public:
    explicit SparseJacobianPlan(SparsityPattern pattern)
        : pattern_(std::move(pattern)),
          columns_(mode::reverse ? SparsityPattern() : pattern_.transpose()),
          colouring_(mode::reverse ? pattern_ : columns_),
          columnEntry_(mode::reverse ? std::vector<std::size_t>()
                                     : detail::transposedEntries(pattern_, columns_))
    {
    }

    const SparsityPattern& getPattern() const { return pattern_; }
    unsigned getNumColours() const { return colouring_.numColours; }

  private:
    friend struct detail::SparseJacobianPlanAccess;

    SparsityPattern pattern_;
    SparsityPattern columns_;  // tangent types: the transposed pattern
    detail::Colouring colouring_;
    std::vector<std::size_t> columnEntry_;  // tangent types: CSR entry per entry of columns_
};

namespace detail
{

// the parts of a plan that only the drivers use
struct SparseJacobianPlanAccess
{
    template <class AD>
    static const Colouring& colouring(const SparseJacobianPlan<AD>& p)
    {
        return p.colouring_;
    }
    template <class AD>
    static const SparsityPattern& columns(const SparseJacobianPlan<AD>& p)
    {
        return p.columns_;
    }
    template <class AD>
    static const std::vector<std::size_t>& columnEntry(const SparseJacobianPlan<AD>& p)
    {
        return p.columnEntry_;
    }
};

}  // namespace detail

// Adjoint mode: records foo once on fresh inputs with the values of x and runs one adjoint sweep
// per N row colours. The values of the entries of plan.getPattern() are written to values in CSR
// order. The tape must be active; if none is given and none is active, a temporary tape is used.
// Its previous recording is discarded. Every output must depend only on the inputs of its row in
// the pattern, otherwise the values are wrong.
template <class AD, class F>
typename std::enable_if<detail::SparseMode<AD>::reverse>::type computeSparseJacobian(
    const std::vector<AD>& x, F&& foo, const SparseJacobianPlan<AD>& plan,
    std::vector<typename detail::SparseMode<AD>::scalar_type>& values,
    typename detail::SparseMode<AD>::tape_type* tape =
        detail::SparseMode<AD>::tape_type::getActive())
{
    typedef typename detail::SparseMode<AD>::tape_type tape_type;
    typedef typename detail::SparseMode<AD>::scalar_type T;
    const unsigned N = unsigned(detail::SparseMode<AD>::width);
    const SparsityPattern& p = plan.getPattern();
    if (x.size() != p.getCols())
        throw OutOfRange("computeSparseJacobian: the pattern's columns do not match the inputs");
    std::unique_ptr<tape_type> own;
    if (!tape)
    {
        own.reset(new tape_type());
        tape = own.get();
    }
    if (!tape->isActive())
        throw NoTapeException("computeSparseJacobian: the tape is not active");

    tape->newRecording();
    // the slots of this evaluation are reused by the next one, also after an exception
    const auto start = tape->getPosition();
    try
    {
        std::vector<AD> v = detail::freshInputs(x);
        tape->registerInputs(v);
        // the adjoint sweeps stop here, as the registration statements would clear the adjoints
        const auto inputsEnd = tape->getPosition();
        // foo may swap or assign its arguments: read the adjoints by input slot
        std::vector<typename tape_type::slot_type> input(v.size());
        for (std::size_t j = 0; j < v.size(); ++j) input[j] = v[j].getSlot();
        std::vector<AD> y = foo(v);
        if (y.size() != p.getRows())
            throw OutOfRange("computeSparseJacobian: the pattern's rows do not match the outputs");
        tape->registerOutputs(y);

        // every row with entries has a colour, so every value is written
        values.resize(p.getNumNonZeros());
        const detail::Colouring& c = detail::SparseJacobianPlanAccess::colouring(plan);
        for (unsigned first = 0; first < c.numColours; first += N)
        {
            const unsigned last = (std::min)(c.numColours, first + N);
            tape->clearDerivatives();
            for (unsigned g = first; g < last; ++g)
                for (std::size_t q = c.groupStart[g]; q < c.groupStart[g + 1]; ++q)
                    detail::lane(derivative(y[c.members[q]]), g - first) = T(1);
            tape->computeAdjointsTo(inputsEnd);
            for (unsigned g = first; g < last; ++g)
                for (std::size_t q = c.groupStart[g]; q < c.groupStart[g + 1]; ++q)
                {
                    const std::size_t i = c.members[q];
                    for (std::size_t e = p.getRowStart()[i]; e < p.getRowStart()[i + 1]; ++e)
                        values[e] =
                            detail::lane(tape->derivative(input[p.getColIndex()[e]]), g - first);
                }
        }
        tape->clearDerivatives();
    }
    catch (...)
    {
        // the active variables of the evaluation are destroyed by now
        tape->clearDerivatives();
        tape->resetTo(start);
        throw;
    }
    tape->resetTo(start);
}

// Tangent mode: evaluates foo once per N column colours on fresh inputs with the values of x,
// without a tape; the derivatives of x are ignored. With no colours, foo is not evaluated. The
// values of the entries of plan.getPattern() are written to values in CSR order.
template <class AD, class F>
typename std::enable_if<!detail::SparseMode<AD>::reverse>::type computeSparseJacobian(
    const std::vector<AD>& x, F&& foo, const SparseJacobianPlan<AD>& plan,
    std::vector<typename detail::SparseMode<AD>::scalar_type>& values)
{
    typedef typename detail::SparseMode<AD>::scalar_type T;
    const unsigned N = unsigned(detail::SparseMode<AD>::width);
    const SparsityPattern& p = plan.getPattern();
    if (x.size() != p.getCols())
        throw OutOfRange("computeSparseJacobian: the pattern's columns do not match the inputs");
    std::vector<AD> v = detail::freshInputs(x);

    // every column with entries has a colour, so every value is written
    values.resize(p.getNumNonZeros());
    const detail::Colouring& c = detail::SparseJacobianPlanAccess::colouring(plan);
    const SparsityPattern& columns = detail::SparseJacobianPlanAccess::columns(plan);
    const std::vector<std::size_t>& entry = detail::SparseJacobianPlanAccess::columnEntry(plan);
    for (unsigned first = 0; first < c.numColours; first += N)
    {
        const unsigned last = (std::min)(c.numColours, first + N);
        // fresh inputs for each evaluation, as foo may change them; the last one may use v
        std::vector<AD> copy;
        std::vector<AD>& args = last == c.numColours ? v : (copy = v);
        for (unsigned g = first; g < last; ++g)
            for (std::size_t q = c.groupStart[g]; q < c.groupStart[g + 1]; ++q)
                detail::lane(derivative(args[c.members[q]]), g - first) = T(1);
        std::vector<AD> y = foo(args);
        if (y.size() != p.getRows())
            throw OutOfRange("computeSparseJacobian: the pattern's rows do not match the outputs");
        for (unsigned g = first; g < last; ++g)
            for (std::size_t q = c.groupStart[g]; q < c.groupStart[g + 1]; ++q)
            {
                const std::size_t j = c.members[q];
                for (std::size_t e = columns.getRowStart()[j]; e < columns.getRowStart()[j + 1];
                     ++e)
                    values[entry[e]] =
                        detail::lane(derivative(y[columns.getColIndex()[e]]), g - first);
            }
    }
}

}  // namespace xad
