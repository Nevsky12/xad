/*******************************************************************************

   Sparse Hessians by star colouring and forward-over-adjoint sweeps.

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
#include <XAD/SparseJacobian.hpp>
#include <XAD/XAD.hpp>

#include <algorithm>
#include <memory>
#include <vector>

namespace xad
{

namespace detail
{

// the forward-over-adjoint types of computeSparseHessian: K tangent directions inside an adjoint
// type with one lane
template <class AD>
struct SparseHessianMode;

template <class T, std::size_t K>
struct SparseHessianMode<AReal<FReal<T, K>, 1>>
{
    typedef T scalar_type;
    static const std::size_t width = K;
};

template <class T, std::size_t K>
struct SparseHessianMode<ARealDirect<FRealDirect<T, K>, 1>>
{
    typedef T scalar_type;
    static const std::size_t width = K;
};

struct SparseHessianPlanAccess;

}  // namespace detail

// The star colouring of a Hessian sparsity pattern for the active type AD, computed once and
// reused for every evaluation. The pattern is square; its entries and their mirror images must
// hold every off-diagonal non-zero of the Hessian, so the lower or the upper triangle is enough.
// Each recording gives the columns H S of up to K colours, for K tangent directions in AD. A call
// of computeSparseHessian takes ceil(getNumColours() / K) recordings. The plan holds no numerical
// state and can be shared between threads.
template <class AD>
class SparseHessianPlan
{
  public:
    explicit SparseHessianPlan(SparsityPattern pattern)
        : pattern_(std::move(pattern)), colouring_(pattern_)
    {
    }

    const SparsityPattern& getPattern() const { return pattern_; }
    unsigned getNumColours() const { return colouring_.numColours; }

  private:
    friend struct detail::SparseHessianPlanAccess;

    SparsityPattern pattern_;
    detail::StarColouring colouring_;
};

namespace detail
{

// the parts of a plan that only the driver uses
struct SparseHessianPlanAccess
{
    template <class AD>
    static const StarColouring& colouring(const SparseHessianPlan<AD>& p)
    {
        return p.colouring_;
    }
};

}  // namespace detail

// Records the scalar function foo once per K colours, on new variables with the values of x whose
// tangents are seeded with the colours of the recording, and runs one adjoint sweep per
// recording. The values of the entries of plan.getPattern() are written to values in CSR order.
// The tape must be active; if none is given and none is active, a temporary tape is used. Its
// previous recording is discarded. With no colours, foo is not called.
template <class AD, class F>
void computeSparseHessian(const std::vector<AD>& x, F&& foo, const SparseHessianPlan<AD>& plan,
                          std::vector<typename detail::SparseHessianMode<AD>::scalar_type>& values,
                          typename AD::tape_type* tape = AD::tape_type::getActive())
{
    typedef typename AD::tape_type tape_type;
    typedef typename detail::SparseHessianMode<AD>::scalar_type T;
    const unsigned K = unsigned(detail::SparseHessianMode<AD>::width);
    const SparsityPattern& p = plan.getPattern();
    if (x.size() != p.getRows())
        throw OutOfRange("computeSparseHessian: the pattern does not match the inputs");
    std::unique_ptr<tape_type> own;
    if (!tape)
    {
        own.reset(new tape_type());
        tape = own.get();
    }
    if (!tape->isActive())
        throw NoTapeException("computeSparseHessian: the tape is not active");

    tape->newRecording();
    // the slots of each recording are reused by the next one, also after an exception
    const auto start = tape->getPosition();
    // every entry is read from one colour, so every value is written
    values.resize(p.getNumNonZeros());
    const detail::StarColouring& c = detail::SparseHessianPlanAccess::colouring(plan);
    for (unsigned first = 0; first < c.numColours; first += K)
    {
        const unsigned last = (std::min)(c.numColours, first + K);
        try
        {
            // fresh variables, as copies of registered variables may share their slots; only the
            // values of x are copied, as the tangents are the seeds
            std::vector<AD> v(x.size());
            for (std::size_t j = 0; j < x.size(); ++j) value(value(v[j])) = value(value(x[j]));
            for (unsigned g = first; g < last; ++g)
                for (std::size_t q = c.groupStart[g]; q < c.groupStart[g + 1]; ++q)
                    detail::lane(derivative(value(v[c.members[q]])), g - first) = T(1);
            tape->registerInputs(v);
            // the adjoint sweep stops here, as the registration statements would clear the
            // adjoints
            const auto inputsEnd = tape->getPosition();
            // foo may swap or assign its arguments: read the adjoints by input slot
            std::vector<typename tape_type::slot_type> input(v.size());
            for (std::size_t j = 0; j < v.size(); ++j) input[j] = v[j].getSlot();
            AD y = foo(v);
            tape->registerOutput(y);
            value(derivative(y)) = T(1);
            tape->computeAdjointsTo(inputsEnd);
            for (unsigned g = first; g < last; ++g)
                for (std::size_t q = c.readStart[g]; q < c.readStart[g + 1]; ++q)
                    values[c.readEntry[q]] =
                        detail::lane(derivative(tape->derivative(input[c.readRow[q]])), g - first);
            tape->clearDerivatives();
        }
        catch (...)
        {
            // the active variables of the recording are destroyed by now
            tape->clearDerivatives();
            tape->resetTo(start);
            throw;
        }
        tape->resetTo(start);
    }
}

}  // namespace xad
