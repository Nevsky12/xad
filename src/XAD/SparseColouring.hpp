/*******************************************************************************

   Greedy colouring of the rows of a sparsity pattern, used by the sparse
   Jacobian drivers to compute several rows or columns in one sweep.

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

#include <XAD/SparsityPattern.hpp>

#include <algorithm>
#include <limits>
#include <vector>

namespace xad
{
namespace detail
{

// colour of a row without entries
const unsigned NO_COLOUR = (std::numeric_limits<unsigned>::max)();

// Greedy partial distance-2 colouring of the rows of p: rows that share a column get different
// colours, so the rows of one colour can be computed together in one adjoint sweep. To colour the
// columns (forward mode), pass the transposed pattern. Rows are visited in order of decreasing
// number of entries, the largest-first order (Gebremedhin, Manne, Pothen, "What Color Is Your
// Jacobian?", SIAM Review 47(4), 2005, Algorithm 3.2 and Sec. 11.1). Rows without entries get
// NO_COLOUR.
// Cost: the sum over all entries of the length of their column, which is quadratic in the
// length of a dense column.
inline std::vector<unsigned> colourRows(const SparsityPattern& p, unsigned& numColours)
{
    const SparsityPattern t = p.transpose();
    const std::vector<std::size_t>& start = p.getRowStart();
    std::vector<std::size_t> order;
    for (std::size_t i = 0; i < p.getRows(); ++i)
        if (start[i + 1] != start[i])
            order.push_back(i);
    // ties in index order
    std::sort(order.begin(), order.end(),
              [&](std::size_t a, std::size_t b)
              {
                  const std::size_t la = start[a + 1] - start[a], lb = start[b + 1] - start[b];
                  return la != lb ? la > lb : a < b;
              });

    std::vector<unsigned> colour(p.getRows(), NO_COLOUR);
    // forbiddenBy[c] == i + 1: colour c is used by a row sharing a column with row i
    std::vector<std::size_t> forbiddenBy;
    for (std::size_t i : order)
    {
        for (std::size_t k = start[i]; k != start[i + 1]; ++k)
        {
            const std::size_t j = p.getColIndex()[k];
            for (std::size_t m = t.getRowStart()[j]; m != t.getRowStart()[j + 1]; ++m)
                if (colour[t.getColIndex()[m]] != NO_COLOUR)
                    forbiddenBy[colour[t.getColIndex()[m]]] = i + 1;
        }
        unsigned c = 0;
        while (c < forbiddenBy.size() && forbiddenBy[c] == i + 1) ++c;
        if (c == forbiddenBy.size())
            forbiddenBy.push_back(0);
        colour[i] = c;
    }
    numColours = unsigned(forbiddenBy.size());
    return colour;
}

// The rows of a pattern grouped by colour: the rows of colour c are
// members[groupStart[c] .. groupStart[c + 1]), in increasing order.
struct Colouring
{
    unsigned numColours;
    std::vector<unsigned> colour;  // per row, NO_COLOUR for a row without entries
    std::vector<std::size_t> groupStart, members;

    explicit Colouring(const SparsityPattern& p) : numColours(0), colour(colourRows(p, numColours))
    {
        groupStart.assign(std::size_t(numColours) + 1, 0);
        for (unsigned c : colour)
            if (c != NO_COLOUR)
                ++groupStart[std::size_t(c) + 1];
        for (std::size_t c = 0; c < numColours; ++c) groupStart[c + 1] += groupStart[c];
        members.resize(groupStart.back());
        std::vector<std::size_t> next(groupStart.begin(), groupStart.end() - 1);
        for (std::size_t i = 0; i < colour.size(); ++i)
            if (colour[i] != NO_COLOUR)
                members[next[colour[i]]++] = i;
    }
};

}  // namespace detail
}  // namespace xad
