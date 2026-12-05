/*******************************************************************************

   Greedy colourings of sparsity patterns, used by the sparse Jacobian and
   Hessian drivers to compute several rows or columns in one sweep.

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

#include <XAD/Exceptions.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_map>
#include <utility>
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

// Groups the indices i with key[i] != NO_COLOUR by key: group g is
// members[start[g] .. start[g + 1]), in increasing order of i.
inline void groupByColour(const std::vector<unsigned>& key, unsigned numColours,
                          std::vector<std::size_t>& start, std::vector<std::size_t>& members)
{
    start.assign(std::size_t(numColours) + 1, 0);
    for (unsigned c : key)
        if (c != NO_COLOUR)
            ++start[std::size_t(c) + 1];
    for (std::size_t c = 0; c < numColours; ++c) start[c + 1] += start[c];
    members.resize(start.back());
    std::vector<std::size_t> next(start.begin(), start.end() - 1);
    for (std::size_t i = 0; i < key.size(); ++i)
        if (key[i] != NO_COLOUR)
            members[next[key[i]]++] = i;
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
        groupByColour(colour, numColours, groupStart, members);
    }
};

// the key of vertex x and colour c < n in the neighbour colour counts, without overflow where
// std::size_t has 32 bits
inline unsigned long long starKey(std::size_t x, unsigned c, std::size_t n)
{
    return static_cast<unsigned long long>(x) * n + c;
}

// Greedy star colouring of the graph g, given by the sorted neighbour lists of a symmetric
// pattern without diagonal, a variant of the algorithm of Gebremedhin, Manne, Pothen (SIAM Review
// 47(4), 2005, Sec. 4.3.1, Algorithm 4.1) that forbids colours only through coloured vertices:
// neighbours get different colours, and no path on four vertices uses only two colours, so every
// two colours span a set of stars. The vertices with hasEntry are visited in order of decreasing
// degree, except that those of degree above the square root of the sum of degrees come last; the
// others get NO_COLOUR. Visiting the dense vertices last keeps the searches of the other vertices
// out of their long neighbour lists, and can give fewer colours. On return,
// seen[starKey(x, c, n)] is the number of neighbours of x with colour c, counted up to 2.
// Cost: the sum over all edges of the degrees of their coloured end points.
inline std::vector<unsigned> colourStar(const SparsityPattern& g, const std::vector<bool>& hasEntry,
                                        unsigned& numColours,
                                        std::unordered_map<unsigned long long, unsigned char>& seen)
{
    const std::size_t n = g.getRows();
    const std::vector<std::size_t>& start = g.getRowStart();
    const std::vector<std::size_t>& adj = g.getColIndex();
    std::vector<std::size_t> order;
    for (std::size_t v = 0; v < n; ++v)
        if (hasEntry[v])
            order.push_back(v);
    // degrees up to sqrt(nnz) first, then decreasing degree, ties in index order
    const double dense = std::sqrt(double(adj.size()));
    std::sort(order.begin(), order.end(),
              [&](std::size_t a, std::size_t b)
              {
                  const std::size_t da = start[a + 1] - start[a], db = start[b + 1] - start[b];
                  const bool denseA = double(da) > dense, denseB = double(db) > dense;
                  if (denseA != denseB)
                      return denseB;
                  return da != db ? da > db : a < b;
              });

    auto count = [&](std::size_t x, unsigned c) -> int
    {
        const auto it = seen.find(starKey(x, c, n));
        return it == seen.end() ? 0 : int(it->second);
    };
    std::vector<unsigned> colour(n, NO_COLOUR);
    // forbiddenBy[c] == v + 1: colour c is not allowed for vertex v
    std::vector<std::size_t> forbiddenBy;
    for (std::size_t v : order)
    {
        auto forbid = [&](unsigned c) { forbiddenBy[c] = v + 1; };
        for (std::size_t e = start[v]; e != start[v + 1]; ++e)
        {
            const std::size_t w = adj[e];
            if (colour[w] == NO_COLOUR)
                continue;
            forbid(colour[w]);
            // path v - w - x - y coloured (c(x), c(w), c(x), c(w)), if v took the colour of x
            // and x has another neighbour y of the colour of w
            for (std::size_t f = start[w]; f != start[w + 1]; ++f)
            {
                const std::size_t x = adj[f];
                if (x != v && colour[x] != NO_COLOUR && count(x, colour[w]) >= 2)
                    forbid(colour[x]);
            }
        }
        // path a - v - x - y coloured (q, c(y), q, c(y)), if v took the colour of y and has two
        // neighbours a and x of the same colour q
        for (std::size_t e = start[v]; e != start[v + 1]; ++e)
        {
            const std::size_t x = adj[e];
            if (colour[x] == NO_COLOUR || count(v, colour[x]) < 2)
                continue;
            for (std::size_t f = start[x]; f != start[x + 1]; ++f)
                if (adj[f] != v && colour[adj[f]] != NO_COLOUR)
                    forbid(colour[adj[f]]);
        }
        unsigned c = 0;
        while (c < forbiddenBy.size() && forbiddenBy[c] == v + 1) ++c;
        if (c == forbiddenBy.size())
            forbiddenBy.push_back(0);
        colour[v] = c;
        for (std::size_t e = start[v]; e != start[v + 1]; ++e)
        {
            unsigned char& k = seen[starKey(adj[e], c, n)];
            if (k < 2)
                ++k;
        }
    }
    numColours = unsigned(forbiddenBy.size());
    return colour;
}

// The star colouring of a square pattern p, whose entries and their mirror images give the
// structure of a symmetric matrix H, and where each entry of p is read from the products H S
// with one seed column per colour. Colour c seeds the vertices
// members[groupStart[c] .. groupStart[c + 1]); its product gives the entries readEntry[q] (CSR
// positions in p) in the rows readRow[q], for q in [readStart[c], readStart[c + 1]).
struct StarColouring
{
    unsigned numColours;
    std::vector<unsigned> colour;  // per vertex, NO_COLOUR for one without entries
    std::vector<std::size_t> groupStart, members, readStart, readEntry, readRow;

    explicit StarColouring(const SparsityPattern& p) : numColours(0)
    {
        const std::size_t n = p.getRows();
        if (p.getCols() != n)
            throw OutOfRange("StarColouring: the pattern must be square");
        std::vector<std::pair<std::size_t, std::size_t>> edges;
        std::vector<bool> hasEntry(n, false);
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t k = p.getRowStart()[i]; k < p.getRowStart()[i + 1]; ++k)
            {
                const std::size_t j = p.getColIndex()[k];
                hasEntry[i] = hasEntry[j] = true;
                if (i != j)
                {
                    edges.emplace_back(i, j);
                    edges.emplace_back(j, i);
                }
            }
        std::unordered_map<unsigned long long, unsigned char> seen;
        colour = colourStar(SparsityPattern(n, n, std::move(edges)), hasEntry, numColours, seen);
        groupByColour(colour, numColours, groupStart, members);

        // Entry (i, j), i != j, lies in a star of the colours c(i) and c(j). If i is the only
        // neighbour of j with colour c(i), then (H S)(j, c(i)) = H(j, i); otherwise j is the only
        // neighbour of i with colour c(j), and (H S)(i, c(j)) = H(i, j). On the diagonal,
        // (H S)(i, c(i)) = H(i, i), as neighbours have different colours.
        std::vector<unsigned> source(p.getNumNonZeros());
        std::vector<std::size_t> row(p.getNumNonZeros());
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t k = p.getRowStart()[i]; k < p.getRowStart()[i + 1]; ++k)
            {
                const std::size_t j = p.getColIndex()[k];
                const bool fromJ = i != j && seen[starKey(j, colour[i], n)] == 1;
                row[k] = fromJ ? j : i;
                source[k] = fromJ ? colour[i] : colour[j];
            }
        groupByColour(source, numColours, readStart, readEntry);
        readRow.resize(readEntry.size());
        for (std::size_t q = 0; q < readEntry.size(); ++q) readRow[q] = row[readEntry[q]];
    }
};

}  // namespace detail
}  // namespace xad
