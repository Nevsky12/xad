/*******************************************************************************

   Sparsity pattern of a matrix in compressed sparse row (CSR) form.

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

#include <XAD/Exceptions.hpp>

#include <algorithm>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace xad
{

// The positions of the structurally non-zero entries of a rows x cols matrix, row by row: the
// entries of row i are in the columns getColIndex()[getRowStart()[i] .. getRowStart()[i + 1]),
// in increasing order. Sparse derivative values are stored in this order.
class SparsityPattern
{
  public:
    SparsityPattern() : rows_(0), cols_(0), rowStart_(1, 0) {}

    // from (row, column) pairs in any order; repeated pairs count once
    SparsityPattern(std::size_t rows, std::size_t cols,
                    std::vector<std::pair<std::size_t, std::size_t>> entries)
        : rows_(rows), cols_(cols)
    {
        checkSize(rows, cols);
        std::sort(entries.begin(), entries.end());
        entries.erase(std::unique(entries.begin(), entries.end()), entries.end());
        rowStart_.assign(rows + 1, 0);
        colIndex_.reserve(entries.size());
        for (const auto& e : entries)
        {
            if (e.first >= rows || e.second >= cols)
                throw OutOfRange("SparsityPattern: entry outside the matrix");
            ++rowStart_[e.first + 1];
            colIndex_.push_back(e.second);
        }
        for (std::size_t i = 0; i < rows; ++i) rowStart_[i + 1] += rowStart_[i];
    }

    // from CSR arrays: rowStart holds rows + 1 offsets into colIndex, starting at 0, and the
    // columns of each row are strictly increasing
    static SparsityPattern fromCsr(std::size_t rows, std::size_t cols,
                                   std::vector<std::size_t> rowStart,
                                   std::vector<std::size_t> colIndex)
    {
        checkSize(rows, cols);
        if (rowStart.empty() || rowStart.size() != rows + 1 || rowStart.front() != 0 ||
            rowStart.back() != colIndex.size())
            throw OutOfRange(
                "SparsityPattern: rowStart must hold rows + 1 offsets from 0 to the "
                "number of entries");
        // all offsets first, so that the rows below stay within colIndex
        for (std::size_t i = 0; i < rows; ++i)
            if (rowStart[i] > rowStart[i + 1])
                throw OutOfRange("SparsityPattern: decreasing offset at row " + std::to_string(i));
        for (std::size_t i = 0; i < rows; ++i)
            for (std::size_t k = rowStart[i]; k < rowStart[i + 1]; ++k)
                if (colIndex[k] >= cols || (k > rowStart[i] && colIndex[k - 1] >= colIndex[k]))
                    throw OutOfRange(
                        "SparsityPattern: columns out of range or not increasing "
                        "in row " +
                        std::to_string(i));
        SparsityPattern p;
        p.rows_ = rows;
        p.cols_ = cols;
        p.rowStart_ = std::move(rowStart);
        p.colIndex_ = std::move(colIndex);
        return p;
    }

    std::size_t getRows() const { return rows_; }
    std::size_t getCols() const { return cols_; }
    std::size_t getNumNonZeros() const { return colIndex_.size(); }
    const std::vector<std::size_t>& getRowStart() const { return rowStart_; }
    const std::vector<std::size_t>& getColIndex() const { return colIndex_; }

    // the pattern of the transposed matrix
    SparsityPattern transpose() const
    {
        SparsityPattern t;
        t.rows_ = cols_;
        t.cols_ = rows_;
        t.rowStart_.assign(cols_ + 1, 0);
        t.colIndex_.resize(colIndex_.size());
        for (std::size_t j : colIndex_) ++t.rowStart_[j + 1];
        for (std::size_t j = 0; j < cols_; ++j) t.rowStart_[j + 1] += t.rowStart_[j];
        std::vector<std::size_t> next(t.rowStart_.begin(), t.rowStart_.end() - 1);
        for (std::size_t i = 0; i < rows_; ++i)
            for (std::size_t k = rowStart_[i]; k < rowStart_[i + 1]; ++k)
                t.colIndex_[next[colIndex_[k]]++] = i;
        return t;
    }

  private:
    // rows + 1 and cols + 1 offsets must be representable
    static void checkSize(std::size_t rows, std::size_t cols)
    {
        if (rows == (std::numeric_limits<std::size_t>::max)() ||
            cols == (std::numeric_limits<std::size_t>::max)())
            throw OutOfRange("SparsityPattern: too many rows or columns");
    }

    std::size_t rows_, cols_;
    std::vector<std::size_t> rowStart_, colIndex_;
};

}  // namespace xad
