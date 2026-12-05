# Sparse Jacobian and Hessian

## Overview

`XAD/SparseJacobian.hpp` computes the structurally non-zero entries of a sparse Jacobian matrix
with fewer sweeps than the dense [`computeJacobian`](jacobian.md), and `XAD/SparseHessian.hpp`
those of a sparse Hessian matrix with fewer recordings than the dense
[`computeHessian`](hessian.md). Neither header is included by `XAD/XAD.hpp`.

The user gives the sparsity pattern of the Jacobian. Rows (adjoint mode) or columns (forward
mode) that share no entry get the same colour, and all rows or columns of one colour are computed
together in one sweep. As they share no entry, each entry is read back directly from the result.
With an active type of `N` lanes, `N` colours are computed per sweep, so a Jacobian needs
`ceil(colours / N)` sweeps instead of one per output or input.

## Sparsity Pattern

`SparsityPattern` holds the positions of the non-zero entries of a matrix in compressed sparse
row (CSR) form. The entries of row `i` are in the columns
`getColIndex()[getRowStart()[i]]` to `getColIndex()[getRowStart()[i + 1] - 1]`, in increasing
order. Sparse Jacobian and Hessian values are stored in the same order.

```c++
// from (row, column) pairs, in any order; repeated pairs count once
SparsityPattern(std::size_t rows, std::size_t cols,
                std::vector<std::pair<std::size_t, std::size_t>> entries);

// from CSR arrays: rowStart has rows + 1 offsets from 0 to colIndex.size(),
// and the columns of each row are strictly increasing
static SparsityPattern fromCsr(std::size_t rows, std::size_t cols,
                               std::vector<std::size_t> rowStart,
                               std::vector<std::size_t> colIndex);
```

Invalid input throws [`OutOfRange`](exceptions.md). The accessors are `getRows()`, `getCols()`,
`getNumNonZeros()`, `getRowStart()` and `getColIndex()`; `transpose()` returns the pattern of
the transposed matrix.

## Plan

```c++
template <class AD>
class SparseJacobianPlan
{
  public:
    explicit SparseJacobianPlan(SparsityPattern pattern);
    const SparsityPattern& getPattern() const;
    unsigned getNumColours() const;
};
```

The plan colours the pattern once for the active type `AD`, which may be `AReal<T, N>`,
`ARealDirect<T, N>`, `FReal<T, N>` or `FRealDirect<T, N>`. Adjoint types colour the rows, forward
types colour the columns, with a greedy partial distance-2 colouring that visits rows in order of
decreasing number of entries (Gebremedhin, Manne and Pothen, "What Color Is Your Jacobian?",
SIAM Review 47(4), 2005, Algorithm 3.2). The main cost of building the plan is proportional to
the sum, over all entries, of the number of entries in their column, so a dense column makes it
quadratic in the number of rows. A plan holds no numerical state: it is reused for every evaluation
and can be shared between threads.

## Computing the Jacobian

In the signatures below, `AD` is `AReal<T, N>` or `ARealDirect<T, N>` in adjoint mode and
`FReal<T, N>` or `FRealDirect<T, N>` in forward mode. `T` may itself be an active type; the
values are then of type `T` and keep its derivatives.

### Adjoint Mode

```c++
template <class AD, class F>
void computeSparseJacobian(const std::vector<AD>& x, F&& foo,
                           const SparseJacobianPlan<AD>& plan,
                           std::vector<T>& values,
                           Tape<T, N>* tape = Tape<T, N>::getActive());
```

`foo` is called once as `std::vector<AD> foo(std::vector<AD>&)` on new variables with the
values of `x`, and recorded on the tape. The tape must be active, otherwise
[`NoTapeException`](exceptions.md) is thrown; if no tape is given and none is active, a
temporary one is used. The function may change its arguments. Then one adjoint sweep runs for
every `N` row colours. The tape's previous recording is discarded, so the driver must not be
called on a tape that is recording something else, for example inside a checkpoint callback. As
in [`computeJacobian`](jacobian.md), a checkpoint callback in `foo` is called once per sweep, so
with more than `N` row colours it must not consume the state it saved during the recording. The
slots of the evaluation, also of one that throws, are reused by the next call, except with
`XAD_LINEAR_SLOTS` and `XAD_TAPE_TRACK_LIVE_SLOTS` together: there a destroyed variable does
not free its slot, and the tape cannot tell when it may rewind.

### Forward Mode

```c++
template <class AD, class F>
void computeSparseJacobian(const std::vector<AD>& x, F&& foo,
                           const SparseJacobianPlan<AD>& plan,
                           std::vector<T>& values);
```

`foo` is evaluated once for every `N` column colours, on new variables with the values of `x`.
The derivatives already set in `x` are ignored. No tape is needed. A pattern without entries
needs no evaluation, so `foo` is not called.

In both modes, `values` is resized to `getNumNonZeros()` and receives the entries in the CSR
order of the pattern. The pattern must contain every entry that can be non-zero: a missing entry
gives wrong values for the entries it shares a sweep with, and this is not checked. Entries of
the pattern that are zero at `x` are returned as zero. A size mismatch between the pattern and
`x` or the outputs throws [`OutOfRange`](exceptions.md).

## Choosing the Mode and the Number of Lanes

- Compare `getNumColours()` of an adjoint and a forward plan for the same pattern (the adjoint
  plan of a pattern with a long dense column is expensive to build, see above). A dense column
  (an input that every output depends on, such as a shared parameter) forces all rows to have
  different colours, and a dense row forces all columns to have different colours.
- Forward mode records no tape, so a forward sweep usually costs less than an adjoint sweep with
  the same number of lanes. Prefer it unless it needs clearly more sweeps.
- The number of lanes `N` is fixed at compile time. Choosing `N` at least as large as the
  number of colours computes the Jacobian in one sweep, but each operation then works on `N`
  lanes, so a much larger `N` costs time. Adjoint types need the tape type `Tape<T, N>` in the
  XAD library: `N` = 1, 2 and 4 are compiled by default, other widths can be added with the
  CMake variable `XAD_EXTRA_MODES` (for example `adjoint:8:double`).
- In adjoint mode with `N > 1`, a partial derivative that is infinite or NaN at `x` in one row
  can make entries of other rows computed in the same sweep NaN, because each partial derivative
  multiplies all lanes of an adjoint (zero times infinity). With such functions, use `N = 1`
  or forward mode.

## Sparse Hessian

```c++
template <class AD>
class SparseHessianPlan
{
  public:
    explicit SparseHessianPlan(SparsityPattern pattern);
    const SparsityPattern& getPattern() const;
    unsigned getNumColours() const;
};

template <class AD, class F>
void computeSparseHessian(const std::vector<AD>& x, F&& foo,
                          const SparseHessianPlan<AD>& plan,
                          std::vector<T>& values,
                          typename AD::tape_type* tape = AD::tape_type::getActive());
```

`AD` is a forward-over-adjoint type with `K` tangent directions, `AReal<FReal<T, K>>` or
`ARealDirect<FRealDirect<T, K>>`, and `foo` is a scalar function
`AD foo(std::vector<AD>&)`.

The pattern is square, with one row per input. Its entries and their mirror images must hold
every off-diagonal entry of the Hessian that can be non-zero, so the lower triangle, as
asked by solvers such as Ipopt, is enough; values are returned only for the entries of the
pattern, in its CSR order. The plan colours the inputs with a greedy star colouring (a variant
of Gebremedhin, Manne and Pothen, SIAM Review 47(4), 2005, Algorithm 4.1): inputs that share an
entry get different colours, and no path of four inputs uses only two colours. Every entry can
then be read directly from the products of the Hessian with one seed vector per colour, and fewer
colours can be needed than for the columns of a general matrix: an arrowhead pattern (a diagonal
plus a dense last row and column) needs two, where a column colouring needs one per column. A
missing off-diagonal entry gives wrong values for other entries, and this is not checked.

`foo` is recorded once for every `K` colours, on new variables with the values of `x`
whose tangents are seeded with these colours, and one adjoint sweep runs per recording. The tape
is handled as in adjoint mode for Jacobians: it must be active, its previous recording is
discarded, and a temporary tape is used if none is given and none is active. A pattern without
entries needs no recording, so `foo` is not called. A pattern that is not square or does not
match `x` throws [`OutOfRange`](exceptions.md).

The tape type `Tape<FReal<T, K>>` must be in the XAD library: `K` = 1 and, for `double`,
`K` = 4 are compiled by default; other widths can be added with `XAD_EXTRA_MODES` (for example
`forward:8:adjoint:1`). For `ARealDirect<FRealDirect<T, K>>`, only `K` = 1 is compiled.

Only forward-over-adjoint types are supported: one recording gives a whole column `H s` for each
of the `K` seeds, whereas forward over forward gives one second directional derivative per
evaluation. As in adjoint mode for Jacobians, with `K > 1` a partial derivative that is infinite
or NaN at `x` can make entries of other colours computed in the same recording NaN.

## Example Use

```c++
// y = [x0 * x1, x1 + sin(x2)]
auto foo = [](std::vector<xad::FReal<double, 2>>& x) {
    return std::vector<xad::FReal<double, 2>>{x[0] * x[1], x[1] + sin(x[2])};
};
xad::SparsityPattern pattern(2, 3, {{0, 0}, {0, 1}, {1, 1}, {1, 2}});
xad::SparseJacobianPlan<xad::FReal<double, 2>> plan(pattern);  // 2 colours, 2 lanes: 1 sweep
std::vector<xad::FReal<double, 2>> x = {1.0, 2.0, 3.0};
std::vector<double> values;
xad::computeSparseJacobian(x, foo, plan, values);
// values = {dy0/dx0, dy0/dx1, dy1/dx1, dy1/dx2} = {2, 1, 1, cos(3)}
```

```c++
// f = x0^2 x1 + sin(x2), Hessian ((2 x1, 2 x0, 0), (2 x0, 0, 0), (0, 0, -sin(x2)))
typedef xad::AReal<xad::FReal<double, 4>> AD;
xad::Tape<xad::FReal<double, 4>> tape;
auto f = [](std::vector<AD>& x) { return x[0] * x[0] * x[1] + sin(x[2]); };
xad::SparsityPattern lower(3, 3, {{0, 0}, {1, 0}, {2, 2}});
xad::SparseHessianPlan<AD> plan(lower);  // 2 colours, 4 directions: 1 recording
std::vector<AD> x = {1.0, 2.0, 3.0};
std::vector<double> values;
xad::computeSparseHessian(x, f, plan, values);
// values = {4, 2, -sin(3)}
```

The sample `samples/SparseDerivatives` compares both Jacobian modes on the collocation defects
of an optimal control problem and computes the Hessian of its Lagrangian.
