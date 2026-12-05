# SparseDerivatives

Computes the sparse Jacobian of the collocation defects of a damped pendulum with the sparse
Jacobian drivers (`XAD/SparseJacobian.hpp`), once in adjoint mode and once in forward mode, and
the sparse Hessian of the Lagrangian with the sparse Hessian driver (`XAD/SparseHessian.hpp`).
All entries are checked against the dense matrices from `computeJacobian` and
`computeHessian`. The sample
[SparseJacobian](../SparseJacobian) shows the same colouring idea done by hand for a tridiagonal
Jacobian.

The states `theta_k`, `omega_k` at the nodes `k = 0..K` and the damping coefficient `c` are
the inputs. For each of the `K` intervals of length `h`, the trapezoidal rule gives two defects,
which a trajectory optimiser drives to zero:

    theta_{k+1} - theta_k - h/2 (omega_k + omega_{k+1})
    omega_{k+1} - omega_k - h/2 (f_k + f_{k+1}),   f = -sin(theta) - c omega

Each defect depends only on the four states of its interval, and the second one also on `c`.
The sparsity pattern is written down by hand from these dependencies.

## How it works

A `SparseJacobianPlan` colours the pattern once. Rows or columns of the same colour share no
entry, so they can be computed together in one sweep and their entries read back directly:

- In adjoint mode (`AReal<double, 4>`), the plan colours the rows, and each adjoint sweep gives the
  rows of up to 4 colours. Here the column of `c` is shared by all `omega` defects, so these 100
  rows all need different colours: 25 sweeps.
- In forward mode (`FReal<double, 8>`), the plan colours the columns, and each evaluation gives the
  columns of up to 8 colours. The states of nodes `k` and `k + 2` never meet in a defect, so 5
  colours are enough: one evaluation.

Which mode needs fewer colours depends on the pattern, so it is worth comparing
`getNumColours()` of both plans.

An optimiser such as Ipopt also needs the Hessian of the Lagrangian `sum_i w_i d_i(x)` in its
lower triangle. Only the sine terms and the products `c omega` have second derivatives, so the
pattern holds the diagonal entries of the angles and the entries `(c, omega_k)`. A
`SparseHessianPlan` star-colours this pattern: the angles are coupled to nothing and the omegas
only through `c`, so two colours are enough, and `AReal<FReal<double, 4>>` computes the whole
Hessian in one recording instead of one per input.

## Build and run

    cmake -S . -B build
    cmake --build build --target SparseDerivatives
    build/samples/SparseDerivatives/SparseDerivatives

or, from the build directory, `ctest -R SparseDerivatives`. The sample returns a non-zero exit
code if the sparse and dense entries differ by more than 1e-12 (relative).

## Expected output

The colour and sweep counts are deterministic; the error values can differ slightly between
platforms:

    Jacobian: 200 x 203, 900 non-zero entries
    rows (adjoint): 100 colours, 25 sweeps, max relative error 0 (OK)
    columns (forward): 5 colours, 1 sweep, max relative error 1.73472e-18 (OK)
    Hessian of the Lagrangian: 203 x 203, 202 non-zero entries in the lower triangle
    Hessian (forward over adjoint): 2 colours, 1 recording, max relative error 0 (OK)
