# Semi-Implicit & Implicit Time Integration

## Semi-Implicit Resistivity (`advance_semi_implicit_resistivity!`)

Solves variable-coefficient magnetic diffusion

$$(I - \theta \Delta t \nabla \cdot (\eta \nabla)) \Delta \mathbf{B}_1 = \Delta t \nabla \cdot (\eta \nabla \mathbf{B}_1)$$

followed by local Ohmic heating $\Delta P += (\gamma - 1) \Delta t \, \eta |\nabla \times \mathbf{B}_1|^2$.
Select the backend via `SolverConfig(semi_impl_solver = ...)`:

- `:gmres` (default): matrix-free `Krylov.gmres` with variable-coefficient Jacobi preconditioning and MPI reductions via `MPIDistVector`. Load `using Krylov` to activate the `LingXiaoFluidKrylovExt` extension (not required for `:mlmg`).
- `:mlmg`: multi-level composite AMReX `MLABecLaplacian` + `MLMG` solver across the entire AMR hierarchy.

The solve runs after a synchronized step, so it cannot be combined with `use_subcycling` on a refined grid.
It updates only the cell-centered field, so it cannot be combined with `use_ct` either.

## Implicit Newton-Krylov (`advance_implicit!`)

Requires `using Krylov` to load `LingXiaoFluidKrylovExt`. Cannot be combined with `use_semi_implicit`
or `use_ct`, because the implicit step advances neither the split resistivity nor the face-centered field.

- **Block-ILU(0) (`use_bilu = true`)**: per-FAB structured 7-point block ILU(0) preconditioner assembled
  from first-order Rusanov flux Jacobians with full conservative-to-pressure transformation.
- **Variable-step BDF2 (`use_bdf2 = true`)**: 2nd-order backward differentiation after the BDF1 startup step;
  history resets cleanly on `init_state!` and `regrid!`.
- **Part-Implicit (`use_part_implicit = true`)**: solves implicitly only on stiff cells exceeding local
  CFL or selected by `implicit_fn(x, y, z)`, while advancing remaining cells explicitly.
