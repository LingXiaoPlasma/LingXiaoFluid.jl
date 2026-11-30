# Numerics, Constrained Transport & AMR

## Reconstruction & Flux Schemes

- `LIMITER_FIRST_ORDER`, `LIMITER_MINMOD`, `LIMITER_MC`, `LIMITER_MC3`, `LIMITER_WENO3` require `n_ghost >= 2`.
- `LIMITER_WENOZ5` (5th-order Borges WENO-Z) and `LIMITER_PPM` (Colella–Woodward piecewise parabolic)
  require `n_ghost >= 3`.
- Flux solvers: `RusanovFlux`, `LindeFlux`, `SokolovFlux`, and `HlldFlux`.

## AMR Error Tagging

`AmrConfig` supports multiple simultaneous tagging criteria:

- `grad_vars` / `grad_var` against `grad_threshold`
- Current density `curl_b_threshold` (`|∇ × B| >= curl_b_threshold`)
- Löhner normalized second-difference curvature indicator (`lohner_vars`, `lohner_threshold`, `lohner_eps`)
- Custom `tag_fn(lev, tags, state_mf, grid)` callbacks alongside static `BoxShape`, `SphereShape`, and `ShellShape` regions.

## Staggered Constrained Transport (`use_ct = true`)

Enabling `SolverConfig(use_ct = true)` maintains face-centered divergence-free magnetic fields:

- Tóth (2000) / Balsara–Spicer edge-centered electric fields `E` from adjacent face fluxes (including Hall/resistive terms).
- Exact `StageInfo`-matched Faraday updates $\partial \mathbf{B}_f / \partial t = -\nabla \times \mathbf{E}$.
- Coarse–fine edge flux correction via AMReX `EdgeFluxRegister` during subcycling (`use_subcycling = true`),
  and divergence-free prolongation via AMReX `FaceDivFree` during dynamic `regrid!`.
- Diagnostics: `init_ct_from_potential!`, `compute_ct_divb`, and `compute_ct_divb_all`.
