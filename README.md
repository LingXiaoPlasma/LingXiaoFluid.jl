# LingXiaoFluid.jl

Hybrid Julia + C++ AMReX fluid and magnetohydrodynamics (MHD) solver built on [`AMReX.jl`](../AMReX.jl) and mirroring the architecture of [`LingXiaoPIC.jl`](../LingXiaoPIC.jl) and the C++ `FLX` / BATS-R-US algorithms.

## Key Features

- **Parametric Equation System**: Compile-time specialized equation traits (`ScalarEq`, `MhdEq`, `MhdHypEq`, `MhdPeEq`, `MhdHypPeEq`, `MhdAnisoPEq`, `MhdMultiSpeciesEq`, `MultiIonEq`, `FiveMomentEq`, `SixMomentEq`, `TenMomentEq`) in a single unified package with zero runtime dispatch.
- **Multi-Fluid Moment-Maxwell Solvers (`AbstractMomentMaxwellEq`)**:
  - `FiveMomentEq{NF}` / `FiveMomentPhysics`: Isotropic multi-fluid Euler coupled to hyperbolic GLM Maxwell equations with point-implicit Lorentz and displacement-current coupling.
  - `SixMomentEq{NF}` / `SixMomentPhysics`: Gyrotropic anisotropic pressure (`Ppar`, `P`) per fluid with CGL wave speeds, exact point-implicit EM coupling, and kinetic instability relaxation (firehose, mirror, ion-cyclotron), matching C++ `FLX` / BATS-R-US.
  - `TenMomentEq{NF}` / `TenMomentPhysics`: Full symmetric pressure tensor (`Pxx, Pxy, Pxz, Pyy, Pyz, Pzz`) per fluid with SPD-preserving HLL/Rusanov fluxes, exact 3D Rodrigues cyclotron tensor rotation, and local `k0` Hammett-Perkins / collisional isotropization closure, following Gkeyll.
- **High-Resolution Finite-Volume Numerics**: 4-point stencil TVD slope limiters (`FirstOrderLimiter`, `MinmodLimiter`, `McLimiter`, `Mc3Limiter`), Riemann solvers (`RusanovFlux`, `LindeFlux`, `SokolovFlux`, `HlldFlux`), Half-Step & SSP-RK2/3 explicit integrators, local time stepping, and First-Order Positivity Fix (`FOFC`).
- **Block-Structured AMR & Subcycling**: `FluidGrid` wrapping `AMReX.AmrCore` with status bitmasks (`Bit`) identical to `LingXiaoPIC.jl` for native MHD-PIC shared-grid coupling, coarse-fine flux replacement, and Berger-Oliger level subcycling (`YAFluxRegister`).
- **Magnetosphere, Multi-Fluid & Implicit Solvers**: Split dipole $\mathbf{B}_0$, inner body & ionosphere boundaries, Boris correction, Hall MHD & resistivity, semi-implicit and fully/part-implicit Newton-GMRES + Block-ILU via `Krylov.jl`.
- **I/O & Diagnostics**: AMReX plotfiles/checkpoints, BATS-R-US IDL `.out` files, conservation logs, virtual satellites, ground magnetometers, field-line tracing, and `TimerOutputs.jl` profiling.

## Running Tests

```bash
julia --project=LingXiaoFluid.jl -e 'using Pkg; Pkg.test()'
julia --project=LingXiaoFluid.jl -e 'using AMReX; run(`$(AMReX.AMReX_jll.MPICH_jll.mpiexec()) -n 2 $(Base.julia_cmd()) --project=LingXiaoFluid.jl LingXiaoFluid.jl/test/test_mpi.jl`)'
```
