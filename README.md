<img align="right" src="docs/src/assets/logo.svg" alt="LingXiaoPlasma logo" width="110">

# LingXiaoFluid.jl

Hybrid Julia + C++ AMReX fluid and magnetohydrodynamics (MHD) solver (**灵鸮 / 凌霄**, *Língxiāo*) built on [`AMReX.jl`](https://github.com/henry2004y/AMReX.jl) and mirroring the architecture of [`LingXiaoPIC.jl`](https://github.com/LingXiaoPlasma/LingXiaoPIC.jl) and the C++ `FLX` / BATS-R-US algorithms.

## Key Features

- **Parametric Equation System**: Compile-time specialized equation traits (`ScalarEq`, `MhdEq`, `MhdHypEq`, `MhdPeEq`, `MhdHypPeEq`, `MhdAnisoPEq`, `MhdMultiSpeciesEq`, `MultiIonEq`, `FiveMomentEq`, `SixMomentEq`, `TenMomentEq`) in a single unified package with zero runtime dispatch.
- **Multi-Fluid Moment-Maxwell Solvers (`AbstractMomentMaxwellEq`)**:
  - `FiveMomentEq{NF}` / `FiveMomentPhysics`: Isotropic multi-fluid Euler coupled to hyperbolic GLM Maxwell equations with point-implicit Lorentz and displacement-current coupling.
  - `SixMomentEq{NF}` / `SixMomentPhysics`: Gyrotropic anisotropic pressure (`Ppar`, `P`) per fluid with CGL wave speeds, exact point-implicit EM coupling, and kinetic instability relaxation (firehose, mirror, ion-cyclotron), matching C++ `FLX` / BATS-R-US.
  - `TenMomentEq{NF}` / `TenMomentPhysics`: Full symmetric pressure tensor (`Pxx, Pxy, Pxz, Pyy, Pyz, Pzz`) per fluid with SPD-preserving HLL/Rusanov fluxes, exact 3D Rodrigues cyclotron tensor rotation, and local `k0` Hammett-Perkins / collisional isotropization closure, following Gkeyll.
- **High-Resolution Finite-Volume Numerics**: 4-point stencil TVD slope limiters (`FirstOrderLimiter`, `MinmodLimiter`, `McLimiter`, `Mc3Limiter`), Riemann solvers (`RusanovFlux`, `LindeFlux`, `SokolovFlux`, `HlldFlux`), Half-Step & SSP-RK2/3 explicit integrators, local time stepping, and First-Order Positivity Fix (`FOFC`).
- **Block-Structured AMR & Subcycling**: `FluidGrid` wrapping `AMReX.AmrCore` with status bitmasks (`Bit`) identical to `LingXiaoPIC.jl` for native MHD-PIC shared-grid coupling, coarse-fine flux replacement, and Berger-Oliger level subcycling (`YAFluxRegister`).
- **Magnetosphere, Multi-Fluid & Implicit Solvers**: Split dipole $\mathbf{B}_0$ (`AbstractMagneticField`, including `LineDipole2D`), separate inner `body_state` & ionosphere boundaries, Boris correction, Hall MHD & resistivity, semi-implicit and fully/part-implicit Newton-GMRES + Block-ILU via `Krylov.jl`.
- **2D Scaled Magnetosphere Benchmarks**: `examples/scaled_magnetosphere_{mhd,multiion,five_six_moment,tenmoment}.jl` mirror `LingXiaoPIC.jl`'s scaled 2D magnetosphere benchmarks and snapshot format across Ideal/Hall MHD, Multi-Ion MHD, and 5-/6-/10-moment Maxwell equations.
- **I/O & Diagnostics**: AMReX plotfiles/checkpoints, BATS-R-US IDL `.out` files, conservation logs, virtual satellites, ground magnetometers, field-line tracing, and `TimerOutputs.jl` profiling.

## Running Tests

```bash
julia --project=LingXiaoFluid.jl -e 'using Pkg; Pkg.test()'
julia --project=LingXiaoFluid.jl -e 'using AMReX; mpi = getfield(AMReX.jlamrex_jll, Symbol(AMReX.jlamrex_jll.MPIPreferences.binary)); run(`$(mpi.mpiexec()) -n 2 env -u LD_LIBRARY_PATH $(Base.julia_cmd()) --project=LingXiaoFluid.jl LingXiaoFluid.jl/test/test_mpi.jl`)'
```

## NVIDIA GPU Support

`LingXiaoFluid.jl` supports NVIDIA GPUs via `LingXiaoFluidKAExt` (weak dependencies `KernelAbstractions`, `Adapt`, and `Atomix`). `AMReX.jl` automatically uses the prebuilt CUDA 13.2 `jlamrex_jll` binary on supported Linux NVIDIA GPUs, or a custom local `libjlamrex` shared library configured via `AMReX.set_jlamrex_lib!`:

1. Optional: if using a custom local `libjlamrex` build instead of the prebuilt `jlamrex_jll` CUDA artifact, configure it once in an isolated environment (writes `LocalPreferences.toml`):
   ```julia
   using AMReX
   AMReX.set_jlamrex_lib!("/path/to/libjlamrex.so") # restart Julia afterwards
   ```
2. Load `CUDA`, `KernelAbstractions`, `Adapt`, and `Atomix` alongside `LingXiaoFluid`, and disallow scalar GPU indexing:
   ```julia
   using CUDA, KernelAbstractions, Adapt, Atomix, AMReX, LingXiaoFluid
   CUDA.allowscalar(false)
   ```
3. Use `max_grid_size = 64` in `GridConfig` for best RTX-class GPU occupancy and amortized per-level batched launches.
4. Run the GPU and CPU-parity verification suite (`test/test_gpu_backend.jl`) from your CUDA-enabled project environment:
   ```bash
   julia --project=/path/to/gpu_env LingXiaoFluid.jl/test/test_gpu_backend.jl
   ```
