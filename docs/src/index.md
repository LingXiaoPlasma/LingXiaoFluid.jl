# LingXiaoFluid.jl

`LingXiaoFluid.jl` (**灵鸮 / 凌霄**, *Língxiāo*) is a block-structured AMR multi-fluid and magnetohydrodynamics (MHD) solver
built on `AMReX.jl` and the shared `LingXiaoPlasma` ecosystem (`LingXiaoBase.jl`,
`MagnetostaticsCore.jl`, `IonosphereElectrodynamics.jl`, `Exosphere.jl`, `LingXiaoIO.jl`).

## Capabilities

- **Equations**: Single-fluid ideal/GLM/electron-pressure/anisotropic/multi-species MHD (`MhdEq`,
  `MhdHypEq`, `MhdPeEq`, `MhdHypPeEq`, `MhdAnisoPEq`, `MhdMultiSpeciesEq`), `MultiIonEq`,
  `FiveMomentEq`, `SixMomentEq`, `TenMomentEq`, and `ScalarEq`.
- **Spatial & Temporal Schemes**: MUSCL (`Minmod`, `MC`, `MC3`), `Weno3Limiter`, `WenoZ5Limiter`,
  and Colella–Woodward `PpmLimiter` coupled with `RusanovFlux`, `LindeFlux`, `SokolovFlux`, and
  `HlldFlux`; explicit half-step and SSP-RK2/RK3 stepping with optional Berger–Oliger
  subcycling and `use_ct = true` Constrained Transport (`EdgeFluxRegister` + `FaceDivFree`).
- **Extended & Implicit Physics**: Explicit Hall MHD (`use_hall = true`), `UniformResistivity`,
  `SpitzerResistivity`, and `AnomalousResistivity`, semi-implicit diffusion (`:gmres` or
  multi-level AMReX `:mlmg`), and Newton-Krylov implicit / part-implicit integration with
  `BILU(0)` preconditioning and variable-step `BDF2`.
