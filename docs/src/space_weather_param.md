# Space Weather Couplings & `PARAM.in`

## Planetary Environment & Diagnostics

- **Split Intrinsic Field**: supports `MagnetostaticsCore` field models (e.g. `Dipole`, `LineDipole2D`) and shifted dipole fields across `MhdPhysics`, `MultiIonPhysics`, `FiveMomentPhysics`, `SixMomentPhysics`, and `TenMomentPhysics`, with separate inner `body_state` enforcement.
- **2D Scaled Magnetosphere Examples**: `examples/scaled_magnetosphere_mhd.jl`, `examples/scaled_magnetosphere_multiion.jl`, `examples/scaled_magnetosphere_five_six_moment.jl`, and `examples/scaled_magnetosphere_tenmoment.jl` reproduce the `LingXiaoPIC.jl` scaled 2D global magnetosphere geometry and snapshot schema across the full fluid equation hierarchy.
- **Ionosphere & Exosphere**: couples to `IonosphereElectrodynamics.jl` (`FluidIonosphereCoupler`,
  `extract_fac!`, `update_ionosphere!`) and `Exosphere.jl` (`FluidExosphereSource`, `apply_exosphere_sources!`)
  via optional package extensions (`using IonosphereElectrodynamics`, `using Exosphere`).
- **Solar Wind & Post-Processing**: `read_solar_wind_file` (`T [K]` default, `temp_is_pressure = true` option),
  `sample_point`, `compute_ground_mag`, `trace_field_line`, AMReX plotfiles/checkpoints, and `LingXiaoIO.jl` `.out` writers.

## `PARAM.in` Configuration

`read_param_in(filename)` returns a `ParamConfig` supporting BATS-R-US / C++ FLX command blocks:

- Grid & BCs: `#GRID`, `#GRIDBLOCKALL`, `#BODY`, `#OUTERBOUNDARY`
- Numerics & AMR: `#SCHEME`, `#TIMESTEPPING`, `#TIMEACCURATE`, `#SUBCYCLING`, `#POSITIVITYFIX`,
  `#CONSTRAINEDTRANSPORT`, `#AMR`, `#AMRREGION`
- Physics & Implicit: `#GAMMA`, `#BORISSIMPLE`, `#RESISTIVITY`, `#RESISTIVITYMODEL`,
  `#HALLRESISTIVITY`, `#SEMIIMPLICIT`, `#IMPLICIT`, `#STOP`
