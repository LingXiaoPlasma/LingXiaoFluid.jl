# Space Weather Couplings & `PARAM.in`

## Planetary Environment & Diagnostics

- **Split Intrinsic Field**: supports `MagnetostaticsCore` field models and shifted dipole fields.
- **Ionosphere & Exosphere**: couples to `IonosphereElectrodynamics.jl` (`FluidIonosphereCoupler`,
  `extract_fac!`, `update_ionosphere!`) and `Exosphere.jl` (`FluidExosphereSource`, `apply_exosphere_sources!`).
- **Solar Wind & Post-Processing**: `read_solar_wind_file` (`T [K]` default, `temp_is_pressure = true` option),
  `sample_point`, `compute_ground_mag`, `trace_field_line`, AMReX plotfiles/checkpoints, and `LingXiaoIO.jl` `.out` writers.

## `PARAM.in` Configuration

`read_param_in(filename)` returns a `ParamConfig` supporting BATS-R-US / C++ FLX command blocks:

- Grid & BCs: `#GRID`, `#GRIDBLOCKALL`, `#BODY`, `#OUTERBOUNDARY`
- Numerics & AMR: `#SCHEME`, `#TIMESTEPPING`, `#TIMEACCURATE`, `#SUBCYCLING`, `#POSITIVITYFIX`,
  `#CONSTRAINEDTRANSPORT`, `#AMR`, `#AMRREGION`
- Physics & Implicit: `#GAMMA`, `#BORISSIMPLE`, `#RESISTIVITY`, `#RESISTIVITYMODEL`,
  `#HALLRESISTIVITY`, `#SEMIIMPLICIT`, `#IMPLICIT`, `#STOP`
