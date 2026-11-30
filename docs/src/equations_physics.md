# Equations & Physics Closures

## Fluid & Plasma Equations

- **Single-fluid MHD (`AbstractSingleFluidMhd`)**:
  - `MhdEq`, `MhdHypEq` (hyperbolic GLM $\nabla\cdot\mathbf{B}$ cleaning), `MhdPeEq`, `MhdHypPeEq`,
    `MhdAnisoPEq`, and `MhdMultiSpeciesEq{NS}`.
  - Supports split background dipole or custom `AbstractMagneticField` ($\mathbf{B} = \mathbf{B}_0 + \mathbf{B}_1$)
    via `use_b0 = true` or `b0_field`, Powell $\nabla\cdot\mathbf{B}$ sources, electron entropy/energy,
    and semi-relativistic Boris momentum scaling (`use_boris_simple = true`).
- **Multi-Fluid & Moment Equations**:
  - `MultiIonEq` / `MultiIonPeEq` / `ThreeIonFluidPeEq`
  - `FiveMomentEq{NF}`, `SixMomentEq{NF}`, `TenMomentEq{NF}` coupled with hyperbolic Maxwell equations.

## Hall MHD & Resistivity Models

`MhdPhysics` accepts `use_hall::Bool`, `hall_factor::Float64`, `eta_resist::Float64`, and
`resistivity_model::AbstractResistivityModel`:

- `UniformResistivity(eta0)`: constant scalar resistivity $\eta_0$.
- `SpitzerResistivity(eta0, T_floor, eta_max)`: temperature-dependent Spitzer scaling
  $\eta = \min(\eta_{\max}, \eta_0 \max(P/\rho, T_{\text{floor}})^{-3/2})$.
- `AnomalousResistivity(eta0, eta_anom, j_crit)`: current-threshold resistivity
  $\eta = \eta_0 + \eta_{\text{anom}} \max(0, |\mathbf{J}| / j_{\text{crit}} - 1)$.

When `use_hall = true`, face fluxes include the Hall electric field $\mathbf{E}_H = \frac{d_i}{\rho} (\mathbf{J} \times \mathbf{B})$
and whistler Rusanov stabilization, and the CFL rate accounts for the discrete whistler phase speed.
