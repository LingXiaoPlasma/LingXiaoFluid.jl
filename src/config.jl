# Configuration structs and enums for LingXiaoFluid.jl (mirroring FLX SolverParams/GridParams and LingXiaoPIC.jl config.jl)

"""
    OuterBCType

Outer domain boundary condition types matching BATS-R-US / FLX `#OUTERBOUNDARY`:
- `BC_PERIODIC`: periodic domain boundary
- `BC_FLOAT`: zero-gradient extrapolation (outflow)
- `BC_FIXED`: fixed constant inflow/boundary state
- `BC_VARY`: time-varying inflow (e.g. solar wind file or callback)
- `BC_REFLECT`: reflecting wall (normal velocity & normal B odd, others even)
- `BC_INFLOW`: fixed inflow on upstream face
"""
@enum OuterBCType::Int32 begin
    BC_PERIODIC = 0
    BC_FLOAT = 1
    BC_FIXED = 2
    BC_VARY = 3
    BC_REFLECT = 4
    BC_INFLOW = 5
end

"""
    LimiterType

Slope limiter types matching BATS-R-US / FLX `#SCHEME`:
- `LIMITER_FIRST_ORDER`: piecewise constant (1st order)
- `LIMITER_MINMOD`: minmod limiter
- `LIMITER_MC`: monotonized central (MC) limiter
- `LIMITER_MC3`: 3-point MC3 limiter (default in GPU BATS-R-US / FLX)
"""
@enum LimiterType::Int32 begin
    LIMITER_FIRST_ORDER = 0
    LIMITER_MINMOD = 1
    LIMITER_MC = 2
    LIMITER_MC3 = 3
end

"""
    FluxSchemeType

Numerical flux functions matching BATS-R-US / FLX `#SCHEME`:
- `FLUX_RUSANOV`: local Lax-Friedrichs (TVDLF)
- `FLUX_LINDE`: HLLE with Linde fix
- `FLUX_SOKOLOV`: artificial wind (AW)
- `FLUX_HLLD`: HLLD 5-wave solver (single-fluid MHD)
"""
@enum FluxSchemeType::Int32 begin
    FLUX_RUSANOV = 0
    FLUX_LINDE = 1
    FLUX_SOKOLOV = 2
    FLUX_HLLD = 3
end

"""
    AbstractGeoShape

Geometric region descriptors for static mesh refinement, body masking, or Hall/Boris regions.
"""
abstract type AbstractGeoShape end

struct BoxShape <: AbstractGeoShape
    lo::NTuple{3, Float64}
    hi::NTuple{3, Float64}
end

struct SphereShape <: AbstractGeoShape
    center::NTuple{3, Float64}
    radius::Float64
end

struct ShellShape <: AbstractGeoShape
    center::NTuple{3, Float64}
    r_inner::Float64
    r_outer::Float64
end

@inline function contains_point(s::BoxShape, x::Float64, y::Float64, z::Float64)::Bool
    return (s.lo[1] <= x <= s.hi[1]) && (s.lo[2] <= y <= s.hi[2]) && (s.lo[3] <= z <= s.hi[3])
end

@inline function contains_point(s::SphereShape, x::Float64, y::Float64, z::Float64)::Bool
    dx = x - s.center[1]
    dy = y - s.center[2]
    dz = z - s.center[3]
    return dx * dx + dy * dy + dz * dz <= s.radius * s.radius
end

@inline function contains_point(s::ShellShape, x::Float64, y::Float64, z::Float64)::Bool
    dx = x - s.center[1]
    dy = y - s.center[2]
    dz = z - s.center[3]
    r2 = dx * dx + dy * dy + dz * dz
    return s.r_inner * s.r_inner <= r2 <= s.r_outer * s.r_outer
end

"""
    BCConfig

Per-face outer boundary conditions `(xlo, xhi, ylo, yhi, zlo, zhi)`.
"""
Base.@kwdef struct BCConfig
    xlo::OuterBCType = BC_PERIODIC
    xhi::OuterBCType = BC_PERIODIC
    ylo::OuterBCType = BC_PERIODIC
    yhi::OuterBCType = BC_PERIODIC
    zlo::OuterBCType = BC_PERIODIC
    zhi::OuterBCType = BC_PERIODIC
end

"""
    GridConfig

Mesh and geometry configuration for [`FluidGrid`](@ref).
"""
Base.@kwdef struct GridConfig
    n_cells::NTuple{3, Int} = (32, 32, 1)
    prob_lo::NTuple{3, Float64} = (0.0, 0.0, 0.0)
    prob_hi::NTuple{3, Float64} = (1.0, 1.0, 1.0)
    is_periodic::NTuple{3, Bool} = (true, true, true)
    max_level::Int = 0
    ref_ratio::Int = 2
    max_grid_size::Int = 16
    blocking_factor::Int = 4
    n_ghost::Int = 2
    use_body::Bool = false
    body_center::NTuple{3, Float64} = (0.0, 0.0, 0.0)
    body_radius::Float64 = 0.0
end

"""
    AmrConfig

Static and adaptive mesh refinement parameters matching FLX `AmrParams`.
"""
Base.@kwdef struct AmrConfig
    regrid_interval::Int = -1
    refine_shapes::Vector{AbstractGeoShape} = AbstractGeoShape[]
    grad_var::Int = 1
    grad_threshold::Float64 = 0.2
    coarsen_threshold::Float64 = 0.05
    n_error_buf::Int = 1
    interp_type::AMReX.InterpType = AMReX.CellConservativeLinear
end

"""
    SolverConfig

Numerical scheme and time integration parameters matching FLX `SolverParams`.
"""
Base.@kwdef struct SolverConfig
    n_order::Int = 2
    flux::FluxSchemeType = FLUX_RUSANOV
    limiter::LimiterType = LIMITER_MC
    limiter_beta::Float64 = 1.2
    n_stage::Int = 2
    is_half_step::Bool = true
    cfl::Float64 = 0.8
    is_time_accurate::Bool = true
    use_subcycling::Bool = false
    use_fofc::Bool = false
    # Semi-implicit & Implicit options (Phase 3)
    use_semi_implicit::Bool = false
    semi_impl_coeff::Float64 = 1.0
    semi_tol::Float64 = 1.0e-3
    semi_max_iter::Int = 100
    use_implicit::Bool = false
    use_part_implicit::Bool = false
    use_bdf2::Bool = false
    use_newton::Bool = false
    max_iter_newton::Int = 1
    cfl_impl::Float64 = 100.0
    impl_coeff::Float64 = 1.0
    impl_tol::Float64 = 1.0e-3
    impl_max_iter::Int = 100
    use_bilu::Bool = true
end
