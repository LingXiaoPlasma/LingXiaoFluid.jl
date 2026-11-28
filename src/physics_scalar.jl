# Passive scalar advection physics (matching FLX include/physics/ScalarPhysics.h)

"""
    AbstractPhysics{Eq<:AbstractEquation}

Supertype for equation-specific physics functors implementing `cons_to_prim`, `face_flux`,
`update_cell`, and `after_step!`.
"""
abstract type AbstractPhysics{Eq <: AbstractEquation} end

@inline face_flux(
    phys::AbstractPhysics, scheme::AbstractFluxScheme,
    wL, wR, ::Val{Dir}, b0::NTuple{3, Float64},
) where {Dir} = face_flux(phys, scheme, wL, wR, Dir, b0)

"""
    StageInfo

Time-integration stage metadata passed to `update_cell` (matching FLX `TimeStepping.h`).
"""
struct StageInfo
    i_stage::Int
    n_stage::Int
    is_half_step::Bool
    is_time_accurate::Bool
end

@inline add_to_old_state(st::StageInfo)::Bool = st.is_half_step || st.n_stage == 1

@inline function rk_old_weight(st::StageInfo)::Float64
    st.n_stage == 2 && return 0.5
    return st.i_stage == 2 ? 0.75 : (1.0 / 3.0)
end

"""
    ScalarPhysics(; velocity=(1.0, 0.0, 0.0))

Passive scalar advection with uniform velocity `(ux, uy, uz)` and upwind flux.
"""
Base.@kwdef struct ScalarPhysics <: AbstractPhysics{ScalarEq}
    velocity::NTuple{3, Float64} = (1.0, 0.0, 0.0)
end

@inline nface_comp(::ScalarPhysics)::Int = 2
@inline icmax(::ScalarPhysics)::Int = 2
@inline has_b0(::ScalarPhysics)::Bool = false
@inline has_after_step(::ScalarPhysics)::Bool = false
@inline eval_b0(::ScalarPhysics, x::Float64, y::Float64, z::Float64)::NTuple{3, Float64} = (0.0, 0.0, 0.0)

@inline function cons_to_prim(::ScalarPhysics, u::SVector{1, Float64})::SVector{1, Float64}
    return u
end

@inline function face_flux(
        phys::ScalarPhysics, ::AbstractFluxScheme,
        wL::SVector{1, Float64}, wR::SVector{1, Float64},
        dir::Int, b0::NTuple{3, Float64},
    )::SVector{2, Float64}
    u = phys.velocity[dir]
    c = abs(u)
    fL = u * wL[1]
    fR = u * wR[1]
    flx = 0.5 * (fL + fR) - 0.5 * c * (wR[1] - wL[1])
    return SVector{2, Float64}(flx, c)
end

@inline function update_cell(
        ::ScalarPhysics,
        u0::SVector{1, Float64}, u::SVector{1, Float64}, R::SVector{1, Float64},
        face_lo::NTuple{3, SVector{2, Float64}}, face_hi::NTuple{3, SVector{2, Float64}},
        inv_dx::NTuple{3, Float64}, xyz::NTuple{3, Float64},
        dt::Float64, stage::StageInfo,
    )::Tuple{SVector{1, Float64}, Bool}
    add_old = add_to_old_state(stage)
    unew = (add_old ? u0[1] : u[1]) + dt * R[1]
    if !add_old && stage.i_stage > 1
        c1 = rk_old_weight(stage)
        unew = c1 * u0[1] + (1.0 - c1) * unew
    end
    return SVector{1, Float64}(unew), isnan(unew)
end
