# Passive scalar advection physics (matching FLX include/physics/ScalarPhysics.h)

"""
    AbstractPhysics{Eq<:AbstractEquation}

Supertype for equation-specific physics functors implementing `cons_to_prim`, `face_flux`,
`update_cell`, and `after_step!`.
"""
abstract type AbstractPhysics{Eq <: AbstractEquation} end

@inline _to_precision(::Type{FT}, p) where {FT <: AbstractFloat} = p

@inline face_flux(
    phys::AbstractPhysics, scheme::AbstractFluxScheme,
    wL, wR, ::Val{Dir}, b0::NTuple{3, T},
) where {Dir, T <: AbstractFloat} = face_flux(phys, scheme, wL, wR, Dir, b0)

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

@inline function rk_old_weight(::Type{T}, st::StageInfo)::T where {T <: AbstractFloat}
    st.n_stage == 2 && return T(0.5)
    return st.i_stage == 2 ? T(0.75) : T(1 / 3)
end

@inline rk_old_weight(st::StageInfo)::Float64 = rk_old_weight(Float64, st)

@inline function _stage_time_and_dt(t0::Float64, dt::Float64, stage::StageInfo)::Tuple{Float64, Float64}
    t_stage = t0
    if stage.is_half_step && stage.n_stage == 2 && stage.i_stage == 2
        t_stage = t0 + 0.5 * dt
    elseif !stage.is_half_step && stage.i_stage == 2
        t_stage = t0 + dt
    elseif !stage.is_half_step && stage.n_stage == 3 && stage.i_stage == 3
        t_stage = t0 + 0.5 * dt
    end
    dt_stage = (stage.is_half_step && stage.n_stage == 2 && stage.i_stage == 1) ? (0.5 * dt) : dt
    return (t_stage, dt_stage)
end

"""
    ScalarPhysics(; velocity=(1.0, 0.0, 0.0))

Passive scalar advection with uniform velocity `(ux, uy, uz)` and upwind flux.
"""
struct ScalarPhysics{FT <: AbstractFloat} <: AbstractPhysics{ScalarEq}
    velocity::NTuple{3, FT}
end

ScalarPhysics(; velocity::NTuple{3, Real} = (1.0, 0.0, 0.0)) =
    ScalarPhysics{Float64}((Float64(velocity[1]), Float64(velocity[2]), Float64(velocity[3])))

@inline _to_precision(::Type{FT}, p::ScalarPhysics{FT}) where {FT <: AbstractFloat} = p
@inline _to_precision(::Type{FT}, p::ScalarPhysics) where {FT <: AbstractFloat} =
    ScalarPhysics{FT}((FT(p.velocity[1]), FT(p.velocity[2]), FT(p.velocity[3])))

@inline nface_comp(::ScalarPhysics)::Int = 2
@inline icmax(::ScalarPhysics)::Int = 2
@inline needs_face_aux(::AbstractPhysics)::Bool = true
@inline needs_face_aux(::ScalarPhysics)::Bool = false
@inline has_b0(::ScalarPhysics)::Bool = false
@inline has_after_step(::ScalarPhysics)::Bool = false
@inline _stage_decay_factors(::AbstractPhysics, ::AbstractFloat, ::StageInfo) = nothing
@inline _after_step_decay(::AbstractPhysics, ::AbstractFloat) = nothing
@inline _after_step_cell_with_decay(phys, u, dt, ::Nothing) = after_step_cell(phys, u, dt)
@inline _after_step_cell_with_decay(phys, u, dt, b0, ::Nothing) = after_step_cell(phys, u, dt, b0)
@inline _after_step_cell_with_decay(phys, u, dt, decay) = after_step_cell(phys, u, dt)
@inline _after_step_cell_with_decay(phys, u, dt, b0, decay) = after_step_cell(phys, u, dt, b0)
@inline eval_b0(
    ::ScalarPhysics{T}, ::T, ::T, ::T,
) where {T <: AbstractFloat} = (zero(T), zero(T), zero(T))

@inline function cons_to_prim(::ScalarPhysics{T}, u::SVector{1, T})::SVector{1, T} where {T <: AbstractFloat}
    return u
end

@inline function face_flux(
        phys::ScalarPhysics{T}, ::AbstractFluxScheme,
        wL::SVector{1, T}, wR::SVector{1, T},
        dir::Int, b0::NTuple{3, T},
    )::SVector{2, T} where {T <: AbstractFloat}
    u = phys.velocity[dir]
    c = abs(u)
    fL = u * wL[1]
    fR = u * wR[1]
    half = T(0.5)
    flx = half * (fL + fR) - half * c * (wR[1] - wL[1])
    return SVector{2, T}(flx, c)
end

@inline function update_cell(
        ::ScalarPhysics{T},
        u0::SVector{1, T}, u::SVector{1, T}, R::SVector{1, T},
        face_lo::NTuple{3, SVector{2, T}}, face_hi::NTuple{3, SVector{2, T}},
        inv_dx::NTuple{3, T}, xyz::NTuple{3, T},
        dt::T, stage::StageInfo,
    )::Tuple{SVector{1, T}, Bool} where {T <: AbstractFloat}
    add_old = add_to_old_state(stage)
    unew = (add_old ? u0[1] : u[1]) + dt * R[1]
    if !add_old && stage.i_stage > 1
        c1 = rk_old_weight(T, stage)
        unew = c1 * u0[1] + (one(T) - c1) * unew
    end
    return SVector{1, T}(unew), isnan(unew)
end
