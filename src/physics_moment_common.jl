# Shared helpers for Five-, Six-, and Ten-Moment multi-fluid Maxwell physics

abstract type AbstractMomentMaxwellPhysics{
    Eq <: AbstractEquation, UseB0, FT <: AbstractFloat,
} <: AbstractPhysics{Eq} end

@inline has_b0(::AbstractMomentMaxwellPhysics{Eq, UseB0}) where {Eq, UseB0} = UseB0

@inline eval_b0(
    ::AbstractMomentMaxwellPhysics{Eq, false, FT}, ::FT, ::FT, ::FT,
) where {Eq, FT <: AbstractFloat} = (zero(FT), zero(FT), zero(FT))

@inline function eval_b0(
        phys::AbstractMomentMaxwellPhysics{Eq, true, FT}, x::FT, y::FT, z::FT,
    )::NTuple{3, FT} where {Eq, FT <: AbstractFloat}
    b = phys.b0_field(x, y, z)
    return (FT(b[1]), FT(b[2]), FT(b[3]))
end

@inline function cons_to_prim(
        ::AbstractMomentMaxwellPhysics{Eq, UseB0, FT}, u::SVector{NV, FT},
    )::SVector{NV, FT} where {Eq <: AbstractMomentMaxwellEq, UseB0, FT <: AbstractFloat, NV}
    NF = nfluid(Eq)
    tiny = FT === Float64 ? 1.0e-30 : FT(1.0e-20)
    o1 = one(FT)
    w = MVector{NV, FT}(u)
    @inbounds for f in 1:NF
        inv_r = o1 / max(tiny, u[iFluidRho(Eq, f)])
        w[iFluidMx(Eq, f)] = u[iFluidMx(Eq, f)] * inv_r
        w[iFluidMy(Eq, f)] = u[iFluidMy(Eq, f)] * inv_r
        w[iFluidMz(Eq, f)] = u[iFluidMz(Eq, f)] * inv_r
    end
    return SVector{NV, FT}(w)
end

@inline function prim_to_cons_state(
        ::AbstractMomentMaxwellPhysics{Eq, UseB0, FT}, w::SVector{NV, FT},
    )::SVector{NV, FT} where {Eq <: AbstractMomentMaxwellEq, UseB0, FT <: AbstractFloat, NV}
    NF = nfluid(Eq)
    u = MVector{NV, FT}(w)
    @inbounds for f in 1:NF
        rho = w[iFluidRho(Eq, f)]
        u[iFluidMx(Eq, f)] = rho * w[iFluidMx(Eq, f)]
        u[iFluidMy(Eq, f)] = rho * w[iFluidMy(Eq, f)]
        u[iFluidMz(Eq, f)] = rho * w[iFluidMz(Eq, f)]
    end
    return SVector{NV, FT}(u)
end

@inline _fixed_boundary_cons(phys::AbstractMomentMaxwellPhysics) =
    prim_to_cons_state(phys, phys.fixed_state)
@inline _body_cons_state(phys::AbstractMomentMaxwellPhysics) =
    prim_to_cons_state(phys, phys.body_state)

@inline function _reflect_sign(::Type{Eq}, dir::Int, n::Int)::Float64 where {Eq <: AbstractMomentMaxwellEq}
    NF = nfluid(Eq)
    for f in 1:NF
        (n == iFluidMx(Eq, f) + dir - 1) && return -1.0
    end
    # Perfectly conducting reflecting wall: normal B odd, tangential E odd, HypB even, HypE odd
    (n == iBx(Eq) + dir - 1) && return -1.0
    if n >= iEx(Eq) && n <= iEz(Eq)
        return (n == iEx(Eq) + dir - 1) ? 1.0 : -1.0
    end
    (n == iHypE(Eq)) && return -1.0
    return 1.0
end

# Symmetric GLM Maxwell fluxes:
# ∂B/∂t + ∇×E + ∇(c HypB) = 0, ∂E/∂t - c^2 ∇×B + c ∇(HypE) = -c^2 J
@inline function _glm_maxwell_flux!(
        F, ::Type{Eq}, w, c::FT, c2::FT, dir::Int,
    ) where {Eq <: AbstractMomentMaxwellEq, FT <: AbstractFloat}
    z0 = zero(FT)
    o1 = one(FT)
    nx = dir == 1 ? o1 : z0
    ny = dir == 2 ? o1 : z0
    nz = dir == 3 ? o1 : z0
    @inbounds begin
        bx = w[iBx(Eq)]; by = w[iBy(Eq)]; bz = w[iBz(Eq)]
        ex = w[iEx(Eq)]; ey = w[iEy(Eq)]; ez = w[iEz(Eq)]
        hb = w[iHypB(Eq)]; he = w[iHypE(Eq)]
        F[iBx(Eq)] = ny * ez - nz * ey + c * nx * hb
        F[iBy(Eq)] = nz * ex - nx * ez + c * ny * hb
        F[iBz(Eq)] = nx * ey - ny * ex + c * nz * hb
        F[iEx(Eq)] = -c2 * (ny * bz - nz * by) + c * nx * he
        F[iEy(Eq)] = -c2 * (nz * bx - nx * bz) + c * ny * he
        F[iEz(Eq)] = -c2 * (nx * by - ny * bx) + c * nz * he
        bn = dir == 1 ? bx : (dir == 2 ? by : bz)
        en = dir == 1 ? ex : (dir == 2 ? ey : ez)
        F[iHypB(Eq)] = c * bn
        F[iHypE(Eq)] = c * en
    end
    return nothing
end

@inline function _stage_decay_factors(
        phys::AbstractMomentMaxwellPhysics{Eq, UseB0, FT}, dt::FT, stage::StageInfo,
    ) where {Eq, UseB0, FT <: AbstractFloat}
    if stage.is_time_accurate && stage.i_stage == stage.n_stage
        o1 = one(FT)
        z0 = zero(FT)
        db = phys.hyp_decay > z0 ? exp(-dt * phys.c_light * phys.hyp_decay) : o1
        de = phys.hyp_e_decay > z0 ? exp(-dt * phys.c_light * phys.hyp_e_decay) : o1
        return (db, de)
    end
    return nothing
end

"""
    glm_hyp_e_decay(q_over_m, rho_ref; safety = 1.0) -> Float64

Return the critical GLM electric-field divergence-cleaning damping parameter
`hyp_e_decay = safety * sqrt(sum_f (q/m)_f^2 * rho_ref[f])` (inverse plasma skin depth
`1 / d_p`, dominated by the electron skin depth `1 / d_e`) for symmetric GLM-Maxwell
multi-fluid solvers (`FiveMomentPhysics`, `SixMomentPhysics`, `TenMomentPhysics`).

Because the GLM `HypE` wave (`ω = ±k c`) intersects the Langmuir plasma oscillation
(`ω = ±ω_pe`) at `k = 1 / d_e`, setting `hyp_e_decay ≪ 1 / d_e` leaves a weakly damped
discrete Krein resonance that can grow when fluid and Maxwell fluxes have different
numerical dissipation. Setting `hyp_e_decay ≥ 1 / d_e` gives `ν_E = c * hyp_e_decay ≥ ω_pe`,
critically damping the resonance while keeping `HypE` and `ρ_q` small.
"""
@inline function glm_hyp_e_decay(q_over_m, rho_ref; safety::Real = 1.0)::Float64
    inv_dp2 = 0.0
    @inbounds for f in eachindex(q_over_m, rho_ref)
        qm = Float64(q_over_m[f])
        rf = Float64(rho_ref[f])
        rf > 0.0 && (inv_dp2 += qm * qm * rf)
    end
    return Float64(safety) * sqrt(inv_dp2)
end

"""
    _solve_lorentz_e_system(bx, by, bz, q_over_m, rho_f, rhs_mx, rhs_my, rhs_mz, rhs_ex, rhs_ey, rhs_ez, bdt, c_light2)

Exact analytical block-Schur-complement solver for the `(3NF + 3) × (3NF + 3)` point-implicit
Lorentz + displacement-current linear system (zero allocation, O(NF) work).
"""
@inline function _solve_lorentz_e_system(
        bx::FT, by::FT, bz::FT,
        q_over_m::SVector{NF, FT},
        rho_f::SVector{NF, FT},
        rhs_mx::SVector{NF, FT}, rhs_my::SVector{NF, FT}, rhs_mz::SVector{NF, FT},
        rhs_ex::FT, rhs_ey::FT, rhs_ez::FT,
        bdt::FT, c_light2::FT,
    ) where {NF, FT <: AbstractFloat}
    z0 = zero(FT)
    o1 = one(FT)
    b2 = bx * bx + by * by + bz * bz
    alpha = o1
    gamma = z0
    delta = z0
    yx = rhs_ex
    yy = rhs_ey
    yz = rhs_ez

    lx = MVector{NF, FT}(undef)
    ly = MVector{NF, FT}(undef)
    lz = MVector{NF, FT}(undef)

    @inbounds for f in 1:NF
        qm = q_over_m[f]
        a = bdt * qm
        a2 = a * a
        d = o1 / (o1 + a2 * b2)
        ae = a * rho_f[f]
        aj = bdt * c_light2 * qm
        w = aj * ae * d
        alpha += w
        gamma += w * a
        delta += w * a2

        rx = rhs_mx[f]
        ry = rhs_my[f]
        rz = rhs_mz[f]
        rdotb = rx * bx + ry * by + rz * bz
        vx = d * (rx + a * (ry * bz - rz * by) + a2 * rdotb * bx)
        vy = d * (ry + a * (rz * bx - rx * bz) + a2 * rdotb * by)
        vz = d * (rz + a * (rx * by - ry * bx) + a2 * rdotb * bz)
        lx[f] = vx
        ly[f] = vy
        lz[f] = vz

        yx -= aj * vx
        yy -= aj * vy
        yz -= aj * vz
    end

    ydotb = yx * bx + yy * by + yz * bz
    edotb = ydotb / (alpha + delta * b2)
    inv_den = o1 / (alpha * alpha + gamma * gamma * b2)
    c_b = (gamma * gamma - alpha * delta) * edotb
    yxb_x = yy * bz - yz * by
    yxb_y = yz * bx - yx * bz
    yxb_z = yx * by - yy * bx

    dex = (alpha * yx - gamma * yxb_x + c_b * bx) * inv_den
    dey = (alpha * yy - gamma * yxb_y + c_b * by) * inv_den
    dez = (alpha * yz - gamma * yxb_z + c_b * bz) * inv_den

    exb_x = dey * bz - dez * by
    exb_y = dez * bx - dex * bz
    exb_z = dex * by - dey * bx

    dmx = MVector{NF, FT}(undef)
    dmy = MVector{NF, FT}(undef)
    dmz = MVector{NF, FT}(undef)
    @inbounds for f in 1:NF
        a = bdt * q_over_m[f]
        a2 = a * a
        ae_d = (a * rho_f[f]) / (o1 + a2 * b2)
        dmx[f] = lx[f] + ae_d * (dex + a * exb_x + a2 * edotb * bx)
        dmy[f] = ly[f] + ae_d * (dey + a * exb_y + a2 * edotb * by)
        dmz[f] = lz[f] + ae_d * (dez + a * exb_z + a2 * edotb * bz)
    end
    return SVector{NF, FT}(dmx), SVector{NF, FT}(dmy), SVector{NF, FT}(dmz), (dex, dey, dez)
end
