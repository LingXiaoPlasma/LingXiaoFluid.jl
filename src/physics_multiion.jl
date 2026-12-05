# Multi-ion MHD Physics (matching FLX include/physics/MultiIonPhysics.h)
# Supports MultiIonEq{NF, UsePe} (e.g. MultiIon2Eq, MultiIonPeEq, ThreeIonFluidPeEq).

"""
    MultiIonPhysics{NF, UsePe, NV}

Multi-ion MHD physics with `NF` separate ion fluids (each with `Rho, Mx, My, Mz, P`),
shared magnetic field `(Bx, By, Bz)`, optional electron pressure `Pe`, and point-implicit
Lorentz + ion-ion friction coupling.
"""
struct MultiIonPhysics{
        NF, UsePe, NV, UseB0,
        BF <: Union{Nothing, AbstractMagneticField},
        FT <: AbstractFloat,
    } <: AbstractPhysics{MultiIonEq{NF, UsePe}}
    gamma::SVector{NF, FT}
    gamma_m1::SVector{NF, FT}
    inv_gamma_m1::SVector{NF, FT}
    gamma_e::FT
    gamma_e_m1::FT
    inv_gamma_e_m1::FT
    mass_ion::SVector{NF, FT}
    charge_ion::SVector{NF, FT}
    q_over_m::SVector{NF, FT}
    use_divb_source::Bool
    use_point_implicit::Bool
    beta_point_impl::FT
    collision_rate::FT
    rho_min::FT
    p_min::FT
    pe_min::FT
    use_b0::Bool
    dipole_center::NTuple{3, FT}
    dipole_moment::NTuple{3, FT}
    body_state::SVector{NV, FT}
    solar_wind::SVector{NV, FT}
    b0_field::BF
end

function MultiIonPhysics(
        ::Type{MultiIonEq{NF, UsePe}} = MultiIon2Eq;
        gamma::Union{Real, AbstractVector{<:Real}, Tuple} = 5.0 / 3.0,
        gamma_e::Float64 = 5.0 / 3.0,
        mass_ion::Union{AbstractVector{<:Real}, Tuple} = ntuple(i -> i == 1 ? 1.0 : 16.0, NF),
        charge_ion::Union{AbstractVector{<:Real}, Tuple} = ntuple(_ -> 1.0, NF),
        use_divb_source::Bool = true,
        use_point_implicit::Bool = true,
        beta_point_impl::Float64 = 1.0,
        collision_rate::Float64 = 0.0,
        rho_min::Float64 = 1.0e-10,
        p_min::Float64 = 1.0e-10,
        pe_min::Float64 = 1.0e-10,
        use_b0::Bool = false,
        dipole_center::NTuple{3, Float64} = (0.0, 0.0, 0.0),
        dipole_moment::NTuple{3, Float64} = (0.0, 0.0, 0.0),
        body_state = nothing,
        solar_wind = nothing,
        b0_field::BF = nothing,
    ) where {NF, UsePe, BF <: Union{Nothing, AbstractMagneticField}}
    Eq = MultiIonEq{NF, UsePe}
    nv = nvar(Eq)
    g_vec = gamma isa Real ? SVector{NF, Float64}(ntuple(_ -> Float64(gamma), NF)) : SVector{NF, Float64}(gamma)
    gm1 = g_vec .- 1.0
    igm1 = 1.0 ./ gm1
    m_vec = SVector{NF, Float64}(mass_ion)
    q_vec = SVector{NF, Float64}(charge_ion)
    qm_vec = q_vec ./ m_vec

    def = _default_multiion_prim(Eq)
    bs = body_state === nothing ? def : SVector{nv, Float64}(body_state)
    sw = solar_wind === nothing ? def : SVector{nv, Float64}(solar_wind)
    effective_use_b0 = use_b0 || (b0_field !== nothing)
    return MultiIonPhysics{NF, UsePe, nv, effective_use_b0, BF, Float64}(
        g_vec, gm1, igm1,
        gamma_e, gamma_e - 1.0, 1.0 / (gamma_e - 1.0),
        m_vec, q_vec, qm_vec,
        use_divb_source, use_point_implicit, beta_point_impl,
        collision_rate, rho_min, p_min, pe_min,
        effective_use_b0, dipole_center, dipole_moment, bs, sw, b0_field,
    )
end

@inline _to_precision(
    ::Type{FT}, phys::MultiIonPhysics{NF, UsePe, NV, UseB0, BF, FT},
) where {NF, UsePe, NV, UseB0, BF, FT <: AbstractFloat} = phys

@inline function _to_precision(
        ::Type{FT}, phys::MultiIonPhysics{NF, UsePe, NV, UseB0, BF},
    ) where {NF, UsePe, NV, UseB0, BF, FT <: AbstractFloat}
    return MultiIonPhysics{NF, UsePe, NV, UseB0, BF, FT}(
        SVector{NF, FT}(phys.gamma),
        SVector{NF, FT}(phys.gamma_m1),
        SVector{NF, FT}(phys.inv_gamma_m1),
        FT(phys.gamma_e),
        FT(phys.gamma_e_m1),
        FT(phys.inv_gamma_e_m1),
        SVector{NF, FT}(phys.mass_ion),
        SVector{NF, FT}(phys.charge_ion),
        SVector{NF, FT}(phys.q_over_m),
        phys.use_divb_source,
        phys.use_point_implicit,
        FT(phys.beta_point_impl),
        FT(phys.collision_rate),
        FT(phys.rho_min),
        FT(phys.p_min),
        FT(phys.pe_min),
        phys.use_b0,
        (FT(phys.dipole_center[1]), FT(phys.dipole_center[2]), FT(phys.dipole_center[3])),
        (FT(phys.dipole_moment[1]), FT(phys.dipole_moment[2]), FT(phys.dipole_moment[3])),
        SVector{NV, FT}(phys.body_state),
        SVector{NV, FT}(phys.solar_wind),
        phys.b0_field,
    )
end

function _default_multiion_prim(::Type{MultiIonEq{NF, UsePe}}) where {NF, UsePe}
    Eq = MultiIonEq{NF, UsePe}
    nv = nvar(Eq)
    v = MVector{nv, Float64}(undef)
    fill!(v, 0.0)
    for f in 1:NF
        v[iFluidRho(Eq, f)] = 1.0 / NF
        v[iFluidP(Eq, f)] = 0.5 / NF
    end
    UsePe && (v[iPe(Eq)] = 0.5)
    return SVector{nv, Float64}(v)
end

# Face layout: 1..nflux, +1: cmax, +2: Bn, +3: Un+, +4..6: B_face (for JxB)[, +7: Pe_face when UsePe]
@inline nface_comp(::MultiIonPhysics{NF, UsePe}) where {NF, UsePe} = nflux(MultiIonEq{NF, UsePe}) + (UsePe ? 7 : 6)
@inline icmax(::MultiIonPhysics{NF, UsePe}) where {NF, UsePe} = nflux(MultiIonEq{NF, UsePe}) + 1
@inline has_b0(::MultiIonPhysics{NF, UsePe, NV, UseB0}) where {NF, UsePe, NV, UseB0} = UseB0
@inline has_after_step(::MultiIonPhysics)::Bool = false

@inline eval_b0(
    ::MultiIonPhysics{NF, UsePe, NV, false, BF, FT}, ::FT, ::FT, ::FT,
) where {NF, UsePe, NV, BF, FT <: AbstractFloat} = (zero(FT), zero(FT), zero(FT))

@inline function eval_b0(
        phys::MultiIonPhysics{NF, UsePe, NV, true, Nothing, FT}, x::FT, y::FT, z::FT,
    )::NTuple{3, FT} where {NF, UsePe, NV, FT <: AbstractFloat}
    z0 = zero(FT)
    rx = x - phys.dipole_center[1]; ry = y - phys.dipole_center[2]; rz = z - phys.dipole_center[3]
    r2 = rx * rx + ry * ry + rz * rz
    r2_min = FT === Float64 ? 1.0e-12 : FT(1.0e-8)
    r2 < r2_min && return (z0, z0, z0)
    inv_r2 = one(FT) / r2; inv_r3 = inv_r2 * sqrt(inv_r2)
    mx, my, mz = phys.dipole_moment
    mdotr = (mx * rx + my * ry + mz * rz) * inv_r2
    three = FT(3)
    return ((three * mdotr * rx - mx) * inv_r3, (three * mdotr * ry - my) * inv_r3, (three * mdotr * rz - mz) * inv_r3)
end

@inline function eval_b0(
        phys::MultiIonPhysics{NF, UsePe, NV, true, BF, FT}, x::FT, y::FT, z::FT,
    )::NTuple{3, FT} where {NF, UsePe, NV, BF <: AbstractMagneticField, FT <: AbstractFloat}
    b = phys.b0_field(x, y, z)
    return (FT(b[1]), FT(b[2]), FT(b[3]))
end

@inline function cons_to_prim(
        ::MultiIonPhysics{NF, UsePe, NV, UseB0, BF, FT}, u::SVector{NV, FT},
    )::SVector{NV, FT} where {NF, UsePe, NV, UseB0, BF, FT <: AbstractFloat}
    Eq = MultiIonEq{NF, UsePe}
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
        ::MultiIonPhysics{NF, UsePe, NV, UseB0, BF, FT}, w::SVector{NV, FT},
    )::SVector{NV, FT} where {NF, UsePe, NV, UseB0, BF, FT <: AbstractFloat}
    Eq = MultiIonEq{NF, UsePe}
    u = MVector{NV, FT}(w)
    @inbounds for f in 1:NF
        rho = w[iFluidRho(Eq, f)]
        u[iFluidMx(Eq, f)] = rho * w[iFluidMx(Eq, f)]
        u[iFluidMy(Eq, f)] = rho * w[iFluidMy(Eq, f)]
        u[iFluidMz(Eq, f)] = rho * w[iFluidMz(Eq, f)]
    end
    return SVector{NV, FT}(u)
end

@inline _fixed_boundary_cons(phys::MultiIonPhysics) = prim_to_cons_state(phys, phys.solar_wind)
@inline _body_cons_state(phys::MultiIonPhysics) = prim_to_cons_state(phys, phys.body_state)

@inline function _reflect_sign(::Type{MultiIonEq{NF, UsePe}}, dir::Int, n::Int)::Float64 where {NF, UsePe}
    Eq = MultiIonEq{NF, UsePe}
    for f in 1:NF
        (n == iFluidMx(Eq, f) + dir - 1) && return -1.0
    end
    (n == iBx(Eq) + dir - 1) && return -1.0
    return 1.0
end

@inline function _charge_avg_velocity(
        phys::MultiIonPhysics{NF, UsePe, NV, UseB0, BF, FT}, w::SVector{NV, FT},
    ) where {NF, UsePe, NV, UseB0, BF, FT <: AbstractFloat}
    Eq = MultiIonEq{NF, UsePe}
    z0 = zero(FT)
    tiny = FT === Float64 ? 1.0e-30 : FT(1.0e-20)
    ne = z0; ux = z0; uy = z0; uz = z0
    @inbounds for f in 1:NF
        q_n = w[iFluidRho(Eq, f)] * phys.q_over_m[f]
        ne += q_n
        ux += q_n * w[iFluidMx(Eq, f)]
        uy += q_n * w[iFluidMy(Eq, f)]
        uz += q_n * w[iFluidMz(Eq, f)]
    end
    inv_ne = one(FT) / max(tiny, ne)
    return (ux * inv_ne, uy * inv_ne, uz * inv_ne), ne
end

@inline function _multiion_phys_flux(
        phys::MultiIonPhysics{NF, UsePe, NV, UseB0, BF, FT}, w::SVector{NV, FT},
        dir::Int, b0::NTuple{3, FT},
    ) where {NF, UsePe, NV, UseB0, BF, FT <: AbstractFloat}
    Eq = MultiIonEq{NF, UsePe}
    NFLX = nflux(Eq)
    z0 = zero(FT)
    o1 = one(FT)
    half = FT(0.5)
    F = MVector{NFLX, FT}(undef)
    U = MVector{NFLX, FT}(undef)
    fill!(F, z0)
    @inbounds for n in 1:NV
        U[n] = w[n]
    end

    nx = dir == 1 ? o1 : z0
    ny = dir == 2 ? o1 : z0
    nz = dir == 3 ? o1 : z0

    @inbounds for f in 1:NF
        rho = w[iFluidRho(Eq, f)]
        ux = w[iFluidMx(Eq, f)]; uy = w[iFluidMy(Eq, f)]; uz = w[iFluidMz(Eq, f)]
        p = w[iFluidP(Eq, f)]
        un = dir == 1 ? ux : (dir == 2 ? uy : uz)

        U[iFluidMx(Eq, f)] = rho * ux
        U[iFluidMy(Eq, f)] = rho * uy
        U[iFluidMz(Eq, f)] = rho * uz

        e_hd = phys.inv_gamma_m1[f] * p + half * rho * (ux * ux + uy * uy + uz * uz)
        U[NV + f] = e_hd

        F[iFluidRho(Eq, f)] = rho * un
        F[iFluidMx(Eq, f)] = rho * ux * un + p * nx
        F[iFluidMy(Eq, f)] = rho * uy * un + p * ny
        F[iFluidMz(Eq, f)] = rho * uz * un + p * nz
        F[iFluidP(Eq, f)] = p * un
        F[NV + f] = (e_hd + p) * un
    end

    u_plus, _ = _charge_avg_velocity(phys, w)
    up_n = u_plus[dir]
    bx = w[iBx(Eq)] + b0[1]; by = w[iBy(Eq)] + b0[2]; bz = w[iBz(Eq)] + b0[3]
    bn = dir == 1 ? bx : (dir == 2 ? by : bz)
    F[iBx(Eq)] = up_n * bx - u_plus[1] * bn
    F[iBy(Eq)] = up_n * by - u_plus[2] * bn
    F[iBz(Eq)] = up_n * bz - u_plus[3] * bn

    if UsePe
        F[iPe(Eq)] = up_n * w[iPe(Eq)]
    end

    return SVector{NFLX, FT}(F), SVector{NFLX, FT}(U), up_n
end

@inline function _multiion_cmax(
        phys::MultiIonPhysics{NF, UsePe, NV, UseB0, BF, FT}, w::SVector{NV, FT},
        dir::Int, b0::NTuple{3, FT},
    )::FT where {NF, UsePe, NV, UseB0, BF, FT <: AbstractFloat}
    Eq = MultiIonEq{NF, UsePe}
    tiny = FT === Float64 ? 1.0e-30 : FT(1.0e-20)
    bx = w[iBx(Eq)] + b0[1]; by = w[iBy(Eq)] + b0[2]; bz = w[iBz(Eq)] + b0[3]
    b2 = bx * bx + by * by + bz * bz
    rho_tot = zero(FT)
    @inbounds for f in 1:NF
        rho_tot += max(tiny, w[iFluidRho(Eq, f)])
    end
    va2 = b2 / max(tiny, rho_tot)
    cmax = zero(FT)
    nf_t = FT(NF)
    @inbounds for f in 1:NF
        rho = max(tiny, w[iFluidRho(Eq, f)])
        cs2 = phys.gamma[f] * w[iFluidP(Eq, f)] / rho
        if UsePe
            cs2 += phys.gamma_e * w[iPe(Eq)] / (rho * nf_t)
        end
        un = dir == 1 ? w[iFluidMx(Eq, f)] : (dir == 2 ? w[iFluidMy(Eq, f)] : w[iFluidMz(Eq, f)])
        c = abs(un) + sqrt(cs2 + va2)
        c > cmax && (cmax = c)
    end
    return cmax
end

@inline function face_flux(
        phys::MultiIonPhysics{NF, UsePe, NV, UseB0, BF, FT}, scheme::Flx,
        wL::SVector{NV, FT}, wR::SVector{NV, FT},
        dir::Int, b0::NTuple{3, FT},
    ) where {NF, UsePe, NV, UseB0, BF, FT <: AbstractFloat, Flx <: AbstractFluxScheme}
    Eq = MultiIonEq{NF, UsePe}
    NFLX = nflux(Eq)
    NFC = nface_comp(phys)
    half = FT(0.5)

    fL, uL, upL = _multiion_phys_flux(phys, wL, dir, b0)
    fR, uR, upR = _multiion_phys_flux(phys, wR, dir, b0)
    wHat = half * (wL + wR)
    cmax = max(_multiion_cmax(phys, wHat, dir, b0), _multiion_cmax(phys, wL, dir, b0), _multiion_cmax(phys, wR, dir, b0))

    flx = half * (fL + fR - cmax * (uR - uL))

    out = MVector{NFC, FT}(undef)
    @inbounds for n in 1:NFLX
        out[n] = flx[n]
    end
    out[NFLX + 1] = cmax
    out[NFLX + 2] = half * (wL[iBx(Eq) + dir - 1] + wR[iBx(Eq) + dir - 1])
    out[NFLX + 3] = half * (upL + upR)
    out[NFLX + 4] = wHat[iBx(Eq)]
    out[NFLX + 5] = wHat[iBy(Eq)]
    out[NFLX + 6] = wHat[iBz(Eq)]
    if UsePe
        out[NFLX + 7] = wHat[iPe(Eq)]
    end
    return SVector{NFC, FT}(out)
end

@inline function update_cell(
        phys::MultiIonPhysics{NF, UsePe, NV, UseB0, BF, FT},
        u0::SVector{NV, FT}, u::SVector{NV, FT}, R::SVector{NFLX, FT},
        face_lo::NTuple{3, SVector{NFC, FT}}, face_hi::NTuple{3, SVector{NFC, FT}},
        inv_dx::NTuple{3, FT}, xyz::NTuple{3, FT},
        dt::FT, stage::StageInfo,
    )::Tuple{SVector{NV, FT}, Bool} where {NF, UsePe, NV, UseB0, BF, FT <: AbstractFloat, NFLX, NFC}
    Eq = MultiIonEq{NF, UsePe}
    z0 = zero(FT)
    o1 = one(FT)
    half = FT(0.5)
    tiny = FT === Float64 ? 1.0e-30 : FT(1.0e-20)
    b0 = eval_b0(phys, xyz[1], xyz[2], xyz[3])
    w = cons_to_prim(phys, u)
    u_plus, ne = _charge_avg_velocity(phys, w)

    # Current density J = curl(B) and grad(Pe) from face values
    ibf = NFLX + 4
    jx = (face_hi[2][ibf + 2] - face_lo[2][ibf + 2]) * inv_dx[2] - (face_hi[3][ibf + 1] - face_lo[3][ibf + 1]) * inv_dx[3]
    jy = (face_hi[3][ibf] - face_lo[3][ibf]) * inv_dx[3] - (face_hi[1][ibf + 2] - face_lo[1][ibf + 2]) * inv_dx[1]
    jz = (face_hi[1][ibf + 1] - face_lo[1][ibf + 1]) * inv_dx[1] - (face_hi[2][ibf] - face_lo[2][ibf]) * inv_dx[2]

    bx = u[iBx(Eq)] + b0[1]; by = u[iBy(Eq)] + b0[2]; bz = u[iBz(Eq)] + b0[3]
    jxb_x = jy * bz - jz * by
    jxb_y = jz * bx - jx * bz
    jxb_z = jx * by - jy * bx

    if UsePe
        ipef = NFLX + 7
        gpe_x = (face_hi[1][ipef] - face_lo[1][ipef]) * inv_dx[1]
        gpe_y = (face_hi[2][ipef] - face_lo[2][ipef]) * inv_dx[2]
        gpe_z = (face_hi[3][ipef] - face_lo[3][ipef]) * inv_dx[3]
    else
        gpe_x = z0
        gpe_y = z0
        gpe_z = z0
    end

    inv_ne = o1 / max(tiny, ne)
    # Comoving E = (J x B - grad Pe) / ne
    ec_x = (jxb_x - gpe_x) * inv_ne
    ec_y = (jxb_y - gpe_y) * inv_ne
    ec_z = (jxb_z - gpe_z) * inv_ne

    div_bn = (face_hi[1][NFLX + 2] - face_lo[1][NFLX + 2]) * inv_dx[1] +
        (face_hi[2][NFLX + 2] - face_lo[2][NFLX + 2]) * inv_dx[2] +
        (face_hi[3][NFLX + 2] - face_lo[3][NFLX + 2]) * inv_dx[3]
    div_up = (face_hi[1][NFLX + 3] - face_lo[1][NFLX + 3]) * inv_dx[1] +
        (face_hi[2][NFLX + 3] - face_lo[2][NFLX + 3]) * inv_dx[2] +
        (face_hi[3][NFLX + 3] - face_lo[3][NFLX + 3]) * inv_dx[3]

    add_old = add_to_old_state(stage)
    base = add_old ? u0 : u
    unew = MVector{NV, FT}(undef)
    is_bad = false

    # Update B1
    s_bx = phys.use_divb_source ? -div_bn * u_plus[1] : z0
    s_by = phys.use_divb_source ? -div_bn * u_plus[2] : z0
    s_bz = phys.use_divb_source ? -div_bn * u_plus[3] : z0
    unew[iBx(Eq)] = base[iBx(Eq)] + dt * (R[iBx(Eq)] + s_bx)
    unew[iBy(Eq)] = base[iBy(Eq)] + dt * (R[iBy(Eq)] + s_by)
    unew[iBz(Eq)] = base[iBz(Eq)] + dt * (R[iBz(Eq)] + s_bz)

    if UsePe
        s_pe = -phys.gamma_e_m1 * u[iPe(Eq)] * div_up
        unew[iPe(Eq)] = max(phys.pe_min, base[iPe(Eq)] + dt * (R[iPe(Eq)] + s_pe))
    end

    # Update each ion fluid conservatively + Lorentz/comoving-E + optional friction
    @inbounds for f in 1:NF
        ir = iFluidRho(Eq, f); imx = iFluidMx(Eq, f); imy = iFluidMy(Eq, f); imz = iFluidMz(Eq, f); ip = iFluidP(Eq, f)
        rho_c = u[ir]
        q_n = rho_c * phys.q_over_m[f]
        ux = w[imx]; uy = w[imy]; uz = w[imz]
        dux = ux - u_plus[1]; duy = uy - u_plus[2]; duz = uz - u_plus[3]

        # Explicit Lorentz + comoving E + friction force
        fx = q_n * (ec_x + duy * bz - duz * by) - phys.collision_rate * rho_c * dux
        fy = q_n * (ec_y + duz * bx - dux * bz) - phys.collision_rate * rho_c * duy
        fz = q_n * (ec_z + dux * by - duy * bx) - phys.collision_rate * rho_c * duz

        # Point-implicit damping factor for stiff gyrofrequency (1 / (1 + (beta*dt*Omega)^2))
        if phys.use_point_implicit
            omega = phys.q_over_m[f] * sqrt(bx * bx + by * by + bz * bz)
            damp = o1 / (o1 + (phys.beta_point_impl * dt * omega)^2)
            fx *= damp; fy *= damp; fz *= damp
        end

        s_en = fx * ux + fy * uy + fz * uz

        rho_n = base[ir] + dt * R[ir]
        if !(rho_n > z0)
            is_bad = true
            rho_n = phys.rho_min
        end
        mx_n = base[imx] + dt * (R[imx] + fx)
        my_n = base[imy] + dt * (R[imy] + fy)
        mz_n = base[imz] + dt * (R[imz] + fz)

        e_base = phys.inv_gamma_m1[f] * base[ip] +
            half * (base[imx]^2 + base[imy]^2 + base[imz]^2) / max(tiny, base[ir])
        e_new = e_base + dt * (R[NV + f] + s_en)
        p_n = phys.gamma_m1[f] * (e_new - half * (mx_n^2 + my_n^2 + mz_n^2) / rho_n)
        if !(p_n > z0)
            is_bad = true
            p_n = phys.p_min
        end

        unew[ir] = rho_n
        unew[imx] = mx_n; unew[imy] = my_n; unew[imz] = mz_n
        unew[ip] = p_n
    end

    if !add_old && stage.i_stage > 1
        c1 = rk_old_weight(FT, stage)
        c2 = o1 - c1
        @inbounds for n in 1:NV
            unew[n] = c1 * u0[n] + c2 * unew[n]
        end
    end

    return SVector{NV, FT}(unew), is_bad
end

@inline function _cell_wave_rate(
        phys::MultiIonPhysics{NF, UsePe, NV, UseB0, BF, FT}, uc::SVector{NV, FT},
        plo::NTuple{3, FT}, dx::NTuple{3, FT},
        inv_dx::NTuple{3, FT}, active::NTuple{3, Bool},
        i::Int, j::Int, k::Int,
    )::FT where {NF, UsePe, NV, UseB0, BF, FT <: AbstractFloat}
    w = cons_to_prim(phys, uc)
    z0 = zero(FT)
    b0 = has_b0(phys) ? eval_b0(phys, cell_center(plo, dx, i, j, k)...) : (z0, z0, z0)
    rate = z0
    active[1] && (rate += _multiion_cmax(phys, w, 1, b0) * inv_dx[1])
    active[2] && (rate += _multiion_cmax(phys, w, 2, b0) * inv_dx[2])
    active[3] && (rate += _multiion_cmax(phys, w, 3, b0) * inv_dx[3])
    return rate
end
