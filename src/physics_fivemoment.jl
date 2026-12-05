# Five-Moment & Six-Moment Multi-Fluid Maxwell Physics (matching FLX FiveMomentPhysics.h)

"""
    FiveMomentPhysics{NF, NV}

Two-fluid (ion + electron, `NF=2`) or `NF`-fluid five-moment plasma coupled to Maxwell's
equations (`Bx, By, Bz, Ex, Ey, Ez, HypB, HypE`) with exact point-implicit Lorentz/current
coupling per cell.
"""
struct FiveMomentPhysics{
        NF, NV, UseB0,
        BF <: Union{Nothing, AbstractMagneticField},
        FT <: AbstractFloat,
    } <: AbstractPhysics{FiveMomentEq{NF}}
    gamma::SVector{NF, FT}
    gamma_m1::SVector{NF, FT}
    inv_gamma_m1::SVector{NF, FT}
    q_over_m::SVector{NF, FT}
    c_light::FT
    c_light2::FT
    hyp_decay::FT
    beta_point_impl::FT
    rho_min::FT
    p_min::FT
    fixed_state::SVector{NV, FT}
    body_state::SVector{NV, FT}
    b0_field::BF
end

function FiveMomentPhysics(
        ::Type{FiveMomentEq{NF}} = FiveMomentEq{2};
        gamma::Union{Real, AbstractVector{<:Real}, Tuple} = 5.0 / 3.0,
        q_over_m::Union{AbstractVector{<:Real}, Tuple} = (1.0, -25.0),
        c_light::Float64 = 10.0,
        hyp_decay::Float64 = 0.1,
        beta_point_impl::Float64 = 1.0,
        rho_min::Float64 = 1.0e-10,
        p_min::Float64 = 1.0e-10,
        fixed_state::Union{Nothing, AbstractVector{<:Real}, Tuple} = nothing,
        body_state::Union{Nothing, AbstractVector{<:Real}, Tuple} = nothing,
        b0_field::BF = nothing,
    ) where {NF, BF <: Union{Nothing, AbstractMagneticField}}
    Eq = FiveMomentEq{NF}
    nv = nvar(Eq)
    g_vec = gamma isa Real ? SVector{NF, Float64}(ntuple(_ -> Float64(gamma), NF)) : SVector{NF, Float64}(gamma)
    gm1 = g_vec .- 1.0
    igm1 = 1.0 ./ gm1
    qm = SVector{NF, Float64}(q_over_m)
    fs = if fixed_state === nothing
        fs_m = MVector{nv, Float64}(ntuple(_ -> 0.0, Val(nv)))
        for f in 1:NF
            fs_m[iFluidRho(Eq, f)] = 1.0
            fs_m[iFluidP(Eq, f)] = 0.1
        end
        SVector{nv, Float64}(fs_m)
    else
        SVector{nv, Float64}(fixed_state)
    end
    bs = body_state === nothing ? fs : SVector{nv, Float64}(body_state)
    use_b0 = b0_field !== nothing
    return FiveMomentPhysics{NF, nv, use_b0, BF, Float64}(
        g_vec, gm1, igm1, qm, c_light, c_light * c_light,
        hyp_decay, beta_point_impl, rho_min, p_min, fs, bs, b0_field,
    )
end

@inline _to_precision(
    ::Type{FT}, phys::FiveMomentPhysics{NF, NV, UseB0, BF, FT},
) where {NF, NV, UseB0, BF, FT <: AbstractFloat} = phys

@inline function _to_precision(
        ::Type{FT}, phys::FiveMomentPhysics{NF, NV, UseB0, BF},
    ) where {NF, NV, UseB0, BF, FT <: AbstractFloat}
    return FiveMomentPhysics{NF, NV, UseB0, BF, FT}(
        SVector{NF, FT}(phys.gamma),
        SVector{NF, FT}(phys.gamma_m1),
        SVector{NF, FT}(phys.inv_gamma_m1),
        SVector{NF, FT}(phys.q_over_m),
        FT(phys.c_light),
        FT(phys.c_light2),
        FT(phys.hyp_decay),
        FT(phys.beta_point_impl),
        FT(phys.rho_min),
        FT(phys.p_min),
        SVector{NV, FT}(phys.fixed_state),
        SVector{NV, FT}(phys.body_state),
        phys.b0_field,
    )
end

@inline nface_comp(::FiveMomentPhysics{NF}) where {NF} = nflux(FiveMomentEq{NF}) + 1
@inline icmax(::FiveMomentPhysics{NF}) where {NF} = nflux(FiveMomentEq{NF}) + 1
@inline has_b0(::FiveMomentPhysics{NF, NV, UseB0}) where {NF, NV, UseB0} = UseB0
@inline has_after_step(::FiveMomentPhysics)::Bool = false
@inline eval_b0(
    ::FiveMomentPhysics{NF, NV, false, BF, FT}, ::FT, ::FT, ::FT,
) where {NF, NV, BF, FT <: AbstractFloat} = (zero(FT), zero(FT), zero(FT))

@inline function eval_b0(
        phys::FiveMomentPhysics{NF, NV, true, BF, FT}, x::FT, y::FT, z::FT,
    )::NTuple{3, FT} where {NF, NV, BF <: AbstractMagneticField, FT <: AbstractFloat}
    b = phys.b0_field(x, y, z)
    return (FT(b[1]), FT(b[2]), FT(b[3]))
end

@inline function cons_to_prim(
        ::FiveMomentPhysics{NF, NV, UseB0, BF, FT}, u::SVector{NV, FT},
    )::SVector{NV, FT} where {NF, NV, UseB0, BF, FT <: AbstractFloat}
    Eq = FiveMomentEq{NF}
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
        ::FiveMomentPhysics{NF, NV, UseB0, BF, FT}, w::SVector{NV, FT},
    )::SVector{NV, FT} where {NF, NV, UseB0, BF, FT <: AbstractFloat}
    Eq = FiveMomentEq{NF}
    u = MVector{NV, FT}(w)
    @inbounds for f in 1:NF
        rho = w[iFluidRho(Eq, f)]
        u[iFluidMx(Eq, f)] = rho * w[iFluidMx(Eq, f)]
        u[iFluidMy(Eq, f)] = rho * w[iFluidMy(Eq, f)]
        u[iFluidMz(Eq, f)] = rho * w[iFluidMz(Eq, f)]
    end
    return SVector{NV, FT}(u)
end

@inline _fixed_boundary_cons(phys::FiveMomentPhysics) = prim_to_cons_state(phys, phys.fixed_state)
@inline _body_cons_state(phys::FiveMomentPhysics) = prim_to_cons_state(phys, phys.body_state)

@inline function _reflect_sign(::Type{FiveMomentEq{NF}}, dir::Int, n::Int)::Float64 where {NF}
    Eq = FiveMomentEq{NF}
    for f in 1:NF
        (n == iFluidMx(Eq, f) + dir - 1) && return -1.0
    end
    (n == iBx(Eq) + dir - 1) && return -1.0
    if n >= iEx(Eq) && n <= iEz(Eq)
        return (n == iEx(Eq) + dir - 1) ? 1.0 : -1.0
    end
    (n == iHypE(Eq)) && return -1.0
    return 1.0
end

@inline function _fivemom_phys_flux(
        phys::FiveMomentPhysics{NF, NV, UseB0, BF, FT}, w::SVector{NV, FT}, dir::Int,
    ) where {NF, NV, UseB0, BF, FT <: AbstractFloat}
    Eq = FiveMomentEq{NF}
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
        U[iFluidMx(Eq, f)] = rho * ux; U[iFluidMy(Eq, f)] = rho * uy; U[iFluidMz(Eq, f)] = rho * uz
        e_hd = phys.inv_gamma_m1[f] * p + half * rho * (ux * ux + uy * uy + uz * uz)
        U[NV + f] = e_hd

        F[iFluidRho(Eq, f)] = rho * un
        F[iFluidMx(Eq, f)] = rho * ux * un + p * nx
        F[iFluidMy(Eq, f)] = rho * uy * un + p * ny
        F[iFluidMz(Eq, f)] = rho * uz * un + p * nz
        F[iFluidP(Eq, f)] = p * un
        F[NV + f] = (e_hd + p) * un
    end

    # Maxwell + GLM fluxes: ∂B/∂t + ∇×E + ∇(c HypB) = 0, ∂E/∂t - c^2 ∇×B + c^2 ∇(HypE) = -c^2 J
    bx = w[iBx(Eq)]; by = w[iBy(Eq)]; bz = w[iBz(Eq)]
    ex = w[iEx(Eq)]; ey = w[iEy(Eq)]; ez = w[iEz(Eq)]
    hb = w[iHypB(Eq)]; he = w[iHypE(Eq)]
    c = phys.c_light; c2 = phys.c_light2

    # n × E
    F[iBx(Eq)] = ny * ez - nz * ey + c * nx * hb
    F[iBy(Eq)] = nz * ex - nx * ez + c * ny * hb
    F[iBz(Eq)] = nx * ey - ny * ex + c * nz * hb
    # -c^2 (n × B)
    F[iEx(Eq)] = -c2 * (ny * bz - nz * by) + c2 * nx * he
    F[iEy(Eq)] = -c2 * (nz * bx - nx * bz) + c2 * ny * he
    F[iEz(Eq)] = -c2 * (nx * by - ny * bx) + c2 * nz * he
    # GLM scalars
    bn = dir == 1 ? bx : (dir == 2 ? by : bz)
    en = dir == 1 ? ex : (dir == 2 ? ey : ez)
    F[iHypB(Eq)] = c * bn
    F[iHypE(Eq)] = en

    return SVector{NFLX, FT}(F), SVector{NFLX, FT}(U)
end

@inline function face_flux(
        phys::FiveMomentPhysics{NF, NV, UseB0, BF, FT}, ::AbstractFluxScheme,
        wL::SVector{NV, FT}, wR::SVector{NV, FT},
        dir::Int, ::NTuple{3, FT},
    ) where {NF, NV, UseB0, BF, FT <: AbstractFloat}
    Eq = FiveMomentEq{NF}
    NFLX = nflux(Eq)
    NFC = NFLX + 1
    z0 = zero(FT)
    half = FT(0.5)
    tiny = FT === Float64 ? 1.0e-30 : FT(1.0e-20)

    fL, uL = _fivemom_phys_flux(phys, wL, dir)
    fR, uR = _fivemom_phys_flux(phys, wR, dir)

    # Fluid wave speed vs speed of light
    c_fluid = z0
    @inbounds for f in 1:NF
        for w in (wL, wR)
            rho = max(tiny, w[iFluidRho(Eq, f)])
            cs = sqrt(phys.gamma[f] * max(z0, w[iFluidP(Eq, f)]) / rho)
            un = dir == 1 ? w[iFluidMx(Eq, f)] : (dir == 2 ? w[iFluidMy(Eq, f)] : w[iFluidMz(Eq, f)])
            c = abs(un) + cs
            c > c_fluid && (c_fluid = c)
        end
    end
    c_em = max(phys.c_light, c_fluid)

    out = MVector{NFC, FT}(undef)
    # Use c_fluid for fluid variables, c_em for EM fields
    i_b = iBx(Eq)
    @inbounds for n in 1:NFLX
        c_n = (n >= i_b && n <= NV) ? c_em : c_fluid
        out[n] = half * (fL[n] + fR[n] - c_n * (uR[n] - uL[n]))
    end
    out[NFC] = c_em
    return SVector{NFC, FT}(out)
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

@inline function update_cell(
        phys::FiveMomentPhysics{NF, NV, UseB0, BF, FT},
        u0::SVector{NV, FT}, u::SVector{NV, FT}, R::SVector{NFLX, FT},
        ::NTuple{3, SVector{NFC, FT}}, ::NTuple{3, SVector{NFC, FT}},
        ::NTuple{3, FT}, xyz::NTuple{3, FT},
        dt::FT, stage::StageInfo,
    )::Tuple{SVector{NV, FT}, Bool} where {NF, NV, UseB0, BF, FT <: AbstractFloat, NFLX, NFC}
    Eq = FiveMomentEq{NF}
    z0 = zero(FT)
    o1 = one(FT)
    half = FT(0.5)
    tiny = FT === Float64 ? 1.0e-30 : FT(1.0e-20)
    add_old = add_to_old_state(stage)
    base = add_old ? u0 : u
    unew = MVector{NV, FT}(undef)
    is_bad = false

    # 1. Explicit hyperbolic update
    @inbounds for n in 1:NV
        unew[n] = base[n] + dt * R[n]
    end
    # Charge density source for HypE: ∂HypE/∂t + ∇·E = c^2 ρ_q
    rho_q = z0
    @inbounds for f in 1:NF
        rho_q += phys.q_over_m[f] * u[iFluidRho(Eq, f)]
    end
    unew[iHypE(Eq)] += dt * phys.c_light2 * rho_q

    # 2. Exact point-implicit update for coupled (M_1..M_NF, E) linear system:
    #    dM_f/dt = (q/m)_f * (rho_f E + M_f × (B1 + B0))
    #    dE/dt   = -c^2 * sum_f (q/m)_f M_f
    # Solved analytically via exact block-Schur complement (zero allocation, O(NF))
    b0 = eval_b0(phys, xyz[1], xyz[2], xyz[3])
    bx = u[iBx(Eq)] + b0[1]; by = u[iBy(Eq)] + b0[2]; bz = u[iBz(Eq)] + b0[3]
    bdt = phys.beta_point_impl * dt
    rho_v = MVector{NF, FT}(undef)
    rhs_mx = MVector{NF, FT}(undef)
    rhs_my = MVector{NF, FT}(undef)
    rhs_mz = MVector{NF, FT}(undef)
    @inbounds for f in 1:NF
        rho_v[f] = max(phys.rho_min, unew[iFluidRho(Eq, f)])
        rhs_mx[f] = unew[iFluidMx(Eq, f)]
        rhs_my[f] = unew[iFluidMy(Eq, f)]
        rhs_mz[f] = unew[iFluidMz(Eq, f)]
    end

    sol_mx, sol_my, sol_mz, (ex_n, ey_n, ez_n) = _solve_lorentz_e_system(
        bx, by, bz, phys.q_over_m, SVector{NF, FT}(rho_v),
        SVector{NF, FT}(rhs_mx), SVector{NF, FT}(rhs_my), SVector{NF, FT}(rhs_mz),
        unew[iEx(Eq)], unew[iEy(Eq)], unew[iEz(Eq)],
        bdt, phys.c_light2,
    )

    # Write back solved momenta & E, and update pressures from conservative energies + work q/m M·E
    unew[iEx(Eq)] = ex_n; unew[iEy(Eq)] = ey_n; unew[iEz(Eq)] = ez_n

    @inbounds for f in 1:NF
        ir = iFluidRho(Eq, f); imx = iFluidMx(Eq, f); imy = iFluidMy(Eq, f); imz = iFluidMz(Eq, f); ip = iFluidP(Eq, f)
        rho_n = unew[ir]
        if !(rho_n > z0)
            is_bad = true; rho_n = phys.rho_min; unew[ir] = rho_n
        end
        mx_n = sol_mx[f]; my_n = sol_my[f]; mz_n = sol_mz[f]
        unew[imx] = mx_n; unew[imy] = my_n; unew[imz] = mz_n

        work = phys.q_over_m[f] * (mx_n * ex_n + my_n * ey_n + mz_n * ez_n)
        e_base = phys.inv_gamma_m1[f] * base[ip] +
            half * (base[imx]^2 + base[imy]^2 + base[imz]^2) / max(tiny, base[ir])
        e_new = e_base + dt * (R[NV + f] + work)
        p_n = phys.gamma_m1[f] * (e_new - half * (mx_n^2 + my_n^2 + mz_n^2) / rho_n)
        if !(p_n > z0)
            is_bad = true; p_n = phys.p_min
        end
        unew[ip] = p_n
    end

    if !add_old && stage.i_stage > 1
        c1 = rk_old_weight(FT, stage)
        c2 = o1 - c1
        @inbounds for f in 1:NF
            ir = iFluidRho(Eq, f); imx = iFluidMx(Eq, f); imy = iFluidMy(Eq, f); imz = iFluidMz(Eq, f); ip = iFluidP(Eq, f)
            e0_f = phys.inv_gamma_m1[f] * u0[ip] + half * (u0[imx]^2 + u0[imy]^2 + u0[imz]^2) / max(tiny, u0[ir])
            e1_f = phys.inv_gamma_m1[f] * unew[ip] + half * (unew[imx]^2 + unew[imy]^2 + unew[imz]^2) / max(tiny, unew[ir])
            rho_c = c1 * u0[ir] + c2 * unew[ir]
            if !(rho_c > z0)
                is_bad = true
                rho_c = phys.rho_min
            elseif phys.rho_min >= z0 && rho_c < phys.rho_min
                rho_c = phys.rho_min
            end
            mx_c = c1 * u0[imx] + c2 * unew[imx]
            my_c = c1 * u0[imy] + c2 * unew[imy]
            mz_c = c1 * u0[imz] + c2 * unew[imz]
            e_c = c1 * e0_f + c2 * e1_f
            unew[ir] = rho_c
            unew[imx] = mx_c; unew[imy] = my_c; unew[imz] = mz_c
            p_c = phys.gamma_m1[f] * (e_c - half * (mx_c * mx_c + my_c * my_c + mz_c * mz_c) / rho_c)
            if !(p_c > z0)
                is_bad = true
                p_c = phys.p_min
            elseif phys.p_min >= z0 && p_c < phys.p_min
                p_c = phys.p_min
            end
            unew[ip] = p_c
        end
        @inbounds for n in iBx(Eq):iHypE(Eq)
            unew[n] = c1 * u0[n] + c2 * unew[n]
        end
    end

    if stage.i_stage == stage.n_stage && phys.hyp_decay > z0
        dec = exp(-dt * phys.c_light * phys.hyp_decay)
        unew[iHypB(Eq)] *= dec
        unew[iHypE(Eq)] *= dec
    end

    return SVector{NV, FT}(unew), is_bad
end

@inline function _cell_wave_rate(
        phys::FiveMomentPhysics{NF, NV, UseB0, BF, FT}, uc::SVector{NV, FT},
        ::NTuple{3, FT}, ::NTuple{3, FT},
        inv_dx::NTuple{3, FT}, active::NTuple{3, Bool},
        ::Int, ::Int, ::Int,
    )::FT where {NF, NV, UseB0, BF, FT <: AbstractFloat}
    Eq = FiveMomentEq{NF}
    w = cons_to_prim(phys, uc)
    z0 = zero(FT)
    rate = z0
    tiny = FT === Float64 ? 1.0e-30 : FT(1.0e-20)
    @inbounds for d in 1:3
        active[d] || continue
        c_d = phys.c_light
        for f in 1:NF
            rho = max(tiny, w[iFluidRho(Eq, f)])
            un = w[iFluidMx(Eq, f) + d - 1]
            cs = sqrt(max(z0, phys.gamma[f] * w[iFluidP(Eq, f)] / rho))
            cf = abs(un) + cs
            cf > c_d && (c_d = cf)
        end
        rate += c_d * inv_dx[d]
    end
    return rate
end
