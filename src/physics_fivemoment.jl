# Five-Moment & Six-Moment Multi-Fluid Maxwell Physics (matching FLX FiveMomentPhysics.h)

"""
    FiveMomentPhysics{NF, NV}

Two-fluid (ion + electron, `NF=2`) or `NF`-fluid five-moment plasma coupled to Maxwell's
equations (`Bx, By, Bz, Ex, Ey, Ez, HypB, HypE`) with exact point-implicit Lorentz/current
coupling per cell. `hyp_e_decay` can be set independently of `hyp_decay` (see
[`glm_hyp_e_decay`](@ref) to critically damp the `HypE`–Langmuir resonance at `k = 1 / d_e`).
"""
struct FiveMomentPhysics{
        NF, NV, UseB0,
        BF <: Union{Nothing, AbstractMagneticField},
        FT <: AbstractFloat,
    } <: AbstractMomentMaxwellPhysics{FiveMomentEq{NF}, UseB0, FT}
    gamma::SVector{NF, FT}
    gamma_m1::SVector{NF, FT}
    inv_gamma_m1::SVector{NF, FT}
    q_over_m::SVector{NF, FT}
    c_light::FT
    c_light2::FT
    hyp_decay::FT
    hyp_e_decay::FT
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
        hyp_e_decay::Union{Nothing, Float64} = nothing,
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
    he_dec = hyp_e_decay === nothing ? hyp_decay : hyp_e_decay
    return FiveMomentPhysics{NF, nv, use_b0, BF, Float64}(
        g_vec, gm1, igm1, qm, c_light, c_light * c_light,
        hyp_decay, he_dec, beta_point_impl, rho_min, p_min, fs, bs, b0_field,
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
        FT(phys.hyp_e_decay),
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
@inline needs_face_aux(::FiveMomentPhysics)::Bool = false
@inline has_after_step(::FiveMomentPhysics)::Bool = false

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

    _glm_maxwell_flux!(F, Eq, w, phys.c_light, phys.c_light2, dir)

    return SVector{NFLX, FT}(F), SVector{NFLX, FT}(U)
end

@inline function face_flux(
        phys::FiveMomentPhysics{NF, NV, UseB0, BF, FT}, ::Flx,
        wL::SVector{NV, FT}, wR::SVector{NV, FT},
        dir::Int, ::NTuple{3, FT},
    ) where {NF, NV, UseB0, BF, FT <: AbstractFloat, Flx <: AbstractFluxScheme}
    Eq = FiveMomentEq{NF}
    NFLX = nflux(Eq)
    NFC = NFLX + 1
    z0 = zero(FT)
    o1 = one(FT)
    half = FT(0.5)
    tiny = FT === Float64 ? 1.0e-30 : FT(1.0e-20)

    fL, uL = _fivemom_phys_flux(phys, wL, dir)
    fR, uR = _fivemom_phys_flux(phys, wR, dir)

    out = MVector{NFC, FT}(undef)
    c_max_fluid = z0

    @inbounds for f in 1:NF
        iu_d = iFluidMx(Eq, f) + dir - 1
        unL = wL[iu_d]; unR = wR[iu_d]
        rhoL = max(tiny, wL[iFluidRho(Eq, f)])
        rhoR = max(tiny, wR[iFluidRho(Eq, f)])
        csL = sqrt(phys.gamma[f] * max(z0, wL[iFluidP(Eq, f)]) / rhoL)
        csR = sqrt(phys.gamma[f] * max(z0, wR[iFluidP(Eq, f)]) / rhoR)
        c_f = max(abs(unL) + csL, abs(unR) + csR)
        c_f > c_max_fluid && (c_max_fluid = c_f)

        idx0 = iFluidRho(Eq, f)
        idx1 = iFluidP(Eq, f)
        ie = NV + f

        if Flx === LindeFlux
            sL = min(z0, unL - csL, unR - csR)
            sR = max(z0, unL + csL, unR + csR)
            denom = sR - sL
            w_l = denom > z0 ? sR / denom : half
            w_r = o1 - w_l
            diff = sR * w_r
            for n in idx0:idx1
                out[n] = w_r * fR[n] + w_l * fL[n] - diff * (uR[n] - uL[n])
            end
            out[ie] = w_r * fR[ie] + w_l * fL[ie] - diff * (uR[ie] - uL[ie])
        else
            for n in idx0:idx1
                out[n] = half * (fL[n] + fR[n] - c_f * (uR[n] - uL[n]))
            end
            out[ie] = half * (fL[ie] + fR[ie] - c_f * (uR[ie] - uL[ie]))
        end
    end

    c_em = max(phys.c_light, c_max_fluid)
    @inbounds for n in iBx(Eq):iHypE(Eq)
        out[n] = half * (fL[n] + fR[n] - c_em * (uR[n] - uL[n]))
    end
    out[NFC] = c_em
    return SVector{NFC, FT}(out)
end

@inline function update_cell(
        phys::FiveMomentPhysics{NF, NV, UseB0, BF, FT},
        u0::SVector{NV, FT}, u::SVector{NV, FT}, R::SVector{NFLX, FT},
        ::NTuple{3, SVector{NFC, FT}}, ::NTuple{3, SVector{NFC, FT}},
        ::NTuple{3, FT}, xyz::NTuple{3, FT},
        dt::FT, stage::StageInfo, decay = nothing,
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
    rho_floor = phys.rho_min > z0 ? phys.rho_min : tiny
    p_floor = phys.p_min > z0 ? phys.p_min : tiny

    # 1. Explicit hyperbolic update
    @inbounds for n in 1:NV
        unew[n] = base[n] + dt * R[n]
    end
    # Charge density source for symmetric GLM HypE: ∂HypE/∂t + c ∇·E = c^3 ρ_q
    rho_q = z0
    @inbounds for f in 1:NF
        rho_q += phys.q_over_m[f] * u[iFluidRho(Eq, f)]
    end
    unew[iHypE(Eq)] += dt * phys.c_light * phys.c_light2 * rho_q

    # Enforce density floor & compute explicit fluid energies before point-implicit step
    e_expl = MVector{NF, FT}(undef)
    @inbounds for f in 1:NF
        ir = iFluidRho(Eq, f); imx = iFluidMx(Eq, f); imy = iFluidMy(Eq, f); imz = iFluidMz(Eq, f); ip = iFluidP(Eq, f)
        if !(unew[ir] > z0)
            is_bad = true
            unew[ir] = rho_floor
        elseif phys.rho_min >= z0 && unew[ir] < phys.rho_min
            unew[ir] = rho_floor
        end
        e_base = phys.inv_gamma_m1[f] * base[ip] +
            half * (base[imx]^2 + base[imy]^2 + base[imz]^2) / max(tiny, base[ir])
        e_expl[f] = e_base + dt * R[NV + f]
    end

    # 2. Exact theta-method point-implicit update for coupled (M_1..M_NF, E) linear system:
    #    dM_f/dt = (q/m)_f * (rho_f E + M_f × (B1 + B0))
    #    dE/dt   = -c^2 * sum_f (q/m)_f M_f
    # Solved analytically via exact block-Schur complement (zero allocation, O(NF))
    b0 = eval_b0(phys, xyz[1], xyz[2], xyz[3])
    beta_stage = (!stage.is_time_accurate || (stage.is_half_step && stage.n_stage == 2 && stage.i_stage == 1)) ? o1 : phys.beta_point_impl
    bx = unew[iBx(Eq)] + b0[1]; by = unew[iBy(Eq)] + b0[2]; bz = unew[iBz(Eq)] + b0[3]
    bdt = beta_stage * dt

    ex0 = base[iEx(Eq)]; ey0 = base[iEy(Eq)]; ez0 = base[iEz(Eq)]
    jx0 = z0; jy0 = z0; jz0 = z0
    rho_v = MVector{NF, FT}(undef)
    rhs_mx = MVector{NF, FT}(undef)
    rhs_my = MVector{NF, FT}(undef)
    rhs_mz = MVector{NF, FT}(undef)
    @inbounds for f in 1:NF
        imx = iFluidMx(Eq, f); imy = iFluidMy(Eq, f); imz = iFluidMz(Eq, f)
        qm = phys.q_over_m[f]
        rho_f = unew[iFluidRho(Eq, f)]
        rho_v[f] = rho_f
        mx0 = base[imx]; my0 = base[imy]; mz0 = base[imz]

        sx0 = qm * (rho_f * ex0 + my0 * bz - mz0 * by)
        sy0 = qm * (rho_f * ey0 + mz0 * bx - mx0 * bz)
        sz0 = qm * (rho_f * ez0 + mx0 * by - my0 * bx)
        rhs_mx[f] = (unew[imx] - mx0) + dt * sx0
        rhs_my[f] = (unew[imy] - my0) + dt * sy0
        rhs_mz[f] = (unew[imz] - mz0) + dt * sz0

        jx0 += qm * mx0; jy0 += qm * my0; jz0 += qm * mz0
    end

    dmx, dmy, dmz, (dex, dey, dez) = _solve_lorentz_e_system(
        bx, by, bz, phys.q_over_m, SVector{NF, FT}(rho_v),
        SVector{NF, FT}(rhs_mx), SVector{NF, FT}(rhs_my), SVector{NF, FT}(rhs_mz),
        (unew[iEx(Eq)] - ex0) - dt * phys.c_light2 * jx0,
        (unew[iEy(Eq)] - ey0) - dt * phys.c_light2 * jy0,
        (unew[iEz(Eq)] - ez0) - dt * phys.c_light2 * jz0,
        bdt, phys.c_light2,
    )

    # Write back solved momenta & E, and update pressures from conservative energies + work q/m M_bar·E_bar
    ex_n = ex0 + dex
    ey_n = ey0 + dey
    ez_n = ez0 + dez
    unew[iEx(Eq)] = ex_n; unew[iEy(Eq)] = ey_n; unew[iEz(Eq)] = ez_n

    om_b = o1 - beta_stage
    ex_bar = om_b * ex0 + beta_stage * ex_n
    ey_bar = om_b * ey0 + beta_stage * ey_n
    ez_bar = om_b * ez0 + beta_stage * ez_n

    @inbounds for f in 1:NF
        ir = iFluidRho(Eq, f); imx = iFluidMx(Eq, f); imy = iFluidMy(Eq, f); imz = iFluidMz(Eq, f); ip = iFluidP(Eq, f)
        mx0 = base[imx]; my0 = base[imy]; mz0 = base[imz]
        mx_n = mx0 + dmx[f]
        my_n = my0 + dmy[f]
        mz_n = mz0 + dmz[f]
        unew[imx] = mx_n; unew[imy] = my_n; unew[imz] = mz_n

        mx_bar = om_b * mx0 + beta_stage * mx_n
        my_bar = om_b * my0 + beta_stage * my_n
        mz_bar = om_b * mz0 + beta_stage * mz_n
        work = phys.q_over_m[f] * (mx_bar * ex_bar + my_bar * ey_bar + mz_bar * ez_bar)
        e_new = e_expl[f] + dt * work
        p_n = phys.gamma_m1[f] * (e_new - half * (mx_n * mx_n + my_n * my_n + mz_n * mz_n) / unew[ir])
        if !(p_n > z0)
            is_bad = true
            p_n = p_floor
        elseif phys.p_min >= z0 && p_n < phys.p_min
            p_n = p_floor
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

    if stage.i_stage == stage.n_stage
        if phys.hyp_decay > z0
            unew[iHypB(Eq)] *= decay === nothing ? exp(-dt * phys.c_light * phys.hyp_decay) : decay[1]
        end
        if phys.hyp_e_decay > z0
            unew[iHypE(Eq)] *= decay === nothing ? exp(-dt * phys.c_light * phys.hyp_e_decay) : decay[2]
        end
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
