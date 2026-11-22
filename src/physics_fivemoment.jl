# Five-Moment & Six-Moment Multi-Fluid Maxwell Physics (matching FLX FiveMomentPhysics.h)

"""
    FiveMomentPhysics{NF, NV}

Two-fluid (ion + electron, `NF=2`) or `NF`-fluid five-moment plasma coupled to Maxwell's
equations (`Bx, By, Bz, Ex, Ey, Ez, HypB, HypE`) with exact point-implicit Lorentz/current
coupling per cell.
"""
struct FiveMomentPhysics{NF, NV} <: AbstractPhysics{FiveMomentEq{NF}}
    gamma::SVector{NF, Float64}
    gamma_m1::SVector{NF, Float64}
    inv_gamma_m1::SVector{NF, Float64}
    q_over_m::SVector{NF, Float64}
    c_light::Float64
    c_light2::Float64
    hyp_decay::Float64
    beta_point_impl::Float64
    rho_min::Float64
    p_min::Float64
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
    ) where {NF}
    nv = nvar(FiveMomentEq{NF})
    g_vec = gamma isa Real ? SVector{NF, Float64}(ntuple(_ -> Float64(gamma), NF)) : SVector{NF, Float64}(gamma)
    gm1 = g_vec .- 1.0
    igm1 = 1.0 ./ gm1
    qm = SVector{NF, Float64}(q_over_m)
    return FiveMomentPhysics{NF, nv}(
        g_vec, gm1, igm1, qm, c_light, c_light * c_light,
        hyp_decay, beta_point_impl, rho_min, p_min,
    )
end

@inline nface_comp(::FiveMomentPhysics{NF}) where {NF} = nflux(FiveMomentEq{NF}) + 1
@inline icmax(::FiveMomentPhysics{NF}) where {NF} = nflux(FiveMomentEq{NF}) + 1
@inline has_b0(::FiveMomentPhysics)::Bool = false
@inline has_after_step(::FiveMomentPhysics)::Bool = false
@inline eval_b0(::FiveMomentPhysics, x::Float64, y::Float64, z::Float64)::NTuple{3, Float64} = (0.0, 0.0, 0.0)

@inline function cons_to_prim(::FiveMomentPhysics{NF, NV}, u::SVector{NV, Float64})::SVector{NV, Float64} where {NF, NV}
    Eq = FiveMomentEq{NF}
    w = MVector{NV, Float64}(u)
    @inbounds for f in 1:NF
        inv_r = 1.0 / max(1.0e-30, u[iFluidRho(Eq, f)])
        w[iFluidMx(Eq, f)] = u[iFluidMx(Eq, f)] * inv_r
        w[iFluidMy(Eq, f)] = u[iFluidMy(Eq, f)] * inv_r
        w[iFluidMz(Eq, f)] = u[iFluidMz(Eq, f)] * inv_r
    end
    return SVector{NV, Float64}(w)
end

@inline function prim_to_cons_state(::FiveMomentPhysics{NF, NV}, w::SVector{NV, Float64})::SVector{NV, Float64} where {NF, NV}
    Eq = FiveMomentEq{NF}
    u = MVector{NV, Float64}(w)
    @inbounds for f in 1:NF
        rho = w[iFluidRho(Eq, f)]
        u[iFluidMx(Eq, f)] = rho * w[iFluidMx(Eq, f)]
        u[iFluidMy(Eq, f)] = rho * w[iFluidMy(Eq, f)]
        u[iFluidMz(Eq, f)] = rho * w[iFluidMz(Eq, f)]
    end
    return SVector{NV, Float64}(u)
end

@inline function _fixed_boundary_cons(::FiveMomentPhysics{NF, NV}) where {NF, NV}
    return SVector{NV, Float64}(ntuple(_ -> 0.0, Val(NV)))
end
@inline _body_cons_state(phys::FiveMomentPhysics) = _fixed_boundary_cons(phys)

@inline function _reflect_sign(::Type{FiveMomentEq{NF}}, dir::Int, n::Int)::Float64 where {NF}
    Eq = FiveMomentEq{NF}
    for f in 1:NF
        (n == iFluidMx(Eq, f) + dir - 1) && return -1.0
    end
    (n == iBx(Eq) + dir - 1) && return -1.0
    return 1.0
end

@inline function _fivemom_phys_flux(phys::FiveMomentPhysics{NF, NV}, w::SVector{NV, Float64}, dir::Int) where {NF, NV}
    Eq = FiveMomentEq{NF}
    NFLX = nflux(Eq)
    F = MVector{NFLX, Float64}(undef)
    U = MVector{NFLX, Float64}(undef)
    fill!(F, 0.0)
    @inbounds for n in 1:NV
        U[n] = w[n]
    end

    nx = dir == 1 ? 1.0 : 0.0
    ny = dir == 2 ? 1.0 : 0.0
    nz = dir == 3 ? 1.0 : 0.0

    @inbounds for f in 1:NF
        rho = w[iFluidRho(Eq, f)]
        ux = w[iFluidMx(Eq, f)]; uy = w[iFluidMy(Eq, f)]; uz = w[iFluidMz(Eq, f)]
        p = w[iFluidP(Eq, f)]
        un = dir == 1 ? ux : (dir == 2 ? uy : uz)
        U[iFluidMx(Eq, f)] = rho * ux; U[iFluidMy(Eq, f)] = rho * uy; U[iFluidMz(Eq, f)] = rho * uz
        e_hd = phys.inv_gamma_m1[f] * p + 0.5 * rho * (ux * ux + uy * uy + uz * uz)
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

    return SVector{NFLX, Float64}(F), SVector{NFLX, Float64}(U)
end

@inline function face_flux(
        phys::FiveMomentPhysics{NF, NV}, ::AbstractFluxScheme,
        wL::SVector{NV, Float64}, wR::SVector{NV, Float64},
        dir::Int, ::NTuple{3, Float64},
    ) where {NF, NV}
    Eq = FiveMomentEq{NF}
    NFLX = nflux(Eq)
    NFC = NFLX + 1

    fL, uL = _fivemom_phys_flux(phys, wL, dir)
    fR, uR = _fivemom_phys_flux(phys, wR, dir)

    # Fluid wave speed vs speed of light
    c_fluid = 0.0
    @inbounds for f in 1:NF
        for w in (wL, wR)
            rho = max(1.0e-30, w[iFluidRho(Eq, f)])
            cs = sqrt(phys.gamma[f] * max(0.0, w[iFluidP(Eq, f)]) / rho)
            un = dir == 1 ? w[iFluidMx(Eq, f)] : (dir == 2 ? w[iFluidMy(Eq, f)] : w[iFluidMz(Eq, f)])
            c = abs(un) + cs
            c > c_fluid && (c_fluid = c)
        end
    end
    c_em = max(phys.c_light, c_fluid)

    out = MVector{NFC, Float64}(undef)
    # Use c_fluid for fluid variables, c_em for EM fields
    i_b = iBx(Eq)
    @inbounds for n in 1:NFLX
        c_n = (n >= i_b && n <= NV) ? c_em : c_fluid
        out[n] = 0.5 * (fL[n] + fR[n] - c_n * (uR[n] - uL[n]))
    end
    out[NFC] = c_em
    return SVector{NFC, Float64}(out)
end

@inline function update_cell(
        phys::FiveMomentPhysics{NF, NV},
        u0::SVector{NV, Float64}, u::SVector{NV, Float64}, R::SVector{NFLX, Float64},
        ::NTuple{3, SVector{NFC, Float64}}, ::NTuple{3, SVector{NFC, Float64}},
        ::NTuple{3, Float64}, ::NTuple{3, Float64},
        dt::Float64, stage::StageInfo,
    )::Tuple{SVector{NV, Float64}, Bool} where {NF, NV, NFLX, NFC}
    Eq = FiveMomentEq{NF}
    add_old = add_to_old_state(stage)
    base = add_old ? u0 : u
    unew = MVector{NV, Float64}(undef)
    is_bad = false

    # 1. Explicit hyperbolic update
    @inbounds for n in 1:NV
        unew[n] = base[n] + dt * R[n]
    end
    # Charge density source for HypE: ∂HypE/∂t + ∇·E = ρ_q
    rho_q = 0.0
    @inbounds for f in 1:NF
        rho_q += phys.q_over_m[f] * u[iFluidRho(Eq, f)]
    end
    unew[iHypE(Eq)] += dt * rho_q

    # 2. Exact point-implicit update for coupled (M_1..M_NF, E) linear system:
    #    dM_f/dt = (q/m)_f * (rho_f E + M_f × B)
    #    dE/dt   = -c^2 * sum_f (q/m)_f M_f
    # Solved via (3*NF + 3) × (3*NF + 3) SMatrix linear solve (stack-allocated, zero alloc!)
    bx = u[iBx(Eq)]; by = u[iBy(Eq)]; bz = u[iBz(Eq)]
    Nsys = 3 * NF + 3
    A = MMatrix{Nsys, Nsys, Float64}(I)
    rhs = MVector{Nsys, Float64}(undef)
    bdt = phys.beta_point_impl * dt
    ie_off = 3 * NF

    # Fill RHS with explicit-updated momenta and E
    @inbounds for f in 1:NF
        off = 3 * (f - 1)
        rhs[off + 1] = unew[iFluidMx(Eq, f)]
        rhs[off + 2] = unew[iFluidMy(Eq, f)]
        rhs[off + 3] = unew[iFluidMz(Eq, f)]
        qm = phys.q_over_m[f]
        rho_f = max(phys.rho_min, unew[iFluidRho(Eq, f)])
        # -bdt * qm * (M_f × B)
        # (M × B)_x = My*Bz - Mz*By, etc.
        a = bdt * qm
        A[off + 1, off + 2] -= a * bz; A[off + 1, off + 3] += a * by
        A[off + 2, off + 1] += a * bz; A[off + 2, off + 3] -= a * bx
        A[off + 3, off + 1] -= a * by; A[off + 3, off + 2] += a * bx
        # -bdt * qm * rho_f * E
        ae = bdt * qm * rho_f
        A[off + 1, ie_off + 1] -= ae
        A[off + 2, ie_off + 2] -= ae
        A[off + 3, ie_off + 3] -= ae
        # +bdt * c^2 * qm * M_f in E equation
        aj = bdt * phys.c_light2 * qm
        A[ie_off + 1, off + 1] += aj
        A[ie_off + 2, off + 2] += aj
        A[ie_off + 3, off + 3] += aj
    end
    rhs[ie_off + 1] = unew[iEx(Eq)]
    rhs[ie_off + 2] = unew[iEy(Eq)]
    rhs[ie_off + 3] = unew[iEz(Eq)]

    sol = SMatrix{Nsys, Nsys, Float64}(A) \ SVector{Nsys, Float64}(rhs)

    # Write back solved momenta & E, and update pressures from conservative energies + work q/m M·E
    ex_n = sol[ie_off + 1]; ey_n = sol[ie_off + 2]; ez_n = sol[ie_off + 3]
    unew[iEx(Eq)] = ex_n; unew[iEy(Eq)] = ey_n; unew[iEz(Eq)] = ez_n

    @inbounds for f in 1:NF
        ir = iFluidRho(Eq, f); imx = iFluidMx(Eq, f); imy = iFluidMy(Eq, f); imz = iFluidMz(Eq, f); ip = iFluidP(Eq, f)
        off = 3 * (f - 1)
        rho_n = unew[ir]
        if !(rho_n > 0.0)
            is_bad = true; rho_n = phys.rho_min; unew[ir] = rho_n
        end
        mx_n = sol[off + 1]; my_n = sol[off + 2]; mz_n = sol[off + 3]
        unew[imx] = mx_n; unew[imy] = my_n; unew[imz] = mz_n

        work = phys.q_over_m[f] * (mx_n * ex_n + my_n * ey_n + mz_n * ez_n)
        e_base = phys.inv_gamma_m1[f] * base[ip] +
                 0.5 * (base[imx]^2 + base[imy]^2 + base[imz]^2) / max(1.0e-30, base[ir])
        e_new = e_base + dt * (R[NV + f] + work)
        p_n = phys.gamma_m1[f] * (e_new - 0.5 * (mx_n^2 + my_n^2 + mz_n^2) / rho_n)
        if !(p_n > 0.0)
            is_bad = true; p_n = phys.p_min
        end
        unew[ip] = p_n
    end

    if !add_old && stage.i_stage > 1
        c1 = rk_old_weight(stage)
        @inbounds for n in 1:NV
            unew[n] = c1 * u0[n] + (1.0 - c1) * unew[n]
        end
    end

    if stage.i_stage == stage.n_stage && phys.hyp_decay > 0.0
        dec = exp(-dt * phys.c_light * phys.hyp_decay)
        unew[iHypB(Eq)] *= dec
        unew[iHypE(Eq)] *= dec
    end

    return SVector{NV, Float64}(unew), is_bad
end

@inline function _cell_wave_rate(
        phys::FiveMomentPhysics{NF, NV}, ::SVector{NV, Float64},
        ::NTuple{3, Float64}, ::NTuple{3, Float64},
        inv_dx::NTuple{3, Float64}, active::NTuple{3, Bool},
        ::Int, ::Int, ::Int,
    )::Float64 where {NF, NV}
    rate = 0.0
    active[1] && (rate += phys.c_light * inv_dx[1])
    active[2] && (rate += phys.c_light * inv_dx[2])
    active[3] && (rate += phys.c_light * inv_dx[3])
    return rate
end
