# Six-Moment Multi-Fluid Maxwell Physics (matching C++ FLX FiveMomentPhysics.h with UseAniso=true)

"""
    SixMomentPhysics{NF, NV}

`NF`-fluid six-moment plasma with gyrotropic anisotropic pressure (`Ppar`, `P`) per fluid
coupled to Maxwell's equations (`Bx, By, Bz, Ex, Ey, Ez, HypB, HypE`), mirroring C++ FLX /
BATS-R-US `SixMoment`:
- Gyrotropic pressure tensor `P_s = p_perp I + (p_par - p_perp) b b` (`p_perp = (3p - p_par)/2`)
  in momentum and hydrodynamic energy fluxes
- Exact symmetric GLM Maxwell fluxes with Gauss's law charge source `c^3 ∑ (q/m)_s ρ_s`
- Per-fluid anisotropic CGL wave speeds + Boris fast speed; Rusanov & HLL (`LindeFlux`) fluxes
- Explicit `-2 p_par (b·∇u·b)` and non-conservative `(p - p_par)(b·∇u·b) - (p - p_par/3)∇·u` sources
- Exact point-implicit `(3NF + 3)×(3NF + 3)` Lorentz + displacement-current solve per cell
- Post-step `fix_anisotropy` relaxation: global relaxation plus firehose, mirror, and
  ion-cyclotron kinetic instability bounds (constant or growth-rate-based gyrofrequency `τ`)
"""
struct SixMomentPhysics{NF, NV} <: AbstractPhysics{SixMomentEq{NF}}
    gamma::SVector{NF, Float64}
    gamma_m1::SVector{NF, Float64}
    inv_gamma_m1::SVector{NF, Float64}
    q_over_m::SVector{NF, Float64}
    mass_per_charge::SVector{NF, Float64}
    c_light::Float64
    c_light2::Float64
    inv_c_light2::Float64
    hyp_decay::Float64
    use_point_implicit::Bool
    beta_point_impl::Float64
    use_non_conservative::Bool
    use_divb_source::Bool
    use_constant_tau::SVector{NF, Bool}
    tau_instability::SVector{NF, Float64}
    tau_global::SVector{NF, Float64}
    rho_min::Float64
    p_min::Float64
    fixed_state::SVector{NV, Float64}
end

@inline function _to_fluid_svec(::Type{T}, val, ::Val{NF})::SVector{NF, T} where {T, NF}
    return val isa Number ? SVector{NF, T}(ntuple(_ -> T(val), Val(NF))) : SVector{NF, T}(val)
end

function SixMomentPhysics(
        ::Type{SixMomentEq{NF}} = SixMomentEq{2};
        gamma::Union{Real, AbstractVector{<:Real}, Tuple} = 5.0 / 3.0,
        q_over_m::Union{Real, AbstractVector{<:Real}, Tuple} = NF == 2 ? (1.0, -100.0) : ntuple(f -> f == NF ? -100.0 : 1.0, NF),
        mass_per_charge = nothing,
        c_light::Float64 = 10.0,
        hyp_decay::Float64 = 0.1,
        use_point_implicit::Bool = true,
        beta_point_impl::Float64 = 0.5,
        use_non_conservative::Bool = false,
        use_divb_source::Bool = false,
        use_constant_tau::Union{Bool, AbstractVector{Bool}, Tuple} = true,
        tau_instability::Union{Real, AbstractVector{<:Real}, Tuple} = -1.0,
        tau_global::Union{Real, AbstractVector{<:Real}, Tuple} = -1.0,
        rho_min::Float64 = 1.0e-10,
        p_min::Float64 = 1.0e-10,
        fixed_state = nothing,
    ) where {NF}
    nv = nvar(SixMomentEq{NF})
    g_vec = _to_fluid_svec(Float64, gamma, Val(NF))
    gm1 = g_vec .- 1.0
    igm1 = 1.0 ./ gm1
    qm = _to_fluid_svec(Float64, q_over_m, Val(NF))
    mpc = mass_per_charge === nothing ?
        SVector{NF, Float64}(ntuple(f -> 1.0 / max(1.0e-30, abs(qm[f])), Val(NF))) :
        _to_fluid_svec(Float64, mass_per_charge, Val(NF))
    uct = _to_fluid_svec(Bool, use_constant_tau, Val(NF))
    t_inst = _to_fluid_svec(Float64, tau_instability, Val(NF))
    t_glob = _to_fluid_svec(Float64, tau_global, Val(NF))
    fstate = fixed_state === nothing ?
        _default_sixmom_prim(SixMomentEq{NF}) :
        SVector{nv, Float64}(fixed_state)
    c2 = c_light * c_light
    return SixMomentPhysics{NF, nv}(
        g_vec, gm1, igm1, qm, mpc,
        c_light, c2, 1.0 / c2,
        hyp_decay, use_point_implicit, beta_point_impl,
        use_non_conservative, use_divb_source,
        uct, t_inst, t_glob,
        rho_min, p_min, fstate,
    )
end

function _default_sixmom_prim(::Type{SixMomentEq{NF}}) where {NF}
    Eq = SixMomentEq{NF}
    nv = nvar(Eq)
    v = MVector{nv, Float64}(undef)
    fill!(v, 0.0)
    @inbounds for f in 1:NF
        v[iFluidRho(Eq, f)] = 1.0
        v[iFluidPpar(Eq, f)] = 1.0
        v[iFluidP(Eq, f)] = 1.0
    end
    return SVector{nv, Float64}(v)
end

# Face layout: 1..nFlux, +1: cmax, +2: Bn, +(3..2+NF): Un[1..NF], +(3+NF..2+4NF): Uavg[1..3NF]
@inline nface_comp(::SixMomentPhysics{NF}) where {NF} = nflux(SixMomentEq{NF}) + 2 + 4 * NF
@inline icmax(::SixMomentPhysics{NF}) where {NF} = nflux(SixMomentEq{NF}) + 1
@inline _sixmom_ibn(::SixMomentPhysics{NF}) where {NF} = nflux(SixMomentEq{NF}) + 2
@inline _sixmom_iun(::SixMomentPhysics{NF}, f::Int) where {NF} = nflux(SixMomentEq{NF}) + 2 + f
@inline _sixmom_iuavg(::SixMomentPhysics{NF}, f::Int, k::Int) where {NF} = nflux(SixMomentEq{NF}) + 2 + NF + 3 * (f - 1) + k
@inline has_b0(::SixMomentPhysics)::Bool = false
@inline has_after_step(::SixMomentPhysics)::Bool = true
@inline eval_b0(::SixMomentPhysics, ::Float64, ::Float64, ::Float64)::NTuple{3, Float64} = (0.0, 0.0, 0.0)

@inline function cons_to_prim(::SixMomentPhysics{NF, NV}, u::SVector{NV, Float64})::SVector{NV, Float64} where {NF, NV}
    Eq = SixMomentEq{NF}
    w = MVector{NV, Float64}(u)
    @inbounds for f in 1:NF
        inv_r = 1.0 / max(1.0e-30, u[iFluidRho(Eq, f)])
        w[iFluidMx(Eq, f)] = u[iFluidMx(Eq, f)] * inv_r
        w[iFluidMy(Eq, f)] = u[iFluidMy(Eq, f)] * inv_r
        w[iFluidMz(Eq, f)] = u[iFluidMz(Eq, f)] * inv_r
    end
    return SVector{NV, Float64}(w)
end

@inline function prim_to_cons_state(::SixMomentPhysics{NF, NV}, w::SVector{NV, Float64})::SVector{NV, Float64} where {NF, NV}
    Eq = SixMomentEq{NF}
    u = MVector{NV, Float64}(w)
    @inbounds for f in 1:NF
        rho = w[iFluidRho(Eq, f)]
        u[iFluidMx(Eq, f)] = rho * w[iFluidMx(Eq, f)]
        u[iFluidMy(Eq, f)] = rho * w[iFluidMy(Eq, f)]
        u[iFluidMz(Eq, f)] = rho * w[iFluidMz(Eq, f)]
    end
    return SVector{NV, Float64}(u)
end

@inline _fixed_boundary_cons(phys::SixMomentPhysics) = prim_to_cons_state(phys, phys.fixed_state)
@inline _body_cons_state(phys::SixMomentPhysics) = _fixed_boundary_cons(phys)

@inline function _reflect_sign(::Type{SixMomentEq{NF}}, dir::Int, n::Int)::Float64 where {NF}
    Eq = SixMomentEq{NF}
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

"""
    physical_flux(phys::SixMomentPhysics{NF, NV}, w, dir, b0=(0,0,0)) -> (F, U)

Compute the six-moment physical flux `F` and conservative flux state `U` (length `nflux(SixMomentEq{NF})`)
along coordinate direction `dir ∈ (1, 2, 3)`.
"""
@inline function physical_flux(
        phys::SixMomentPhysics{NF, NV}, w::SVector{NV, Float64},
        dir::Int, b0::NTuple{3, Float64} = (0.0, 0.0, 0.0),
    ) where {NF, NV}
    Eq = SixMomentEq{NF}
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

    bx = w[iBx(Eq)]; by = w[iBy(Eq)]; bz = w[iBz(Eq)]
    ex = w[iEx(Eq)]; ey = w[iEy(Eq)]; ez = w[iEz(Eq)]
    hb = w[iHypB(Eq)]; he = w[iHypE(Eq)]

    fbx = bx + b0[1]; fby = by + b0[2]; fbz = bz + b0[3]
    fb2 = fbx * fbx + fby * fby + fbz * fbz
    fbn = dir == 1 ? fbx : (dir == 2 ? fby : fbz)
    inv_fb2 = fb2 > 0.0 ? (1.0 / max(1.0e-30, fb2)) : 0.0

    @inbounds for f in 1:NF
        ir = iFluidRho(Eq, f)
        imx = iFluidMx(Eq, f); imy = iFluidMy(Eq, f); imz = iFluidMz(Eq, f)
        ipp = iFluidPpar(Eq, f); ip = iFluidP(Eq, f)

        rho = w[ir]
        ux = w[imx]; uy = w[imy]; uz = w[imz]
        ppar = w[ipp]; pr = w[ip]
        un = dir == 1 ? ux : (dir == 2 ? uy : uz)
        rho_un = rho * un

        U[imx] = rho * ux; U[imy] = rho * uy; U[imz] = rho * uz
        e_hd = phys.inv_gamma_m1[f] * pr + 0.5 * rho * (ux * ux + uy * uy + uz * uz)
        U[NV + f] = e_hd

        # Gyrotropic pressure tensor P = p_perp I + (p_par - p_perp) b b
        # p_perp = (3p - p_par)/2 = p + 0.5*(p - p_par), p_par - p_perp = 1.5*(p_par - p)
        p_perp = pr + 0.5 * (pr - ppar)
        dp_per_b = 1.5 * (ppar - pr) * fbn * inv_fb2

        F[ir] = rho_un
        F[imx] = rho_un * ux + p_perp * nx + fbx * dp_per_b
        F[imy] = rho_un * uy + p_perp * ny + fby * dp_per_b
        F[imz] = rho_un * uz + p_perp * nz + fbz * dp_per_b
        F[ipp] = un * ppar
        F[ip] = un * pr
        F[NV + f] = un * (e_hd + p_perp) + dp_per_b * (ux * fbx + uy * fby + uz * fbz)
    end

    # Symmetric GLM Maxwell fluxes:
    #   ∂B/∂t + ∇×E + c ∇HypB = 0,       ∂HypB/∂t + c ∇·B = 0
    #   ∂E/∂t - c^2 ∇×B + c ∇HypE = -c^2 J, ∂HypE/∂t + c ∇·E = c^3 ρ_q
    c = phys.c_light; c2 = phys.c_light2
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

    return SVector{NFLX, Float64}(F), SVector{NFLX, Float64}(U)
end

# Per-fluid anisotropic CGL acoustic speed along direction `dir`
@inline function _sixmom_fluid_cs(
        phys::SixMomentPhysics{NF, NV}, w::SVector{NV, Float64}, f::Int,
        dir::Int, b0::NTuple{3, Float64},
    )::Float64 where {NF, NV}
    Eq = SixMomentEq{NF}
    rho = max(1.0e-30, w[iFluidRho(Eq, f)])
    p = max(0.0, w[iFluidP(Eq, f)])
    ppar = clamp(w[iFluidPpar(Eq, f)], 0.0, 3.0 * p)
    pperp = 0.5 * (3.0 * p - ppar)
    fbx = w[iBx(Eq)] + b0[1]; fby = w[iBy(Eq)] + b0[2]; fbz = w[iBz(Eq)] + b0[3]
    fb2 = fbx * fbx + fby * fby + fbz * fbz
    if fb2 > 0.0
        fbn = dir == 1 ? fbx : (dir == 2 ? fby : fbz)
        bn2_b2 = (fbn * fbn) / fb2
        # Directional CGL sound speed upper bound (exact parallel 3*ppar/rho, perpendicular 2*pperp/rho)
        cs2 = max(
            3.0 * ppar * bn2_b2 + 2.0 * pperp * (1.0 - bn2_b2),
            pperp * bn2_b2 + 2.0 * pperp * (1.0 - bn2_b2),
        ) / rho
        return sqrt(max(0.0, cs2))
    else
        return sqrt(max(0.0, max(phys.gamma[f] * p, 3.0 * ppar, 2.0 * pperp) / rho))
    end
end

# Anisotropic Boris fast magnetosonic speed (matching FLX FiveMomentPhysics::boris_cmax)
@inline function _sixmom_boris_cmax(
        phys::SixMomentPhysics{NF, NV}, w::SVector{NV, Float64},
        dir::Int, b0::NTuple{3, Float64},
    )::Float64 where {NF, NV}
    Eq = SixMomentEq{NF}
    inv_rho = 1.0 / max(1.0e-30, w[iFluidRho(Eq, 1)])
    p_tot = 0.0
    ppar_tot = 0.0
    @inbounds for f in 1:NF
        p_tot += max(0.0, w[iFluidP(Eq, f)])
        ppar_tot += clamp(w[iFluidPpar(Eq, f)], 0.0, 3.0 * max(0.0, w[iFluidP(Eq, f)]))
    end
    fbx = w[iBx(Eq)] + b0[1]; fby = w[iBy(Eq)] + b0[2]; fbz = w[iBz(Eq)] + b0[3]
    fb2 = fbx * fbx + fby * fby + fbz * fbz
    fbn = dir == 1 ? fbx : (dir == 2 ? fby : fbz)

    if fb2 > 0.0
        pperp_tot = 0.5 * (3.0 * p_tot - ppar_tot)
        bn_inv_b2 = (fbn * fbn) / fb2
        sound2 = inv_rho * (2.0 * pperp_tot + (2.0 * ppar_tot - pperp_tot) * bn_inv_b2)
        is_aniso = true
    else
        pperp_tot = p_tot
        bn_inv_b2 = 0.0
        sound2 = inv_rho * phys.gamma[1] * p_tot
        is_aniso = false
    end

    alfven2 = inv_rho * fb2
    alfven2_n = inv_rho * (fbn * fbn)
    un = dir == 1 ? w[iFluidMx(Eq, 1)] : (dir == 2 ? w[iFluidMy(Eq, 1)] : w[iFluidMz(Eq, 1)])
    gamma_a2 = 1.0 / (1.0 + alfven2 * phys.inv_c_light2)
    gamma_u2 = max(0.0, 1.0 - gamma_a2 * un * un * phys.inv_c_light2)
    sound2_boris = sound2 * gamma_a2 * (1.0 + alfven2_n * phys.inv_c_light2)
    alfven2_boris = alfven2 * gamma_a2 * gamma_u2
    alfven2_n_boris = alfven2_n * gamma_a2 * gamma_u2
    fast2 = sound2_boris + alfven2_boris

    discr = if is_aniso
        pp_r = pperp_tot * inv_rho
        pa_r = ppar_tot * inv_rho
        sqrt(
            max(
                0.0,
                fast2 * fast2 + 4.0 * (
                    pp_r * pp_r * bn_inv_b2 * (1.0 - bn_inv_b2) -
                        3.0 * pa_r * pp_r * bn_inv_b2 * (2.0 - bn_inv_b2) +
                        3.0 * (pa_r * bn_inv_b2)^2 -
                        3.0 * pa_r * alfven2_n_boris
                ),
            ),
        )
    else
        sqrt(max(0.0, fast2 * fast2 - 4.0 * sound2 * alfven2_n_boris))
    end
    fast = sqrt(0.5 * (fast2 + discr))
    slow = sqrt(0.5 * max(0.0, fast2 - discr))
    un_boris = un * gamma_a2
    return max(abs(un_boris) + fast, abs(un) + slow)
end

@inline function face_flux(
        phys::SixMomentPhysics{NF, NV}, ::Flx,
        wL::SVector{NV, Float64}, wR::SVector{NV, Float64},
        dir::Int, b0::NTuple{3, Float64},
    ) where {NF, NV, Flx <: AbstractFluxScheme}
    Eq = SixMomentEq{NF}
    NFLX = nflux(Eq)
    NFC = nface_comp(phys)

    fL, uL = physical_flux(phys, wL, dir, b0)
    fR, uR = physical_flux(phys, wR, dir, b0)
    wHat = 0.5 * (wL + wR)
    c_boris = _sixmom_boris_cmax(phys, wHat, dir, b0)

    out = MVector{NFC, Float64}(undef)
    c_max_fluid = c_boris

    @inbounds for f in 1:NF
        iu_d = iFluidMx(Eq, f) + dir - 1
        unL = wL[iu_d]; unR = wR[iu_d]
        csL = _sixmom_fluid_cs(phys, wL, f, dir, b0)
        csR = _sixmom_fluid_cs(phys, wR, f, dir, b0)
        c_f = max(abs(unL) + csL, abs(unR) + csR)
        c_f > c_max_fluid && (c_max_fluid = c_f)

        idx0 = iFluidRho(Eq, f)
        idx1 = iFluidP(Eq, f)
        ie = NV + f

        if Flx === LindeFlux
            sL = min(0.0, unL - csL, unR - csR)
            sR = max(0.0, unL + csL, unR + csR)
            denom = sR - sL
            w_l = denom > 0.0 ? sR / denom : 0.5
            w_r = 1.0 - w_l
            diff = sR * w_r
            for n in idx0:idx1
                out[n] = w_r * fR[n] + w_l * fL[n] - diff * (uR[n] - uL[n])
            end
            out[ie] = w_r * fR[ie] + w_l * fL[ie] - diff * (uR[ie] - uL[ie])
        else
            # Rusanov / Lax-Friedrichs with per-fluid characteristic speed
            c_use = f == 1 ? max(c_f, c_boris) : c_f
            for n in idx0:idx1
                out[n] = 0.5 * (fL[n] + fR[n] - c_use * (uR[n] - uL[n]))
            end
            out[ie] = 0.5 * (fL[ie] + fR[ie] - c_use * (uR[ie] - uL[ie]))
        end
    end

    # Exact upwind Riemann solver for linear GLM Maxwell equations (eigenvalues ±c)
    c_em = max(phys.c_light, c_max_fluid)
    @inbounds for n in iBx(Eq):iHypE(Eq)
        out[n] = 0.5 * (fL[n] + fR[n] - c_em * (uR[n] - uL[n]))
    end

    # Auxiliary face averages for cell-centered divergence/gradient sources
    @inbounds begin
        out[icmax(phys)] = c_em
        out[_sixmom_ibn(phys)] = 0.5 * (wL[iBx(Eq) + dir - 1] + wR[iBx(Eq) + dir - 1])
        for f in 1:NF
            iu_d = iFluidMx(Eq, f) + dir - 1
            out[_sixmom_iun(phys, f)] = 0.5 * (wL[iu_d] + wR[iu_d])
            out[_sixmom_iuavg(phys, f, 1)] = 0.5 * (wL[iFluidMx(Eq, f)] + wR[iFluidMx(Eq, f)])
            out[_sixmom_iuavg(phys, f, 2)] = 0.5 * (wL[iFluidMy(Eq, f)] + wR[iFluidMy(Eq, f)])
            out[_sixmom_iuavg(phys, f, 3)] = 0.5 * (wL[iFluidMz(Eq, f)] + wR[iFluidMz(Eq, f)])
        end
    end
    return SVector{NFC, Float64}(out)
end

@inline function _sixmom_energy(phys::SixMomentPhysics{NF, NV}, u, f::Int)::Float64 where {NF, NV}
    Eq = SixMomentEq{NF}
    rho = max(1.0e-30, u[iFluidRho(Eq, f)])
    mx = u[iFluidMx(Eq, f)]; my = u[iFluidMy(Eq, f)]; mz = u[iFluidMz(Eq, f)]
    return phys.inv_gamma_m1[f] * u[iFluidP(Eq, f)] + 0.5 * (mx * mx + my * my + mz * mz) / rho
end

@inline function update_cell(
        phys::SixMomentPhysics{NF, NV},
        u0::SVector{NV, Float64}, u::SVector{NV, Float64}, R::SVector{NFLX, Float64},
        face_lo::NTuple{3, SVector{NFC, Float64}}, face_hi::NTuple{3, SVector{NFC, Float64}},
        inv_dx::NTuple{3, Float64}, ::NTuple{3, Float64},
        dt::Float64, stage::StageInfo,
    )::Tuple{SVector{NV, Float64}, Bool} where {NF, NV, NFLX, NFC}
    Eq = SixMomentEq{NF}
    add_old = add_to_old_state(stage)
    base = add_old ? u0 : u
    is_conserv = !phys.use_non_conservative

    src = MVector{NFLX, Float64}(undef)
    fill!(src, 0.0)

    # 1. Explicit anisotropic pressure sources:
    #    S[Ppar_f] = -2 Ppar_f (b·∇u_f·b)
    #    S[P_f]    = (P_f - Ppar_f)(b·∇u_f·b) - (P_f - Ppar_f/3)(∇·u_f)
    #    Where |B| == 0, the b·∇u·b terms vanish cleanly (FLX BATS-R-US bug fix).
    bx_u = u[iBx(Eq)]; by_u = u[iBy(Eq)]; bz_u = u[iBz(Eq)]
    b_abs = sqrt(bx_u * bx_u + by_u * by_u + bz_u * bz_u)
    bu_x = b_abs > 0.0 ? bx_u / b_abs : 0.0
    bu_y = b_abs > 0.0 ? by_u / b_abs : 0.0
    bu_z = b_abs > 0.0 ? bz_u / b_abs : 0.0

    @inbounds for f in 1:NF
        i_un = _sixmom_iun(phys, f)
        div_u = (face_hi[1][i_un] - face_lo[1][i_un]) * inv_dx[1] +
            (face_hi[2][i_un] - face_lo[2][i_un]) * inv_dx[2] +
            (face_hi[3][i_un] - face_lo[3][i_un]) * inv_dx[3]

        bb_grad_u = 0.0
        if b_abs > 0.0
            iu1 = _sixmom_iuavg(phys, f, 1)
            iu2 = _sixmom_iuavg(phys, f, 2)
            iu3 = _sixmom_iuavg(phys, f, 3)
            bg_ux = bu_x * (face_hi[1][iu1] - face_lo[1][iu1]) * inv_dx[1] +
                bu_y * (face_hi[2][iu1] - face_lo[2][iu1]) * inv_dx[2] +
                bu_z * (face_hi[3][iu1] - face_lo[3][iu1]) * inv_dx[3]
            bg_uy = bu_x * (face_hi[1][iu2] - face_lo[1][iu2]) * inv_dx[1] +
                bu_y * (face_hi[2][iu2] - face_lo[2][iu2]) * inv_dx[2] +
                bu_z * (face_hi[3][iu2] - face_lo[3][iu2]) * inv_dx[3]
            bg_uz = bu_x * (face_hi[1][iu3] - face_lo[1][iu3]) * inv_dx[1] +
                bu_y * (face_hi[2][iu3] - face_lo[2][iu3]) * inv_dx[2] +
                bu_z * (face_hi[3][iu3] - face_lo[3][iu3]) * inv_dx[3]
            bb_grad_u = bu_x * bg_ux + bu_y * bg_uy + bu_z * bg_uz
        end

        ipp = iFluidPpar(Eq, f); ip = iFluidP(Eq, f)
        ppar_c = u[ipp]; p_c = u[ip]
        src[ipp] -= 2.0 * ppar_c * bb_grad_u
        src[ip] += (p_c - ppar_c) * bb_grad_u - (p_c - ppar_c / 3.0) * div_u
    end

    # Optional 8-wave div B source with charge-weighted ion velocity (matching FLX)
    if phys.use_divb_source
        i_bn = _sixmom_ibn(phys)
        div_b = (face_hi[1][i_bn] - face_lo[1][i_bn]) * inv_dx[1] +
            (face_hi[2][i_bn] - face_lo[2][i_bn]) * inv_dx[2] +
            (face_hi[3][i_bn] - face_lo[3][i_bn]) * inv_dx[3]
        rq_pos = 0.0
        jx_pos = 0.0; jy_pos = 0.0; jz_pos = 0.0
        @inbounds for f in 1:NF
            qm_f = phys.q_over_m[f]
            if qm_f > 0.0
                rq_pos += qm_f * u[iFluidRho(Eq, f)]
                jx_pos += qm_f * u[iFluidMx(Eq, f)]
                jy_pos += qm_f * u[iFluidMy(Eq, f)]
                jz_pos += qm_f * u[iFluidMz(Eq, f)]
            end
        end
        if rq_pos > 1.0e-30
            inv_rq = 1.0 / rq_pos
            src[iBx(Eq)] -= div_b * jx_pos * inv_rq
            src[iBy(Eq)] -= div_b * jy_pos * inv_rq
            src[iBz(Eq)] -= div_b * jz_pos * inv_rq
        else
            inv_r1 = 1.0 / max(1.0e-30, u[iFluidRho(Eq, 1)])
            src[iBx(Eq)] -= div_b * u[iFluidMx(Eq, 1)] * inv_r1
            src[iBy(Eq)] -= div_b * u[iFluidMy(Eq, 1)] * inv_r1
            src[iBz(Eq)] -= div_b * u[iFluidMz(Eq, 1)] * inv_r1
        end
    end

    # Charge density source of HypE: (c / ε0) ρ_q = c^3 ∑ (q/m)_f ρ_f
    rho_q = 0.0
    @inbounds for f in 1:NF
        rho_q += phys.q_over_m[f] * u[iFluidRho(Eq, f)]
    end
    src[iHypE(Eq)] += phys.c_light * phys.c_light2 * rho_q

    # 2. Explicit hyperbolic + explicit source update from `base`
    unew = MVector{NV, Float64}(undef)
    is_bad = false
    rho_floor = phys.rho_min > 0.0 ? phys.rho_min : 1.0e-30
    p_floor = phys.p_min > 0.0 ? phys.p_min : 1.0e-30
    @inbounds for n in 1:NV
        unew[n] = base[n] + dt * (R[n] + src[n])
    end

    # Conservative hydrodynamic energy update (before point-implicit Lorentz coupling)
    e_expl = MVector{NF, Float64}(undef)
    @inbounds for f in 1:NF
        ir = iFluidRho(Eq, f); ip = iFluidP(Eq, f)
        if !(unew[ir] > 0.0)
            is_bad = true
            unew[ir] = rho_floor
        elseif phys.rho_min >= 0.0 && unew[ir] < phys.rho_min
            unew[ir] = rho_floor
        end
        if is_conserv
            e_b = _sixmom_energy(phys, base, f)
            e_n = e_b + dt * (R[NV + f] + src[NV + f])
            e_expl[f] = e_n
            mx = unew[iFluidMx(Eq, f)]; my = unew[iFluidMy(Eq, f)]; mz = unew[iFluidMz(Eq, f)]
            unew[ip] = phys.gamma_m1[f] * (e_n - 0.5 * (mx * mx + my * my + mz * mz) / unew[ir])
        else
            e_expl[f] = _sixmom_energy(phys, unew, f)
        end
    end

    # 3. Exact point-implicit Lorentz & current coupling for (M_1..M_NF, E):
    #    (I - β dt J) (x_new - x_base) = (x_expl - x_base) + dt * J * x_base
    #    Using B from explicit-updated state `unew` (matching FLX FiveMomentPhysics.h).
    if phys.use_point_implicit
        beta_stage = (!stage.is_time_accurate || (stage.is_half_step && stage.n_stage == 2 && stage.i_stage == 1)) ? 1.0 : phys.beta_point_impl
        bx = unew[iBx(Eq)]; by = unew[iBy(Eq)]; bz = unew[iBz(Eq)]
        Nsys = 3 * NF + 3
        A = MMatrix{Nsys, Nsys, Float64}(I)
        rhs = MVector{Nsys, Float64}(undef)
        bdt = beta_stage * dt
        ie_off = 3 * NF

        ex0 = base[iEx(Eq)]; ey0 = base[iEy(Eq)]; ez0 = base[iEz(Eq)]
        jx0 = 0.0; jy0 = 0.0; jz0 = 0.0

        @inbounds for f in 1:NF
            off = 3 * (f - 1)
            imx = iFluidMx(Eq, f); imy = iFluidMy(Eq, f); imz = iFluidMz(Eq, f)
            qm = phys.q_over_m[f]
            rho_f = unew[iFluidRho(Eq, f)]
            mx0 = base[imx]; my0 = base[imy]; mz0 = base[imz]

            # S_M(x_base) = qm * (rho_f * E_base + M_base × B)
            sx0 = qm * (rho_f * ex0 + my0 * bz - mz0 * by)
            sy0 = qm * (rho_f * ey0 + mz0 * bx - mx0 * bz)
            sz0 = qm * (rho_f * ez0 + mx0 * by - my0 * bx)
            rhs[off + 1] = (unew[imx] - mx0) + dt * sx0
            rhs[off + 2] = (unew[imy] - my0) + dt * sy0
            rhs[off + 3] = (unew[imz] - mz0) + dt * sz0

            jx0 += qm * mx0; jy0 += qm * my0; jz0 += qm * mz0

            # -bdt * dS_M/dM
            a = bdt * qm
            A[off + 1, off + 2] -= a * bz; A[off + 1, off + 3] += a * by
            A[off + 2, off + 1] += a * bz; A[off + 2, off + 3] -= a * bx
            A[off + 3, off + 1] -= a * by; A[off + 3, off + 2] += a * bx
            # -bdt * dS_M/dE
            ae = bdt * qm * rho_f
            A[off + 1, ie_off + 1] -= ae
            A[off + 2, ie_off + 2] -= ae
            A[off + 3, ie_off + 3] -= ae
            # -bdt * dS_E/dM = +bdt * c^2 * qm
            aj = bdt * phys.c_light2 * qm
            A[ie_off + 1, off + 1] += aj
            A[ie_off + 2, off + 2] += aj
            A[ie_off + 3, off + 3] += aj
        end
        rhs[ie_off + 1] = (unew[iEx(Eq)] - ex0) - dt * phys.c_light2 * jx0
        rhs[ie_off + 2] = (unew[iEy(Eq)] - ey0) - dt * phys.c_light2 * jy0
        rhs[ie_off + 3] = (unew[iEz(Eq)] - ez0) - dt * phys.c_light2 * jz0

        dx_sol = SMatrix{Nsys, Nsys, Float64}(A) \ SVector{Nsys, Float64}(rhs)

        ex_n = ex0 + dx_sol[ie_off + 1]
        ey_n = ey0 + dx_sol[ie_off + 2]
        ez_n = ez0 + dx_sol[ie_off + 3]
        unew[iEx(Eq)] = ex_n; unew[iEy(Eq)] = ey_n; unew[iEz(Eq)] = ez_n

        om_b = 1.0 - beta_stage
        ex_bar = om_b * ex0 + beta_stage * ex_n
        ey_bar = om_b * ey0 + beta_stage * ey_n
        ez_bar = om_b * ez0 + beta_stage * ez_n

        @inbounds for f in 1:NF
            off = 3 * (f - 1)
            ir = iFluidRho(Eq, f); imx = iFluidMx(Eq, f); imy = iFluidMy(Eq, f); imz = iFluidMz(Eq, f); ip = iFluidP(Eq, f)
            mx0 = base[imx]; my0 = base[imy]; mz0 = base[imz]
            mx_n = mx0 + dx_sol[off + 1]
            my_n = my0 + dx_sol[off + 2]
            mz_n = mz0 + dx_sol[off + 3]
            unew[imx] = mx_n; unew[imy] = my_n; unew[imz] = mz_n

            if is_conserv
                # Consistent electric work using stage-weighted M_bar · E_bar (exact energy
                # conservation at β=0.5, and identical to FLX M_new · E_new at β=1.0)
                mx_bar = om_b * mx0 + beta_stage * mx_n
                my_bar = om_b * my0 + beta_stage * my_n
                mz_bar = om_b * mz0 + beta_stage * mz_n
                work = phys.q_over_m[f] * (mx_bar * ex_bar + my_bar * ey_bar + mz_bar * ez_bar)
                e_new = e_expl[f] + dt * work
                unew[ip] = phys.gamma_m1[f] * (e_new - 0.5 * (mx_n * mx_n + my_n * my_n + mz_n * mz_n) / unew[ir])
            end
        end
    end

    # 4. SSP-RK conservative convex combination if !add_old && i_stage > 1
    if !add_old && stage.i_stage > 1
        c1 = rk_old_weight(stage)
        c2 = 1.0 - c1
        if is_conserv
            @inbounds for f in 1:NF
                ir = iFluidRho(Eq, f); imx = iFluidMx(Eq, f); imy = iFluidMy(Eq, f); imz = iFluidMz(Eq, f)
                ipp = iFluidPpar(Eq, f); ip = iFluidP(Eq, f)
                e0_f = _sixmom_energy(phys, u0, f)
                e1_f = _sixmom_energy(phys, unew, f)
                rho_c = c1 * u0[ir] + c2 * unew[ir]
                if !(rho_c > 0.0)
                    is_bad = true
                    rho_c = rho_floor
                elseif phys.rho_min >= 0.0 && rho_c < phys.rho_min
                    rho_c = rho_floor
                end
                mx_c = c1 * u0[imx] + c2 * unew[imx]
                my_c = c1 * u0[imy] + c2 * unew[imy]
                mz_c = c1 * u0[imz] + c2 * unew[imz]
                e_c = c1 * e0_f + c2 * e1_f
                unew[ir] = rho_c
                unew[imx] = mx_c; unew[imy] = my_c; unew[imz] = mz_c
                unew[ipp] = c1 * u0[ipp] + c2 * unew[ipp]
                unew[ip] = phys.gamma_m1[f] * (e_c - 0.5 * (mx_c * mx_c + my_c * my_c + mz_c * mz_c) / rho_c)
            end
            @inbounds for n in iBx(Eq):iHypE(Eq)
                unew[n] = c1 * u0[n] + c2 * unew[n]
            end
        else
            @inbounds for n in 1:NV
                unew[n] = c1 * u0[n] + c2 * unew[n]
            end
        end
    end

    # 5. Positivity, realizability (p_floor <= Ppar <= 3p - 2p_floor), and NaN checks
    @inbounds for f in 1:NF
        ip = iFluidP(Eq, f); ipp = iFluidPpar(Eq, f)
        p_n = unew[ip]
        if !(p_n > 0.0)
            is_bad = true
            p_n = p_floor
        elseif phys.p_min >= 0.0 && p_n < phys.p_min
            p_n = p_floor
        end
        unew[ip] = p_n

        pp_n = unew[ipp]
        if !(pp_n > 0.0) || pp_n > 3.0 * p_n
            is_bad = true
        end
        pp_lo = phys.p_min >= 0.0 ? p_floor : 1.0e-30
        unew[ipp] = clamp(pp_n, pp_lo, 3.0 * p_n - 2.0 * pp_lo)
    end
    @inbounds for n in 1:NV
        isnan(unew[n]) && (is_bad = true)
    end

    # 6. GLM divergence-cleaning damping on final stage
    if stage.i_stage == stage.n_stage && phys.hyp_decay > 0.0
        dec = exp(-dt * phys.c_light * phys.hyp_decay)
        unew[iHypB(Eq)] *= dec
        unew[iHypE(Eq)] *= dec
    end

    return SVector{NV, Float64}(unew), is_bad
end

"""
    after_step_cell(phys::SixMomentPhysics{NF, NV}, u, dt) -> SVector{NV, Float64}

Post-step anisotropy realizability and kinetic instability relaxation (`fix_anisotropy`,
matching C++ FLX `FiveMomentPhysics::after_step` / BATS-R-US `#ANISOTROPICPRESSURE`):
enforces `Ppar <= 3p`, applies optional global relaxation `tau_global`, and bounds
anisotropy against firehose, mirror, and ion-cyclotron instability thresholds using
either constant `tau_instability` or growth-rate-based per-fluid gyrofrequency timescales.
"""
@inline function after_step_cell(
        phys::SixMomentPhysics{NF, NV}, u::SVector{NV, Float64}, dt::Float64,
    )::SVector{NV, Float64} where {NF, NV}
    Eq = SixMomentEq{NF}
    dt > 0.0 || return u
    out = MVector{NV, Float64}(u)
    b2 = u[iBx(Eq)]^2 + u[iBy(Eq)]^2 + u[iBz(Eq)]^2
    b_abs = sqrt(b2)
    p_floor = phys.p_min > 0.0 ? phys.p_min : 1.0e-30

    @inbounds for f in 1:NF
        ipp = iFluidPpar(Eq, f); ip = iFluidP(Eq, f)
        p = max(p_floor, out[ip])
        ppar = clamp(out[ipp], p_floor, 3.0 * p - 2.0 * p_floor)
        out[ipp] = ppar

        const_tau = phys.use_constant_tau[f]
        t_inst = phys.tau_instability[f]
        t_glob = phys.tau_global[f]
        do_instab = !const_tau || t_inst >= 0.0
        (do_instab || t_glob > 0.0) || continue

        pperp = 0.5 * (3.0 * p - ppar)
        inv_gyro = phys.mass_per_charge[f] / max(1.0e-8, b_abs)

        dp = 0.0
        if t_glob > 0.0
            dp = dt * (p - ppar) / (dt + t_glob)
        end

        if do_instab
            if ppar - pperp > b2
                # Firehose instability: ppar - pperp > B^2
                ppar_over = ppar - p - (2.0 / 3.0) * b2
                tau = if const_tau
                    t_inst
                else
                    deltapf = 1.5 * ppar_over
                    2.0 * inv_gyro * sqrt(max(3.0 * ppar * (pperp - 0.25 * ppar), 1.0e-8)) / max(1.0e-30, deltapf)
                end
                dp = min(dp, -dt * ppar_over / (dt + tau))
            else
                if pperp * pperp > ppar * pperp + 0.5 * b2 * ppar
                    # Mirror instability: pperp^2 > ppar * pperp + 0.5 * B^2 * ppar
                    ppar_over = (b2 + 6.0 * p - sqrt(b2 * b2 + 12.0 * b2 * p + 9.0 * p * p)) / 3.0 - ppar
                    tau = if const_tau
                        t_inst
                    else
                        deltapm = pperp - ppar - 0.5 * b2 * ppar / max(1.0e-30, pperp)
                        0.75 * inv_gyro * sqrt(2.5 * ppar / max(1.0e-30, deltapm))
                    end
                    dp = max(dp, dt * ppar_over / (dt + tau))
                end
                if pperp > ppar + 0.3 * sqrt(0.5 * b2 * ppar)
                    # Ion-cyclotron instability: pperp > ppar + 0.3 * sqrt(0.5 * B^2 * ppar)
                    r = sqrt(0.01 * b2 + 2.0 * p) - 0.1 * b_abs
                    ppar_over = 0.5 * r * r - ppar
                    tau = const_tau ? t_inst : (100.0 * inv_gyro)
                    dp = max(dp, dt * ppar_over / (dt + tau))
                end
            end
        end

        out[ipp] = clamp(ppar + dp, p_floor, 3.0 * p - 2.0 * p_floor)
    end
    return SVector{NV, Float64}(out)
end

@inline function _cell_wave_rate(
        phys::SixMomentPhysics{NF, NV}, uc::SVector{NV, Float64},
        ::NTuple{3, Float64}, ::NTuple{3, Float64},
        inv_dx::NTuple{3, Float64}, active::NTuple{3, Bool},
        ::Int, ::Int, ::Int,
    )::Float64 where {NF, NV}
    Eq = SixMomentEq{NF}
    w = cons_to_prim(phys, uc)
    b0 = (0.0, 0.0, 0.0)
    rate = 0.0
    @inbounds for d in 1:3
        active[d] || continue
        c_d = phys.c_light
        for f in 1:NF
            un = w[iFluidMx(Eq, f) + d - 1]
            cs = _sixmom_fluid_cs(phys, w, f, d, b0)
            cf = abs(un) + cs
            cf > c_d && (c_d = cf)
        end
        rate += c_d * inv_dx[d]
    end
    return rate
end

"""
    correct_electron_fluid!(solver::FluidSolver{Eq}; correct_efield::Bool=true, electron_fluid::Int=nfluid(Eq))

Enforce quasi-neutral electron density, Hall-consistent electron velocity `u_e = u_+ - (∇×B)/ρ_{q,+}`,
and optionally `E = -u_e × B` across all levels of `solver` (matching FLX `#CORRECTELECTRONFLUID`
and `#CORRECTEFIELD`). Works for `FiveMomentEq`, `SixMomentEq`, and `TenMomentEq` with `NF >= 2`.
"""
function correct_electron_fluid!(
        solver::FluidSolver{Eq};
        correct_efield::Bool = true,
        electron_fluid::Int = nfluid(Eq),
    ) where {Eq <: AbstractMomentMaxwellEq}
    nf = nfluid(Eq)
    nf >= 2 || throw(ArgumentError("correct_electron_fluid! requires at least 2 fluids (got $nf)"))
    phys = solver.phys
    qm_e = phys.q_over_m[electron_fluid]
    qm_e < 0.0 || throw(ArgumentError("Electron fluid $electron_fluid must have negative q/m (got $qm_e)"))
    active = solver.grid.active_dirs
    nv = nvar(Eq)

    fill_ghost_cells!(solver, solver.time)
    for lev in 0:(n_levels(solver.grid) - 1)
        inv_dx = AMReX.inv_cell_size(solver.grid, lev)
        u_mf = solver.state_new[lev + 1]
        AMReX.each_fab(u_mf) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                dBz_dy = active[2] ? 0.5 * (arr[i, j + 1, k, iBz(Eq)] - arr[i, j - 1, k, iBz(Eq)]) * inv_dx[2] : 0.0
                dBy_dz = active[3] ? 0.5 * (arr[i, j, k + 1, iBy(Eq)] - arr[i, j, k - 1, iBy(Eq)]) * inv_dx[3] : 0.0
                dBx_dz = active[3] ? 0.5 * (arr[i, j, k + 1, iBx(Eq)] - arr[i, j, k - 1, iBx(Eq)]) * inv_dx[3] : 0.0
                dBz_dx = active[1] ? 0.5 * (arr[i + 1, j, k, iBz(Eq)] - arr[i - 1, j, k, iBz(Eq)]) * inv_dx[1] : 0.0
                dBy_dx = active[1] ? 0.5 * (arr[i + 1, j, k, iBy(Eq)] - arr[i - 1, j, k, iBy(Eq)]) * inv_dx[1] : 0.0
                dBx_dy = active[2] ? 0.5 * (arr[i, j + 1, k, iBx(Eq)] - arr[i, j - 1, k, iBx(Eq)]) * inv_dx[2] : 0.0
                jx = dBz_dy - dBy_dz
                jy = dBx_dz - dBz_dx
                jz = dBy_dx - dBx_dy

                # Total positive ion charge density & charge-weighted velocity
                rho_q_ion = 0.0
                j_ion_x = 0.0; j_ion_y = 0.0; j_ion_z = 0.0
                for f in 1:nf
                    f == electron_fluid && continue
                    qm_f = phys.q_over_m[f]
                    rho_q_ion += qm_f * arr[i, j, k, iFluidRho(Eq, f)]
                    j_ion_x += qm_f * arr[i, j, k, iFluidMx(Eq, f)]
                    j_ion_y += qm_f * arr[i, j, k, iFluidMy(Eq, f)]
                    j_ion_z += qm_f * arr[i, j, k, iFluidMz(Eq, f)]
                end
                inv_rq = 1.0 / max(1.0e-30, rho_q_ion)
                ue_x = (j_ion_x - jx) * inv_rq
                ue_y = (j_ion_y - jy) * inv_rq
                ue_z = (j_ion_z - jz) * inv_rq

                rho_floor = phys.rho_min > 0.0 ? phys.rho_min : 1.0e-30
                rho_e = max(rho_floor, -rho_q_ion / qm_e)
                arr[i, j, k, iFluidRho(Eq, electron_fluid)] = rho_e
                arr[i, j, k, iFluidMx(Eq, electron_fluid)] = rho_e * ue_x
                arr[i, j, k, iFluidMy(Eq, electron_fluid)] = rho_e * ue_y
                arr[i, j, k, iFluidMz(Eq, electron_fluid)] = rho_e * ue_z

                if correct_efield
                    bx = arr[i, j, k, iBx(Eq)]
                    by = arr[i, j, k, iBy(Eq)]
                    bz = arr[i, j, k, iBz(Eq)]
                    arr[i, j, k, iEx(Eq)] = -(ue_y * bz - ue_z * by)
                    arr[i, j, k, iEy(Eq)] = -(ue_z * bx - ue_x * bz)
                    arr[i, j, k, iEz(Eq)] = -(ue_x * by - ue_y * bx)
                end
            end
        end
        AMReX.copy_from!(solver.state_old[lev + 1], u_mf, 0, 0, nv, 0)
    end
    average_down!(solver)
    fill_ghost_cells!(solver, solver.time)
    solver.dt = compute_dt(solver)
    return solver
end
