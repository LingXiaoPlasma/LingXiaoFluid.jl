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
struct SixMomentPhysics{
        NF, NV, UseB0,
        BF <: Union{Nothing, AbstractMagneticField},
        FT <: AbstractFloat,
    } <: AbstractPhysics{SixMomentEq{NF}}
    gamma::SVector{NF, FT}
    gamma_m1::SVector{NF, FT}
    inv_gamma_m1::SVector{NF, FT}
    q_over_m::SVector{NF, FT}
    mass_per_charge::SVector{NF, FT}
    c_light::FT
    c_light2::FT
    inv_c_light2::FT
    hyp_decay::FT
    hyp_e_decay::FT
    use_point_implicit::Bool
    beta_point_impl::FT
    use_non_conservative::Bool
    use_divb_source::Bool
    use_constant_tau::SVector{NF, Bool}
    tau_instability::SVector{NF, FT}
    tau_global::SVector{NF, FT}
    rho_min::FT
    p_min::FT
    fixed_state::SVector{NV, FT}
    body_state::SVector{NV, FT}
    b0_field::BF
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
        hyp_e_decay::Union{Nothing, Float64} = nothing,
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
        body_state = nothing,
        b0_field::BF = nothing,
    ) where {NF, BF <: Union{Nothing, AbstractMagneticField}}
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
    bstate = body_state === nothing ? fstate : SVector{nv, Float64}(body_state)
    use_b0 = b0_field !== nothing
    c2 = c_light * c_light
    he_dec = hyp_e_decay === nothing ? hyp_decay : hyp_e_decay
    return SixMomentPhysics{NF, nv, use_b0, BF, Float64}(
        g_vec, gm1, igm1, qm, mpc,
        c_light, c2, 1.0 / c2,
        hyp_decay, he_dec, use_point_implicit, beta_point_impl,
        use_non_conservative, use_divb_source,
        uct, t_inst, t_glob,
        rho_min, p_min, fstate, bstate, b0_field,
    )
end

@inline _to_precision(
    ::Type{FT}, phys::SixMomentPhysics{NF, NV, UseB0, BF, FT},
) where {NF, NV, UseB0, BF, FT <: AbstractFloat} = phys

@inline function _to_precision(
        ::Type{FT}, phys::SixMomentPhysics{NF, NV, UseB0, BF},
    ) where {NF, NV, UseB0, BF, FT <: AbstractFloat}
    return SixMomentPhysics{NF, NV, UseB0, BF, FT}(
        SVector{NF, FT}(phys.gamma),
        SVector{NF, FT}(phys.gamma_m1),
        SVector{NF, FT}(phys.inv_gamma_m1),
        SVector{NF, FT}(phys.q_over_m),
        SVector{NF, FT}(phys.mass_per_charge),
        FT(phys.c_light),
        FT(phys.c_light2),
        FT(phys.inv_c_light2),
        FT(phys.hyp_decay),
        FT(phys.hyp_e_decay),
        phys.use_point_implicit,
        FT(phys.beta_point_impl),
        phys.use_non_conservative,
        phys.use_divb_source,
        phys.use_constant_tau,
        SVector{NF, FT}(phys.tau_instability),
        SVector{NF, FT}(phys.tau_global),
        FT(phys.rho_min),
        FT(phys.p_min),
        SVector{NV, FT}(phys.fixed_state),
        SVector{NV, FT}(phys.body_state),
        phys.b0_field,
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
@inline has_b0(::SixMomentPhysics{NF, NV, UseB0}) where {NF, NV, UseB0} = UseB0
@inline has_after_step(::SixMomentPhysics)::Bool = true
@inline eval_b0(
    ::SixMomentPhysics{NF, NV, false, BF, FT}, ::FT, ::FT, ::FT,
) where {NF, NV, BF, FT <: AbstractFloat} = (zero(FT), zero(FT), zero(FT))

@inline function eval_b0(
        phys::SixMomentPhysics{NF, NV, true, BF, FT}, x::FT, y::FT, z::FT,
    )::NTuple{3, FT} where {NF, NV, BF <: AbstractMagneticField, FT <: AbstractFloat}
    b = phys.b0_field(x, y, z)
    return (FT(b[1]), FT(b[2]), FT(b[3]))
end

@inline function cons_to_prim(
        ::SixMomentPhysics{NF, NV, UseB0, BF, FT}, u::SVector{NV, FT},
    )::SVector{NV, FT} where {NF, NV, UseB0, BF, FT <: AbstractFloat}
    Eq = SixMomentEq{NF}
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
        ::SixMomentPhysics{NF, NV, UseB0, BF, FT}, w::SVector{NV, FT},
    )::SVector{NV, FT} where {NF, NV, UseB0, BF, FT <: AbstractFloat}
    Eq = SixMomentEq{NF}
    u = MVector{NV, FT}(w)
    @inbounds for f in 1:NF
        rho = w[iFluidRho(Eq, f)]
        u[iFluidMx(Eq, f)] = rho * w[iFluidMx(Eq, f)]
        u[iFluidMy(Eq, f)] = rho * w[iFluidMy(Eq, f)]
        u[iFluidMz(Eq, f)] = rho * w[iFluidMz(Eq, f)]
    end
    return SVector{NV, FT}(u)
end

@inline _fixed_boundary_cons(phys::SixMomentPhysics) = prim_to_cons_state(phys, phys.fixed_state)
@inline _body_cons_state(phys::SixMomentPhysics) = prim_to_cons_state(phys, phys.body_state)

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
        phys::SixMomentPhysics{NF, NV, UseB0, BF, FT}, w::SVector{NV, FT},
        dir::Int, b0::NTuple{3, FT} = (zero(FT), zero(FT), zero(FT)),
    ) where {NF, NV, UseB0, BF, FT <: AbstractFloat}
    Eq = SixMomentEq{NF}
    NFLX = nflux(Eq)
    z0 = zero(FT)
    o1 = one(FT)
    half = FT(0.5)
    tiny = FT === Float64 ? 1.0e-30 : FT(1.0e-20)
    F = MVector{NFLX, FT}(undef)
    U = MVector{NFLX, FT}(undef)
    fill!(F, z0)
    @inbounds for n in 1:NV
        U[n] = w[n]
    end

    nx = dir == 1 ? o1 : z0
    ny = dir == 2 ? o1 : z0
    nz = dir == 3 ? o1 : z0

    bx = w[iBx(Eq)]; by = w[iBy(Eq)]; bz = w[iBz(Eq)]
    ex = w[iEx(Eq)]; ey = w[iEy(Eq)]; ez = w[iEz(Eq)]
    hb = w[iHypB(Eq)]; he = w[iHypE(Eq)]

    fbx = bx + b0[1]; fby = by + b0[2]; fbz = bz + b0[3]
    fb2 = fbx * fbx + fby * fby + fbz * fbz
    fbn = dir == 1 ? fbx : (dir == 2 ? fby : fbz)
    inv_fb2 = fb2 > z0 ? (o1 / max(tiny, fb2)) : z0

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
        e_hd = phys.inv_gamma_m1[f] * pr + half * rho * (ux * ux + uy * uy + uz * uz)
        U[NV + f] = e_hd

        # Gyrotropic pressure tensor P = p_perp I + (p_par - p_perp) b b
        p_perp = pr + half * (pr - ppar)
        dp_per_b = FT(1.5) * (ppar - pr) * fbn * inv_fb2

        F[ir] = rho_un
        F[imx] = rho_un * ux + p_perp * nx + fbx * dp_per_b
        F[imy] = rho_un * uy + p_perp * ny + fby * dp_per_b
        F[imz] = rho_un * uz + p_perp * nz + fbz * dp_per_b
        F[ipp] = un * ppar
        F[ip] = un * pr
        F[NV + f] = un * (e_hd + p_perp) + dp_per_b * (ux * fbx + uy * fby + uz * fbz)
    end

    # Symmetric GLM Maxwell fluxes:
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

    return SVector{NFLX, FT}(F), SVector{NFLX, FT}(U)
end

# Per-fluid anisotropic CGL acoustic speed along direction `dir`
@inline function _sixmom_fluid_cs(
        phys::SixMomentPhysics{NF, NV, UseB0, BF, FT}, w::SVector{NV, FT}, f::Int,
        dir::Int, b0::NTuple{3, FT},
    )::FT where {NF, NV, UseB0, BF, FT <: AbstractFloat}
    Eq = SixMomentEq{NF}
    z0 = zero(FT)
    o1 = one(FT)
    two = FT(2)
    three = FT(3)
    tiny = FT === Float64 ? 1.0e-30 : FT(1.0e-20)
    rho = max(tiny, w[iFluidRho(Eq, f)])
    p = max(z0, w[iFluidP(Eq, f)])
    ppar = clamp(w[iFluidPpar(Eq, f)], z0, three * p)
    pperp = FT(0.5) * (three * p - ppar)
    fbx = w[iBx(Eq)] + b0[1]; fby = w[iBy(Eq)] + b0[2]; fbz = w[iBz(Eq)] + b0[3]
    fb2 = fbx * fbx + fby * fby + fbz * fbz
    if fb2 > z0
        fbn = dir == 1 ? fbx : (dir == 2 ? fby : fbz)
        bn2_b2 = (fbn * fbn) / fb2
        cs2 = max(
            three * ppar * bn2_b2 + two * pperp * (o1 - bn2_b2),
            pperp * bn2_b2 + two * pperp * (o1 - bn2_b2),
        ) / rho
        return sqrt(max(z0, cs2))
    else
        return sqrt(max(z0, max(phys.gamma[f] * p, three * ppar, two * pperp) / rho))
    end
end

# Anisotropic Boris fast magnetosonic speed (matching FLX FiveMomentPhysics::boris_cmax)
@inline function _sixmom_boris_cmax(
        phys::SixMomentPhysics{NF, NV, UseB0, BF, FT}, w::SVector{NV, FT},
        dir::Int, b0::NTuple{3, FT},
    )::FT where {NF, NV, UseB0, BF, FT <: AbstractFloat}
    Eq = SixMomentEq{NF}
    z0 = zero(FT)
    o1 = one(FT)
    half = FT(0.5)
    two = FT(2)
    three = FT(3)
    four = FT(4)
    tiny = FT === Float64 ? 1.0e-30 : FT(1.0e-20)
    inv_rho = o1 / max(tiny, w[iFluidRho(Eq, 1)])
    p_tot = z0
    ppar_tot = z0
    @inbounds for f in 1:NF
        pf = max(z0, w[iFluidP(Eq, f)])
        p_tot += pf
        ppar_tot += clamp(w[iFluidPpar(Eq, f)], z0, three * pf)
    end
    fbx = w[iBx(Eq)] + b0[1]; fby = w[iBy(Eq)] + b0[2]; fbz = w[iBz(Eq)] + b0[3]
    fb2 = fbx * fbx + fby * fby + fbz * fbz
    fbn = dir == 1 ? fbx : (dir == 2 ? fby : fbz)

    if fb2 > z0
        pperp_tot = half * (three * p_tot - ppar_tot)
        bn_inv_b2 = (fbn * fbn) / fb2
        sound2 = inv_rho * (two * pperp_tot + (two * ppar_tot - pperp_tot) * bn_inv_b2)
        is_aniso = true
    else
        pperp_tot = p_tot
        bn_inv_b2 = z0
        sound2 = inv_rho * phys.gamma[1] * p_tot
        is_aniso = false
    end

    alfven2 = inv_rho * fb2
    alfven2_n = inv_rho * (fbn * fbn)
    un = dir == 1 ? w[iFluidMx(Eq, 1)] : (dir == 2 ? w[iFluidMy(Eq, 1)] : w[iFluidMz(Eq, 1)])
    gamma_a2 = o1 / (o1 + alfven2 * phys.inv_c_light2)
    gamma_u2 = max(z0, o1 - gamma_a2 * un * un * phys.inv_c_light2)
    sound2_boris = sound2 * gamma_a2 * (o1 + alfven2_n * phys.inv_c_light2)
    alfven2_boris = alfven2 * gamma_a2 * gamma_u2
    alfven2_n_boris = alfven2_n * gamma_a2 * gamma_u2
    fast2 = sound2_boris + alfven2_boris

    discr = if is_aniso
        pp_r = pperp_tot * inv_rho
        pa_r = ppar_tot * inv_rho
        sqrt(
            max(
                z0,
                fast2 * fast2 + four * (
                    pp_r * pp_r * bn_inv_b2 * (o1 - bn_inv_b2) -
                        three * pa_r * pp_r * bn_inv_b2 * (two - bn_inv_b2) +
                        three * (pa_r * bn_inv_b2)^2 -
                        three * pa_r * alfven2_n_boris
                ),
            ),
        )
    else
        sqrt(max(z0, fast2 * fast2 - four * sound2 * alfven2_n_boris))
    end
    fast = sqrt(half * (fast2 + discr))
    slow = sqrt(half * max(z0, fast2 - discr))
    un_boris = un * gamma_a2
    return max(abs(un_boris) + fast, abs(un) + slow)
end

@inline function face_flux(
        phys::SixMomentPhysics{NF, NV, UseB0, BF, FT}, ::Flx,
        wL::SVector{NV, FT}, wR::SVector{NV, FT},
        dir::Int, b0::NTuple{3, FT},
    ) where {NF, NV, UseB0, BF, FT <: AbstractFloat, Flx <: AbstractFluxScheme}
    Eq = SixMomentEq{NF}
    NFC = nface_comp(phys)
    z0 = zero(FT)
    o1 = one(FT)
    half = FT(0.5)

    fL, uL = physical_flux(phys, wL, dir, b0)
    fR, uR = physical_flux(phys, wR, dir, b0)
    wHat = half * (wL + wR)
    c_boris = _sixmom_boris_cmax(phys, wHat, dir, b0)

    out = MVector{NFC, FT}(undef)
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
            c_use = f == 1 ? max(c_f, c_boris) : c_f
            for n in idx0:idx1
                out[n] = half * (fL[n] + fR[n] - c_use * (uR[n] - uL[n]))
            end
            out[ie] = half * (fL[ie] + fR[ie] - c_use * (uR[ie] - uL[ie]))
        end
    end

    # Exact upwind Riemann solver for linear GLM Maxwell equations (eigenvalues ±c)
    c_em = max(phys.c_light, c_max_fluid)
    @inbounds for n in iBx(Eq):iHypE(Eq)
        out[n] = half * (fL[n] + fR[n] - c_em * (uR[n] - uL[n]))
    end

    # Auxiliary face averages for cell-centered divergence/gradient sources
    @inbounds begin
        out[icmax(phys)] = c_em
        out[_sixmom_ibn(phys)] = half * (wL[iBx(Eq) + dir - 1] + wR[iBx(Eq) + dir - 1])
        for f in 1:NF
            iu_d = iFluidMx(Eq, f) + dir - 1
            out[_sixmom_iun(phys, f)] = half * (wL[iu_d] + wR[iu_d])
            out[_sixmom_iuavg(phys, f, 1)] = half * (wL[iFluidMx(Eq, f)] + wR[iFluidMx(Eq, f)])
            out[_sixmom_iuavg(phys, f, 2)] = half * (wL[iFluidMy(Eq, f)] + wR[iFluidMy(Eq, f)])
            out[_sixmom_iuavg(phys, f, 3)] = half * (wL[iFluidMz(Eq, f)] + wR[iFluidMz(Eq, f)])
        end
    end
    return SVector{NFC, FT}(out)
end

@inline function _sixmom_energy(
        phys::SixMomentPhysics{NF, NV, UseB0, BF, FT}, u, f::Int,
    )::FT where {NF, NV, UseB0, BF, FT <: AbstractFloat}
    Eq = SixMomentEq{NF}
    tiny = FT === Float64 ? 1.0e-30 : FT(1.0e-20)
    rho = max(tiny, u[iFluidRho(Eq, f)])
    mx = u[iFluidMx(Eq, f)]; my = u[iFluidMy(Eq, f)]; mz = u[iFluidMz(Eq, f)]
    return phys.inv_gamma_m1[f] * u[iFluidP(Eq, f)] + FT(0.5) * (mx * mx + my * my + mz * mz) / rho
end

@inline function _stage_decay_factors(
        phys::SixMomentPhysics{NF, NV, UseB0, BF, FT}, dt::FT, stage::StageInfo,
    ) where {NF, NV, UseB0, BF, FT <: AbstractFloat}
    if stage.is_time_accurate && stage.i_stage == stage.n_stage
        o1 = one(FT)
        z0 = zero(FT)
        db = phys.hyp_decay > z0 ? exp(-dt * phys.c_light * phys.hyp_decay) : o1
        de = phys.hyp_e_decay > z0 ? exp(-dt * phys.c_light * phys.hyp_e_decay) : o1
        return (db, de)
    end
    return nothing
end

@inline function update_cell(
        phys::SixMomentPhysics{NF, NV, UseB0, BF, FT},
        u0::SVector{NV, FT}, u::SVector{NV, FT}, R::SVector{NFLX, FT},
        face_lo::NTuple{3, SVector{NFC, FT}}, face_hi::NTuple{3, SVector{NFC, FT}},
        inv_dx::NTuple{3, FT}, xyz::NTuple{3, FT},
        dt::FT, stage::StageInfo, decay = nothing,
    )::Tuple{SVector{NV, FT}, Bool} where {NF, NV, UseB0, BF, FT <: AbstractFloat, NFLX, NFC}
    Eq = SixMomentEq{NF}
    z0 = zero(FT)
    o1 = one(FT)
    half = FT(0.5)
    two = FT(2)
    three = FT(3)
    tiny = FT === Float64 ? 1.0e-30 : FT(1.0e-20)
    add_old = add_to_old_state(stage)
    base = add_old ? u0 : u
    is_conserv = !phys.use_non_conservative
    b0 = eval_b0(phys, xyz[1], xyz[2], xyz[3])

    src = MVector{NFLX, FT}(undef)
    fill!(src, z0)

    bx_u = u[iBx(Eq)] + b0[1]; by_u = u[iBy(Eq)] + b0[2]; bz_u = u[iBz(Eq)] + b0[3]
    b_abs = sqrt(bx_u * bx_u + by_u * by_u + bz_u * bz_u)
    bu_x = b_abs > z0 ? bx_u / b_abs : z0
    bu_y = b_abs > z0 ? by_u / b_abs : z0
    bu_z = b_abs > z0 ? bz_u / b_abs : z0

    @inbounds for f in 1:NF
        i_un = _sixmom_iun(phys, f)
        div_u = (face_hi[1][i_un] - face_lo[1][i_un]) * inv_dx[1] +
            (face_hi[2][i_un] - face_lo[2][i_un]) * inv_dx[2] +
            (face_hi[3][i_un] - face_lo[3][i_un]) * inv_dx[3]

        bb_grad_u = z0
        if b_abs > z0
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
        src[ipp] -= two * ppar_c * bb_grad_u
        src[ip] += (p_c - ppar_c) * bb_grad_u - (p_c - ppar_c / three) * div_u
    end

    # Optional 8-wave div B source with charge-weighted ion velocity (matching FLX)
    if phys.use_divb_source
        i_bn = _sixmom_ibn(phys)
        div_b = (face_hi[1][i_bn] - face_lo[1][i_bn]) * inv_dx[1] +
            (face_hi[2][i_bn] - face_lo[2][i_bn]) * inv_dx[2] +
            (face_hi[3][i_bn] - face_lo[3][i_bn]) * inv_dx[3]
        rq_pos = z0
        jx_pos = z0; jy_pos = z0; jz_pos = z0
        @inbounds for f in 1:NF
            qm_f = phys.q_over_m[f]
            if qm_f > z0
                rq_pos += qm_f * u[iFluidRho(Eq, f)]
                jx_pos += qm_f * u[iFluidMx(Eq, f)]
                jy_pos += qm_f * u[iFluidMy(Eq, f)]
                jz_pos += qm_f * u[iFluidMz(Eq, f)]
            end
        end
        if rq_pos > tiny
            inv_rq = o1 / rq_pos
            src[iBx(Eq)] -= div_b * jx_pos * inv_rq
            src[iBy(Eq)] -= div_b * jy_pos * inv_rq
            src[iBz(Eq)] -= div_b * jz_pos * inv_rq
        else
            inv_r1 = o1 / max(tiny, u[iFluidRho(Eq, 1)])
            src[iBx(Eq)] -= div_b * u[iFluidMx(Eq, 1)] * inv_r1
            src[iBy(Eq)] -= div_b * u[iFluidMy(Eq, 1)] * inv_r1
            src[iBz(Eq)] -= div_b * u[iFluidMz(Eq, 1)] * inv_r1
        end
    end

    # Charge density source of HypE: (c / ε0) ρ_q = c^3 ∑ (q/m)_f ρ_f
    rho_q = z0
    @inbounds for f in 1:NF
        rho_q += phys.q_over_m[f] * u[iFluidRho(Eq, f)]
    end
    src[iHypE(Eq)] += phys.c_light * phys.c_light2 * rho_q

    # 2. Explicit hyperbolic + explicit source update from `base`
    unew = MVector{NV, FT}(undef)
    is_bad = false
    rho_floor = phys.rho_min > z0 ? phys.rho_min : tiny
    p_floor = phys.p_min > z0 ? phys.p_min : tiny
    @inbounds for n in 1:NV
        unew[n] = base[n] + dt * (R[n] + src[n])
    end

    # Conservative hydrodynamic energy update (before point-implicit Lorentz coupling)
    e_expl = MVector{NF, FT}(undef)
    @inbounds for f in 1:NF
        ir = iFluidRho(Eq, f); ip = iFluidP(Eq, f)
        if !(unew[ir] > z0)
            is_bad = true
            unew[ir] = rho_floor
        elseif phys.rho_min >= z0 && unew[ir] < phys.rho_min
            unew[ir] = rho_floor
        end
        if is_conserv
            e_b = _sixmom_energy(phys, base, f)
            e_n = e_b + dt * (R[NV + f] + src[NV + f])
            e_expl[f] = e_n
            mx = unew[iFluidMx(Eq, f)]; my = unew[iFluidMy(Eq, f)]; mz = unew[iFluidMz(Eq, f)]
            unew[ip] = phys.gamma_m1[f] * (e_n - half * (mx * mx + my * my + mz * mz) / unew[ir])
        else
            e_expl[f] = _sixmom_energy(phys, unew, f)
        end
    end

    # 3. Exact point-implicit Lorentz & current coupling for (M_1..M_NF, E):
    if phys.use_point_implicit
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

            if is_conserv
                mx_bar = om_b * mx0 + beta_stage * mx_n
                my_bar = om_b * my0 + beta_stage * my_n
                mz_bar = om_b * mz0 + beta_stage * mz_n
                work = phys.q_over_m[f] * (mx_bar * ex_bar + my_bar * ey_bar + mz_bar * ez_bar)
                e_new = e_expl[f] + dt * work
                unew[ip] = phys.gamma_m1[f] * (e_new - half * (mx_n * mx_n + my_n * my_n + mz_n * mz_n) / unew[ir])
            end
        end
    end

    # 4. SSP-RK conservative convex combination if !add_old && i_stage > 1
    if !add_old && stage.i_stage > 1
        c1 = rk_old_weight(FT, stage)
        c2 = o1 - c1
        if is_conserv
            @inbounds for f in 1:NF
                ir = iFluidRho(Eq, f); imx = iFluidMx(Eq, f); imy = iFluidMy(Eq, f); imz = iFluidMz(Eq, f)
                ipp = iFluidPpar(Eq, f); ip = iFluidP(Eq, f)
                e0_f = _sixmom_energy(phys, u0, f)
                e1_f = _sixmom_energy(phys, unew, f)
                rho_c = c1 * u0[ir] + c2 * unew[ir]
                if !(rho_c > z0)
                    is_bad = true
                    rho_c = rho_floor
                elseif phys.rho_min >= z0 && rho_c < phys.rho_min
                    rho_c = rho_floor
                end
                mx_c = c1 * u0[imx] + c2 * unew[imx]
                my_c = c1 * u0[imy] + c2 * unew[imy]
                mz_c = c1 * u0[imz] + c2 * unew[imz]
                e_c = c1 * e0_f + c2 * e1_f
                unew[ir] = rho_c
                unew[imx] = mx_c; unew[imy] = my_c; unew[imz] = mz_c
                unew[ipp] = c1 * u0[ipp] + c2 * unew[ipp]
                unew[ip] = phys.gamma_m1[f] * (e_c - half * (mx_c * mx_c + my_c * my_c + mz_c * mz_c) / rho_c)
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
        if !(p_n > z0)
            is_bad = true
            p_n = p_floor
        elseif phys.p_min >= z0 && p_n < phys.p_min
            p_n = p_floor
        end
        unew[ip] = p_n

        pp_n = unew[ipp]
        if !(pp_n > z0) || pp_n > three * p_n
            is_bad = true
        end
        pp_lo = phys.p_min >= z0 ? p_floor : tiny
        unew[ipp] = clamp(pp_n, pp_lo, three * p_n - two * pp_lo)
    end
    @inbounds for n in 1:NV
        isnan(unew[n]) && (is_bad = true)
    end

    # 6. GLM divergence-cleaning damping on final stage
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

"""
    after_step_cell(phys::SixMomentPhysics{NF, NV}, u, dt) -> SVector{NV, FT}

Post-step anisotropy realizability and kinetic instability relaxation (`fix_anisotropy`,
matching C++ FLX `FiveMomentPhysics::after_step` / BATS-R-US `#ANISOTROPICPRESSURE`).
"""
@inline function after_step_cell(
        phys::SixMomentPhysics{NF, NV, UseB0, BF, FT}, u::SVector{NV, FT}, dt::FT,
        b0::NTuple{3, FT} = (zero(FT), zero(FT), zero(FT)),
    )::SVector{NV, FT} where {NF, NV, UseB0, BF, FT <: AbstractFloat}
    Eq = SixMomentEq{NF}
    z0 = zero(FT)
    dt > z0 || return u
    half = FT(0.5)
    three = FT(3)
    tiny = FT === Float64 ? 1.0e-30 : FT(1.0e-20)
    tiny_b = FT === Float64 ? 1.0e-8 : FT(1.0e-6)
    out = MVector{NV, FT}(u)
    fbx = u[iBx(Eq)] + b0[1]; fby = u[iBy(Eq)] + b0[2]; fbz = u[iBz(Eq)] + b0[3]
    b2 = fbx * fbx + fby * fby + fbz * fbz
    b_abs = sqrt(b2)
    p_floor = phys.p_min > z0 ? phys.p_min : tiny

    @inbounds for f in 1:NF
        ipp = iFluidPpar(Eq, f); ip = iFluidP(Eq, f)
        p = max(p_floor, out[ip])
        ppar = clamp(out[ipp], p_floor, three * p - FT(2) * p_floor)
        out[ipp] = ppar

        const_tau = phys.use_constant_tau[f]
        t_inst = phys.tau_instability[f]
        t_glob = phys.tau_global[f]
        do_instab = !const_tau || t_inst >= z0
        (do_instab || t_glob > z0) || continue

        pperp = half * (three * p - ppar)
        inv_gyro = phys.mass_per_charge[f] / max(tiny_b, b_abs)

        dp = z0
        if t_glob > z0
            dp = dt * (p - ppar) / (dt + t_glob)
        end

        if do_instab
            if ppar - pperp > b2
                ppar_over = ppar - p - FT(2 / 3) * b2
                tau = if const_tau
                    t_inst
                else
                    deltapf = FT(1.5) * ppar_over
                    FT(2) * inv_gyro * sqrt(max(three * ppar * (pperp - FT(0.25) * ppar), tiny_b)) / max(tiny, deltapf)
                end
                dp = min(dp, -dt * ppar_over / (dt + tau))
            else
                if pperp * pperp > ppar * pperp + half * b2 * ppar
                    ppar_over = (b2 + FT(6) * p - sqrt(b2 * b2 + FT(12) * b2 * p + FT(9) * p * p)) / three - ppar
                    tau = if const_tau
                        t_inst
                    else
                        deltapm = pperp - ppar - half * b2 * ppar / max(tiny, pperp)
                        FT(0.75) * inv_gyro * sqrt(FT(2.5) * ppar / max(tiny, deltapm))
                    end
                    dp = max(dp, dt * ppar_over / (dt + tau))
                end
                if pperp > ppar + FT(0.3) * sqrt(half * b2 * ppar)
                    r = sqrt(FT(0.01) * b2 + FT(2) * p) - FT(0.1) * b_abs
                    ppar_over = half * r * r - ppar
                    tau = const_tau ? t_inst : (FT(100) * inv_gyro)
                    dp = max(dp, dt * ppar_over / (dt + tau))
                end
            end
        end

        out[ipp] = clamp(ppar + dp, p_floor, three * p - FT(2) * p_floor)
    end
    return SVector{NV, FT}(out)
end

@inline function _cell_wave_rate(
        phys::SixMomentPhysics{NF, NV, UseB0, BF, FT}, uc::SVector{NV, FT},
        plo::NTuple{3, FT}, dx::NTuple{3, FT},
        inv_dx::NTuple{3, FT}, active::NTuple{3, Bool},
        i::Int, j::Int, k::Int,
    )::FT where {NF, NV, UseB0, BF, FT <: AbstractFloat}
    Eq = SixMomentEq{NF}
    w = cons_to_prim(phys, uc)
    z0 = zero(FT)
    b0 = has_b0(phys) ? eval_b0(phys, cell_center(plo, dx, i, j, k)...) : (z0, z0, z0)
    rate = z0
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
    use_b0_flag = has_b0(phys)
    has_body = solver.grid.config.use_body

    fill_ghost_cells!(solver, solver.time)
    if solver.grid.is_gpu
        _gpu_correct_electron_fluid!(solver, correct_efield, electron_fluid)
        average_down!(solver)
        fill_ghost_cells!(solver, solver.time)
        solver.dt = compute_dt(solver)
        return solver
    end
    for lev in 0:(n_levels(solver.grid) - 1)
        plo = AMReX.prob_lo(solver.grid, lev)
        dx = AMReX.cell_size(solver.grid, lev)
        inv_dx = AMReX.inv_cell_size(solver.grid, lev)
        u_mf = solver.state_new[lev + 1]
        cs_mf = solver.grid.cell_status[lev + 1]
        AMReX.each_fab(u_mf) do mfi, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            cs_arr = AMReX.iarray4(cs_mf, mfi)
            @inbounds for k in rz, j in ry, i in rx
                has_body && Bit.is_body(cs_arr[i, j, k, 1]) && continue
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
                    b0 = use_b0_flag ? eval_b0(phys, cell_center(plo, dx, i, j, k)...) : (0.0, 0.0, 0.0)
                    bx = arr[i, j, k, iBx(Eq)] + b0[1]
                    by = arr[i, j, k, iBy(Eq)] + b0[2]
                    bz = arr[i, j, k, iBz(Eq)] + b0[3]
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
