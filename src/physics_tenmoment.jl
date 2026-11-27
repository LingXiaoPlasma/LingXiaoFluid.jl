# Ten-Moment Multi-Fluid Maxwell Physics (following Gkeyll: Hakim 2008; Wang et al. 2015, 2020)

"""
    TenMomentPhysics{NF, NV}

`NF`-fluid ten-moment plasma evolving density `ρ`, momentum `M`, and the full symmetric
pressure tensor `P = (Pxx, Pxy, Pxz, Pyy, Pyz, Pzz)` per fluid coupled to Maxwell's equations
(`Bx, By, Bz, Ex, Ey, Ez, HypB, HypE`), following the Gkeyll multi-fluid formulation:
- Conservative hyperbolic evolution of `(ρ, M, P_ij + M_i M_j / ρ)` with exact 10-moment
  characteristic wave speeds `u_d ± √(3 P_dd / ρ)` (Hakim 2008)
- `RusanovFlux` (per-fluid Lax-Friedrichs) and `LindeFlux` (per-fluid SPD-preserving HLL),
  coupled with exact upwind symmetric GLM Maxwell fluxes
- Exact point-implicit `(3NF + 3)×(3NF + 3)` Lorentz + displacement-current solve for `(M, E)`
- Exact 3D Rodrigues pressure-tensor rotation `P ← R(Ω_c Δt) P R(Ω_c Δt)ᵀ` (Wang et al. 2020),
  preserving symmetry, eigenvalues, trace, and SPD realizability for arbitrary `Ω_c Δt`
- Gkeyll local `k0` Hammett-Perkins relaxation closure `∂_m q_ijm = |k0| v_th (P_ij - p δ_ij)`
  plus optional collisional isotropization `nu_iso` solved analytically via exact exponential decay
"""
struct TenMomentPhysics{NF, NV} <: AbstractPhysics{TenMomentEq{NF}}
    q_over_m::SVector{NF, Float64}
    c_light::Float64
    c_light2::Float64
    inv_c_light2::Float64
    hyp_decay::Float64
    use_point_implicit::Bool
    beta_point_impl::Float64
    k0::SVector{NF, Float64}
    nu_iso::SVector{NF, Float64}
    rho_min::Float64
    p_min::Float64
    fixed_state::SVector{NV, Float64}
end

function TenMomentPhysics(
        ::Type{TenMomentEq{NF}} = TenMomentEq{2};
        q_over_m::Union{Real, AbstractVector{<:Real}, Tuple} = NF == 2 ? (1.0, -25.0) : ntuple(f -> f == NF ? -25.0 : 1.0, NF),
        c_light::Float64 = 10.0,
        hyp_decay::Float64 = 0.1,
        use_point_implicit::Bool = true,
        beta_point_impl::Float64 = 0.5,
        k0::Union{Real, AbstractVector{<:Real}, Tuple} = 0.0,
        nu_iso::Union{Real, AbstractVector{<:Real}, Tuple} = 0.0,
        rho_min::Float64 = 1.0e-10,
        p_min::Float64 = 1.0e-10,
        fixed_state = nothing,
    ) where {NF}
    nv = nvar(TenMomentEq{NF})
    qm = _to_fluid_svec(Float64, q_over_m, Val(NF))
    k0_vec = _to_fluid_svec(Float64, k0, Val(NF))
    nu_vec = _to_fluid_svec(Float64, nu_iso, Val(NF))
    fstate = fixed_state === nothing ?
        _default_tenmom_prim(TenMomentEq{NF}) :
        SVector{nv, Float64}(fixed_state)
    c2 = c_light * c_light
    return TenMomentPhysics{NF, nv}(
        qm, c_light, c2, 1.0 / c2,
        hyp_decay, use_point_implicit, beta_point_impl,
        k0_vec, nu_vec, rho_min, p_min, fstate,
    )
end

function _default_tenmom_prim(::Type{TenMomentEq{NF}}) where {NF}
    Eq = TenMomentEq{NF}
    nv = nvar(Eq)
    v = MVector{nv, Float64}(undef)
    fill!(v, 0.0)
    @inbounds for f in 1:NF
        v[iFluidRho(Eq, f)] = 1.0
        v[iFluidPxx(Eq, f)] = 1.0
        v[iFluidPyy(Eq, f)] = 1.0
        v[iFluidPzz(Eq, f)] = 1.0
    end
    return SVector{nv, Float64}(v)
end

@inline nface_comp(::TenMomentPhysics{NF}) where {NF} = nflux(TenMomentEq{NF}) + 1
@inline icmax(::TenMomentPhysics{NF}) where {NF} = nflux(TenMomentEq{NF}) + 1
@inline has_b0(::TenMomentPhysics)::Bool = false
@inline function has_after_step(phys::TenMomentPhysics{NF})::Bool where {NF}
    @inbounds for f in 1:NF
        (abs(phys.k0[f]) > 0.0 || phys.nu_iso[f] > 0.0) && return true
    end
    return false
end
@inline eval_b0(::TenMomentPhysics, ::Float64, ::Float64, ::Float64)::NTuple{3, Float64} = (0.0, 0.0, 0.0)

# ==============================================================================
# Pressure Tensor SPD Realizability & Exact 3D Rodrigues Rotation
# ==============================================================================

"""
    is_spd_pressure(pxx, pxy, pxz, pyy, pyz, pzz; tol=0.0) -> Bool

Check whether the symmetric 3×3 pressure tensor is strictly positive definite via Sylvester's criterion.
"""
@inline function is_spd_pressure(
        pxx::Float64, pxy::Float64, pxz::Float64,
        pyy::Float64, pyz::Float64, pzz::Float64;
        tol::Float64 = 0.0,
    )::Bool
    (pxx > tol && pyy > tol && pzz > tol) || return false
    m2 = pxx * pyy - pxy * pxy
    m2 > tol || return false
    det_p = pxx * (pyy * pzz - pyz * pyz) -
        pxy * (pxy * pzz - pyz * pxz) +
        pxz * (pxy * pyz - pyy * pxz)
    return det_p > tol
end

# Trace-preserving SPD projection for rare non-realizable states (zero allocation)
@inline function _enforce_spd_pressure(
        pxx::Float64, pxy::Float64, pxz::Float64,
        pyy::Float64, pyz::Float64, pzz::Float64,
        p_min::Float64,
    )::Tuple{Float64, Float64, Float64, Float64, Float64, Float64, Bool}
    p_floor = p_min > 0.0 ? p_min : 1.0e-30
    min_req = p_min >= 0.0 ? p_floor : 0.0
    if pxx > min_req && pyy > min_req && pzz > min_req &&
            is_spd_pressure(pxx, pxy, pxz, pyy, pyz, pzz; tol = 0.0)
        return pxx, pxy, pxz, pyy, pyz, pzz, false
    end

    dxx = (isfinite(pxx) && pxx > p_floor) ? pxx : p_floor
    dyy = (isfinite(pyy) && pyy > p_floor) ? pyy : p_floor
    dzz = (isfinite(pzz) && pzz > p_floor) ? pzz : p_floor
    oxy = isfinite(pxy) ? pxy : 0.0
    oxz = isfinite(pxz) ? pxz : 0.0
    oyz = isfinite(pyz) ? pyz : 0.0

    tol2 = 1.0e-12 * dxx * dyy
    tol3 = 1.0e-12 * dxx * dyy * dzz

    m2_full = dxx * dyy - oxy * oxy
    det_full = dxx * (dyy * dzz - oyz * oyz) -
        oxy * (oxy * dzz - oyz * oxz) +
        oxz * (oxy * oyz - dyy * oxz)
    if m2_full > tol2 && det_full > tol3
        return dxx, oxy, oxz, dyy, oyz, dzz, true
    end

    # Scale off-diagonals by s ∈ [0, 1) via bisection, preserving diagonal pressures & Tr(P)
    s_lo = 0.0
    s_hi = 1.0
    @inbounds for _ in 1:16
        s = 0.5 * (s_lo + s_hi)
        sxy = s * oxy; sxz = s * oxz; syz = s * oyz
        m2 = dxx * dyy - sxy * sxy
        det_p = dxx * (dyy * dzz - syz * syz) -
            sxy * (sxy * dzz - syz * sxz) +
            sxz * (sxy * syz - dyy * sxz)
        if m2 > tol2 && det_p > tol3
            s_lo = s
        else
            s_hi = s
        end
    end
    return dxx, s_lo * oxy, s_lo * oxz, dyy, s_lo * oyz, dzz, true
end

"""
    rotate_pressure_tensor(pxx, pxy, pxz, pyy, pyz, pzz, bx, by, bz, qm, dt) -> NTuple{6, Float64}

Exact analytical solution to the 10-moment magnetic pressure-tensor rotation ODE
`dP/dt = Ω P + P Ωᵀ` (`Ω v = (q/m) v × B`) via Rodrigues' 3D rotation matrix
`P(Δt) = R(θ) P(0) R(θ)ᵀ`, `θ = (q/m) |B| Δt` (Wang et al. 2020, Sec. 3.2).
Preserves symmetry, trace, determinant, eigenvalues, and SPD realizability for arbitrary `|θ|`.
"""
@inline function rotate_pressure_tensor(
        pxx::Float64, pxy::Float64, pxz::Float64,
        pyy::Float64, pyz::Float64, pzz::Float64,
        bx::Float64, by::Float64, bz::Float64,
        qm::Float64, dt::Float64,
    )::NTuple{6, Float64}
    b2 = bx * bx + by * by + bz * bz
    (b2 > 0.0 && qm != 0.0 && dt != 0.0) || return (pxx, pxy, pxz, pyy, pyz, pzz)

    b_abs = sqrt(b2)
    inv_b = 1.0 / b_abs
    ux = bx * inv_b; uy = by * inv_b; uz = bz * inv_b

    theta = qm * b_abs * dt
    s, c = sincos(theta)
    omc = 1.0 - c

    # R = c I + (1 - c) b bᵀ + s K, where K v = v × b
    R = SMatrix{3, 3, Float64}(
        c + omc * ux * ux, omc * uy * ux - s * uz, omc * uz * ux + s * uy,
        omc * ux * uy + s * uz, c + omc * uy * uy, omc * uz * uy - s * ux,
        omc * ux * uz - s * uy, omc * uy * uz + s * ux, c + omc * uz * uz,
    )
    P = SMatrix{3, 3, Float64}(
        pxx, pxy, pxz,
        pxy, pyy, pyz,
        pxz, pyz, pzz,
    )
    Pn = R * P * transpose(R)
    return (
        Pn[1, 1],
        0.5 * (Pn[1, 2] + Pn[2, 1]),
        0.5 * (Pn[1, 3] + Pn[3, 1]),
        Pn[2, 2],
        0.5 * (Pn[2, 3] + Pn[3, 2]),
        Pn[3, 3],
    )
end

# ==============================================================================
# State Conversions & Boundary Helpers
# ==============================================================================

@inline function cons_to_prim(::TenMomentPhysics{NF, NV}, u::SVector{NV, Float64})::SVector{NV, Float64} where {NF, NV}
    Eq = TenMomentEq{NF}
    w = MVector{NV, Float64}(u)
    @inbounds for f in 1:NF
        inv_r = 1.0 / max(1.0e-30, u[iFluidRho(Eq, f)])
        w[iFluidMx(Eq, f)] = u[iFluidMx(Eq, f)] * inv_r
        w[iFluidMy(Eq, f)] = u[iFluidMy(Eq, f)] * inv_r
        w[iFluidMz(Eq, f)] = u[iFluidMz(Eq, f)] * inv_r
    end
    return SVector{NV, Float64}(w)
end

@inline function prim_to_cons_state(::TenMomentPhysics{NF, NV}, w::SVector{NV, Float64})::SVector{NV, Float64} where {NF, NV}
    Eq = TenMomentEq{NF}
    u = MVector{NV, Float64}(w)
    @inbounds for f in 1:NF
        rho = w[iFluidRho(Eq, f)]
        u[iFluidMx(Eq, f)] = rho * w[iFluidMx(Eq, f)]
        u[iFluidMy(Eq, f)] = rho * w[iFluidMy(Eq, f)]
        u[iFluidMz(Eq, f)] = rho * w[iFluidMz(Eq, f)]
    end
    return SVector{NV, Float64}(u)
end

@inline _fixed_boundary_cons(phys::TenMomentPhysics) = prim_to_cons_state(phys, phys.fixed_state)
@inline _body_cons_state(phys::TenMomentPhysics) = _fixed_boundary_cons(phys)

@inline function _reflect_sign(::Type{TenMomentEq{NF}}, dir::Int, n::Int)::Float64 where {NF}
    Eq = TenMomentEq{NF}
    for f in 1:NF
        (n == iFluidMx(Eq, f) + dir - 1) && return -1.0
        # Under reflection x_d -> -x_d, off-diagonal stress P_ij flips sign iff i==d xor j==d
        if dir == 1
            (n == iFluidPxy(Eq, f) || n == iFluidPxz(Eq, f)) && return -1.0
        elseif dir == 2
            (n == iFluidPxy(Eq, f) || n == iFluidPyz(Eq, f)) && return -1.0
        else
            (n == iFluidPxz(Eq, f) || n == iFluidPyz(Eq, f)) && return -1.0
        end
    end
    # Perfectly conducting reflecting wall for Maxwell + GLM: normal B odd, tangential E odd, HypB even, HypE odd
    (n == iBx(Eq) + dir - 1) && return -1.0
    if n >= iEx(Eq) && n <= iEz(Eq)
        return (n == iEx(Eq) + dir - 1) ? 1.0 : -1.0
    end
    (n == iHypE(Eq)) && return -1.0
    return 1.0
end

# ==============================================================================
# Physical & Numerical Fluxes (Gkeyll 10-Moment + Symmetric GLM Maxwell)
# ==============================================================================

"""
    physical_flux(phys::TenMomentPhysics{NF, NV}, w, dir, b0=(0,0,0)) -> (F, U)

Compute the exact conservative 10-moment physical flux `F` and conservative state `U`
(with `P_ij + ρ u_i u_j` in the pressure-tensor slots) along coordinate direction `dir ∈ (1, 2, 3)`.
"""
@inline function physical_flux(
        phys::TenMomentPhysics{NF, NV}, w::SVector{NV, Float64},
        dir::Int, ::NTuple{3, Float64} = (0.0, 0.0, 0.0),
    ) where {NF, NV}
    Eq = TenMomentEq{NF}
    F = MVector{NV, Float64}(undef)
    U = MVector{NV, Float64}(undef)

    nx = dir == 1 ? 1.0 : 0.0
    ny = dir == 2 ? 1.0 : 0.0
    nz = dir == 3 ? 1.0 : 0.0

    @inbounds for f in 1:NF
        ir = iFluidRho(Eq, f)
        imx = iFluidMx(Eq, f); imy = iFluidMy(Eq, f); imz = iFluidMz(Eq, f)
        ipxx = iFluidPxx(Eq, f); ipxy = iFluidPxy(Eq, f); ipxz = iFluidPxz(Eq, f)
        ipyy = iFluidPyy(Eq, f); ipyz = iFluidPyz(Eq, f); ipzz = iFluidPzz(Eq, f)

        rho = w[ir]
        ux = w[imx]; uy = w[imy]; uz = w[imz]
        pxx = w[ipxx]; pxy = w[ipxy]; pxz = w[ipxz]
        pyy = w[ipyy]; pyz = w[ipyz]; pzz = w[ipzz]

        # Conservative state U = (ρ, ρ u, P_ij + ρ u_i u_j)
        U[ir] = rho
        U[imx] = rho * ux; U[imy] = rho * uy; U[imz] = rho * uz
        U[ipxx] = pxx + rho * ux * ux
        U[ipxy] = pxy + rho * ux * uy
        U[ipxz] = pxz + rho * ux * uz
        U[ipyy] = pyy + rho * uy * uy
        U[ipyz] = pyz + rho * uy * uz
        U[ipzz] = pzz + rho * uz * uz

        # Normal velocity and normal column of symmetric pressure tensor
        if dir == 1
            un = ux; pxn = pxx; pyn = pxy; pzn = pxz
        elseif dir == 2
            un = uy; pxn = pxy; pyn = pyy; pzn = pyz
        else
            un = uz; pxn = pxz; pyn = pyz; pzn = pzz
        end
        rho_un = rho * un

        F[ir] = rho_un
        F[imx] = rho_un * ux + pxn
        F[imy] = rho_un * uy + pyn
        F[imz] = rho_un * uz + pzn
        F[ipxx] = rho_un * ux * ux + un * pxx + 2.0 * ux * pxn
        F[ipxy] = rho_un * ux * uy + un * pxy + ux * pyn + uy * pxn
        F[ipxz] = rho_un * ux * uz + un * pxz + ux * pzn + uz * pxn
        F[ipyy] = rho_un * uy * uy + un * pyy + 2.0 * uy * pyn
        F[ipyz] = rho_un * uy * uz + un * pyz + uy * pzn + uz * pyn
        F[ipzz] = rho_un * uz * uz + un * pzz + 2.0 * uz * pzn
    end

    # Symmetric GLM Maxwell fluxes
    bx = w[iBx(Eq)]; by = w[iBy(Eq)]; bz = w[iBz(Eq)]
    ex = w[iEx(Eq)]; ey = w[iEy(Eq)]; ez = w[iEz(Eq)]
    hb = w[iHypB(Eq)]; he = w[iHypE(Eq)]
    c = phys.c_light; c2 = phys.c_light2

    @inbounds begin
        U[iBx(Eq)] = bx; U[iBy(Eq)] = by; U[iBz(Eq)] = bz
        U[iEx(Eq)] = ex; U[iEy(Eq)] = ey; U[iEz(Eq)] = ez
        U[iHypB(Eq)] = hb; U[iHypE(Eq)] = he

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

    return SVector{NV, Float64}(F), SVector{NV, Float64}(U)
end

@inline function _tenmom_fluid_cs(::Type{TenMomentEq{NF}}, w::SVector{NV, Float64}, f::Int, dir::Int)::Float64 where {NF, NV}
    Eq = TenMomentEq{NF}
    rho = max(1.0e-30, w[iFluidRho(Eq, f)])
    p_nn = dir == 1 ? w[iFluidPxx(Eq, f)] : (dir == 2 ? w[iFluidPyy(Eq, f)] : w[iFluidPzz(Eq, f)])
    return sqrt(3.0 * max(0.0, p_nn) / rho)
end

@inline function face_flux(
        phys::TenMomentPhysics{NF, NV}, ::Flx,
        wL::SVector{NV, Float64}, wR::SVector{NV, Float64},
        dir::Int, b0::NTuple{3, Float64},
    ) where {NF, NV, Flx <: AbstractFluxScheme}
    Eq = TenMomentEq{NF}
    NFC = NV + 1

    fL, uL = physical_flux(phys, wL, dir, b0)
    fR, uR = physical_flux(phys, wR, dir, b0)

    out = MVector{NFC, Float64}(undef)
    c_max_fluid = 0.0

    @inbounds for f in 1:NF
        iu_d = iFluidMx(Eq, f) + dir - 1
        unL = wL[iu_d]; unR = wR[iu_d]
        csL = _tenmom_fluid_cs(Eq, wL, f, dir)
        csR = _tenmom_fluid_cs(Eq, wR, f, dir)
        c_f = max(abs(unL) + csL, abs(unR) + csR)
        c_f > c_max_fluid && (c_max_fluid = c_f)

        idx0 = iFluidRho(Eq, f)
        idx1 = iFluidPzz(Eq, f)

        if Flx === LindeFlux
            # SPD-preserving per-fluid HLL flux with exact 10-moment wave speed bounds
            sL = min(0.0, unL - csL, unR - csR)
            sR = max(0.0, unL + csL, unR + csR)
            denom = sR - sL
            w_l = denom > 0.0 ? sR / denom : 0.5
            w_r = 1.0 - w_l
            diff = sR * w_r
            for n in idx0:idx1
                out[n] = w_r * fR[n] + w_l * fL[n] - diff * (uR[n] - uL[n])
            end
        else
            # Per-fluid Lax-Friedrichs / Rusanov flux
            for n in idx0:idx1
                out[n] = 0.5 * (fL[n] + fR[n] - c_f * (uR[n] - uL[n]))
            end
        end
    end

    # Exact upwind Riemann solver for linear GLM Maxwell equations
    c_em = max(phys.c_light, c_max_fluid)
    @inbounds for n in iBx(Eq):iHypE(Eq)
        out[n] = 0.5 * (fL[n] + fR[n] - c_em * (uR[n] - uL[n]))
    end
    out[NFC] = c_em
    return SVector{NFC, Float64}(out)
end

# ==============================================================================
# Cell Update (Conservative Hyperbolic + Point-Implicit (M, E) + Exact Rotation)
# ==============================================================================

@inline function update_cell(
        phys::TenMomentPhysics{NF, NV},
        u0::SVector{NV, Float64}, u::SVector{NV, Float64}, R::SVector{NV, Float64},
        ::NTuple{3, SVector{NFC, Float64}}, ::NTuple{3, SVector{NFC, Float64}},
        ::NTuple{3, Float64}, ::NTuple{3, Float64},
        dt::Float64, stage::StageInfo,
    )::Tuple{SVector{NV, Float64}, Bool} where {NF, NV, NFC}
    Eq = TenMomentEq{NF}
    add_old = add_to_old_state(stage)
    base = add_old ? u0 : u
    unew = MVector{NV, Float64}(undef)
    is_bad = false
    rho_floor = phys.rho_min > 0.0 ? phys.rho_min : 1.0e-30

    exx_v = MVector{NF, Float64}(undef)
    exy_v = MVector{NF, Float64}(undef)
    exz_v = MVector{NF, Float64}(undef)
    eyy_v = MVector{NF, Float64}(undef)
    eyz_v = MVector{NF, Float64}(undef)
    ezz_v = MVector{NF, Float64}(undef)
    mx_expl = MVector{NF, Float64}(undef)
    my_expl = MVector{NF, Float64}(undef)
    mz_expl = MVector{NF, Float64}(undef)

    # 1. Explicit conservative hyperbolic update of (ρ, M, E_ij = P_ij + M_i M_j / ρ)
    @inbounds for f in 1:NF
        ir = iFluidRho(Eq, f)
        imx = iFluidMx(Eq, f); imy = iFluidMy(Eq, f); imz = iFluidMz(Eq, f)
        ipxx = iFluidPxx(Eq, f); ipxy = iFluidPxy(Eq, f); ipxz = iFluidPxz(Eq, f)
        ipyy = iFluidPyy(Eq, f); ipyz = iFluidPyz(Eq, f); ipzz = iFluidPzz(Eq, f)

        inv_rb = 1.0 / max(1.0e-30, base[ir])
        mxb = base[imx]; myb = base[imy]; mzb = base[imz]

        exx_v[f] = base[ipxx] + mxb * mxb * inv_rb + dt * R[ipxx]
        exy_v[f] = base[ipxy] + mxb * myb * inv_rb + dt * R[ipxy]
        exz_v[f] = base[ipxz] + mxb * mzb * inv_rb + dt * R[ipxz]
        eyy_v[f] = base[ipyy] + myb * myb * inv_rb + dt * R[ipyy]
        eyz_v[f] = base[ipyz] + myb * mzb * inv_rb + dt * R[ipyz]
        ezz_v[f] = base[ipzz] + mzb * mzb * inv_rb + dt * R[ipzz]

        rho_n = base[ir] + dt * R[ir]
        if !(rho_n > 0.0)
            is_bad = true
            rho_n = rho_floor
        elseif phys.rho_min >= 0.0 && rho_n < phys.rho_min
            rho_n = rho_floor
        end
        mx_e = mxb + dt * R[imx]
        my_e = myb + dt * R[imy]
        mz_e = mzb + dt * R[imz]

        unew[ir] = rho_n
        mx_expl[f] = mx_e; my_expl[f] = my_e; mz_expl[f] = mz_e
        unew[imx] = mx_e; unew[imy] = my_e; unew[imz] = mz_e
    end

    # Explicit Maxwell + GLM update + Gauss charge density source c^3 ∑ (q/m)_f ρ_f
    @inbounds for n in iBx(Eq):iHypE(Eq)
        unew[n] = base[n] + dt * R[n]
    end
    rho_q = 0.0
    @inbounds for f in 1:NF
        rho_q += phys.q_over_m[f] * u[iFluidRho(Eq, f)]
    end
    unew[iHypE(Eq)] += dt * phys.c_light * phys.c_light2 * rho_q

    # 2. Electromagnetic source step:
    #    (a) Exact point-implicit solve for coupled (M_1..M_NF, E)
    #    (b) Consistent second-moment energy/work transfer:
    #        P_pre = E_expl + (M_bar ΔM_srcᵀ + ΔM_src M_barᵀ - M_n M_nᵀ) / ρ_n
    #        where ΔM_src = M_n - M_expl = dt (q/m) (ρ_n E_bar + M_bar × B_mid).
    #        Its trace is ½ Tr(S_K) = dt (q/m) M_bar · E_bar (exact total energy conservation at β=0.5),
    #        it yields P_pre == P_base identically at R = 0 (zero spurious heating) and at
    #        exact force-balance equilibria (R_M + S_M = 0, R_E + S_E = 0) for arbitrary |Ω_c dt|.
    #    (c) Exact 3D Rodrigues rotation P_f ← R(Ω_{c,f} Δt) P_pre R(Ω_{c,f} Δt)ᵀ (Wang et al. 2020)
    if phys.use_point_implicit
        beta_stage = (!stage.is_time_accurate || (stage.is_half_step && stage.n_stage == 2 && stage.i_stage == 1)) ? 1.0 : phys.beta_point_impl
        om_b = 1.0 - beta_stage
        bx = om_b * base[iBx(Eq)] + beta_stage * unew[iBx(Eq)]
        by = om_b * base[iBy(Eq)] + beta_stage * unew[iBy(Eq)]
        bz = om_b * base[iBz(Eq)] + beta_stage * unew[iBz(Eq)]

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

            sx0 = qm * (rho_f * ex0 + my0 * bz - mz0 * by)
            sy0 = qm * (rho_f * ey0 + mz0 * bx - mx0 * bz)
            sz0 = qm * (rho_f * ez0 + mx0 * by - my0 * bx)
            rhs[off + 1] = (mx_expl[f] - mx0) + dt * sx0
            rhs[off + 2] = (my_expl[f] - my0) + dt * sy0
            rhs[off + 3] = (mz_expl[f] - mz0) + dt * sz0

            jx0 += qm * mx0; jy0 += qm * my0; jz0 += qm * mz0

            a = bdt * qm
            A[off + 1, off + 2] -= a * bz; A[off + 1, off + 3] += a * by
            A[off + 2, off + 1] += a * bz; A[off + 2, off + 3] -= a * bx
            A[off + 3, off + 1] -= a * by; A[off + 3, off + 2] += a * bx

            ae = bdt * qm * rho_f
            A[off + 1, ie_off + 1] -= ae
            A[off + 2, ie_off + 2] -= ae
            A[off + 3, ie_off + 3] -= ae

            aj = bdt * phys.c_light2 * qm
            A[ie_off + 1, off + 1] += aj
            A[ie_off + 2, off + 2] += aj
            A[ie_off + 3, off + 3] += aj
        end
        rhs[ie_off + 1] = (unew[iEx(Eq)] - ex0) - dt * phys.c_light2 * jx0
        rhs[ie_off + 2] = (unew[iEy(Eq)] - ey0) - dt * phys.c_light2 * jy0
        rhs[ie_off + 3] = (unew[iEz(Eq)] - ez0) - dt * phys.c_light2 * jz0

        dx_sol = SMatrix{Nsys, Nsys, Float64}(A) \ SVector{Nsys, Float64}(rhs)

        unew[iEx(Eq)] = ex0 + dx_sol[ie_off + 1]
        unew[iEy(Eq)] = ey0 + dx_sol[ie_off + 2]
        unew[iEz(Eq)] = ez0 + dx_sol[ie_off + 3]

        @inbounds for f in 1:NF
            off = 3 * (f - 1)
            ir = iFluidRho(Eq, f)
            imx = iFluidMx(Eq, f); imy = iFluidMy(Eq, f); imz = iFluidMz(Eq, f)
            ipxx = iFluidPxx(Eq, f); ipxy = iFluidPxy(Eq, f); ipxz = iFluidPxz(Eq, f)
            ipyy = iFluidPyy(Eq, f); ipyz = iFluidPyz(Eq, f); ipzz = iFluidPzz(Eq, f)

            mx0 = base[imx]; my0 = base[imy]; mz0 = base[imz]
            mx_n = mx0 + dx_sol[off + 1]
            my_n = my0 + dx_sol[off + 2]
            mz_n = mz0 + dx_sol[off + 3]
            unew[imx] = mx_n; unew[imy] = my_n; unew[imz] = mz_n

            mx_bar = om_b * mx0 + beta_stage * mx_n
            my_bar = om_b * my0 + beta_stage * my_n
            mz_bar = om_b * mz0 + beta_stage * mz_n
            dmx = mx_n - mx_expl[f]
            dmy = my_n - my_expl[f]
            dmz = mz_n - mz_expl[f]
            inv_rn = 1.0 / unew[ir]

            pxx = exx_v[f] + (2.0 * mx_bar * dmx - mx_n * mx_n) * inv_rn
            pxy = exy_v[f] + (mx_bar * dmy + my_bar * dmx - mx_n * my_n) * inv_rn
            pxz = exz_v[f] + (mx_bar * dmz + mz_bar * dmx - mx_n * mz_n) * inv_rn
            pyy = eyy_v[f] + (2.0 * my_bar * dmy - my_n * my_n) * inv_rn
            pyz = eyz_v[f] + (my_bar * dmz + mz_bar * dmy - my_n * mz_n) * inv_rn
            pzz = ezz_v[f] + (2.0 * mz_bar * dmz - mz_n * mz_n) * inv_rn

            pxx, pxy, pxz, pyy, pyz, pzz, rep = _enforce_spd_pressure(pxx, pxy, pxz, pyy, pyz, pzz, phys.p_min)
            rep && (is_bad = true)

            # Exact 3D rotation of symmetric thermal pressure tensor about B_mid
            rxx, rxy, rxz, ryy, ryz, rzz = rotate_pressure_tensor(
                pxx, pxy, pxz, pyy, pyz, pzz,
                bx, by, bz, phys.q_over_m[f], dt,
            )
            unew[ipxx] = rxx; unew[ipxy] = rxy; unew[ipxz] = rxz
            unew[ipyy] = ryy; unew[ipyz] = ryz; unew[ipzz] = rzz
        end
    else
        @inbounds for f in 1:NF
            ir = iFluidRho(Eq, f)
            ipxx = iFluidPxx(Eq, f); ipxy = iFluidPxy(Eq, f); ipxz = iFluidPxz(Eq, f)
            ipyy = iFluidPyy(Eq, f); ipyz = iFluidPyz(Eq, f); ipzz = iFluidPzz(Eq, f)
            inv_rn = 1.0 / unew[ir]
            mx_e = mx_expl[f]; my_e = my_expl[f]; mz_e = mz_expl[f]
            pxx = exx_v[f] - mx_e * mx_e * inv_rn
            pxy = exy_v[f] - mx_e * my_e * inv_rn
            pxz = exz_v[f] - mx_e * mz_e * inv_rn
            pyy = eyy_v[f] - my_e * my_e * inv_rn
            pyz = eyz_v[f] - my_e * mz_e * inv_rn
            pzz = ezz_v[f] - mz_e * mz_e * inv_rn
            pxx, pxy, pxz, pyy, pyz, pzz, rep = _enforce_spd_pressure(pxx, pxy, pxz, pyy, pyz, pzz, phys.p_min)
            rep && (is_bad = true)
            unew[ipxx] = pxx; unew[ipxy] = pxy; unew[ipxz] = pxz
            unew[ipyy] = pyy; unew[ipyz] = pyz; unew[ipzz] = pzz
        end
    end

    # 3. SSP-RK conservative convex combination if !add_old && i_stage > 1
    #    Combine (ρ, M, E_ij = P_ij + M_i M_j / ρ) conservatively: preserves exact total energy
    #    AND guarantees SPD realizability by convexity of the realizable moment cone.
    if !add_old && stage.i_stage > 1
        c1 = rk_old_weight(stage)
        c2 = 1.0 - c1
        @inbounds for f in 1:NF
            ir = iFluidRho(Eq, f)
            imx = iFluidMx(Eq, f); imy = iFluidMy(Eq, f); imz = iFluidMz(Eq, f)
            ipxx = iFluidPxx(Eq, f); ipxy = iFluidPxy(Eq, f); ipxz = iFluidPxz(Eq, f)
            ipyy = iFluidPyy(Eq, f); ipyz = iFluidPyz(Eq, f); ipzz = iFluidPzz(Eq, f)

            r0 = u0[ir]; r1 = unew[ir]
            inv_r0 = 1.0 / max(1.0e-30, r0)
            inv_r1 = 1.0 / max(1.0e-30, r1)
            mx0 = u0[imx]; my0 = u0[imy]; mz0 = u0[imz]
            mx1 = unew[imx]; my1 = unew[imy]; mz1 = unew[imz]

            e0_xx = u0[ipxx] + mx0 * mx0 * inv_r0; e1_xx = unew[ipxx] + mx1 * mx1 * inv_r1
            e0_xy = u0[ipxy] + mx0 * my0 * inv_r0; e1_xy = unew[ipxy] + mx1 * my1 * inv_r1
            e0_xz = u0[ipxz] + mx0 * mz0 * inv_r0; e1_xz = unew[ipxz] + mx1 * mz1 * inv_r1
            e0_yy = u0[ipyy] + my0 * my0 * inv_r0; e1_yy = unew[ipyy] + my1 * my1 * inv_r1
            e0_yz = u0[ipyz] + my0 * mz0 * inv_r0; e1_yz = unew[ipyz] + my1 * mz1 * inv_r1
            e0_zz = u0[ipzz] + mz0 * mz0 * inv_r0; e1_zz = unew[ipzz] + mz1 * mz1 * inv_r1

            rc = c1 * r0 + c2 * r1
            if !(rc > 0.0)
                is_bad = true
                rc = rho_floor
            elseif phys.rho_min >= 0.0 && rc < phys.rho_min
                rc = rho_floor
            end
            mxc = c1 * mx0 + c2 * mx1
            myc = c1 * my0 + c2 * my1
            mzc = c1 * mz0 + c2 * mz1
            inv_rc = 1.0 / rc

            unew[ir] = rc
            unew[imx] = mxc; unew[imy] = myc; unew[imz] = mzc

            pxx = c1 * e0_xx + c2 * e1_xx - mxc * mxc * inv_rc
            pxy = c1 * e0_xy + c2 * e1_xy - mxc * myc * inv_rc
            pxz = c1 * e0_xz + c2 * e1_xz - mxc * mzc * inv_rc
            pyy = c1 * e0_yy + c2 * e1_yy - myc * myc * inv_rc
            pyz = c1 * e0_yz + c2 * e1_yz - myc * mzc * inv_rc
            pzz = c1 * e0_zz + c2 * e1_zz - mzc * mzc * inv_rc
            pxx, pxy, pxz, pyy, pyz, pzz, rep = _enforce_spd_pressure(pxx, pxy, pxz, pyy, pyz, pzz, phys.p_min)
            rep && (is_bad = true)

            unew[ipxx] = pxx; unew[ipxy] = pxy; unew[ipxz] = pxz
            unew[ipyy] = pyy; unew[ipyz] = pyz; unew[ipzz] = pzz
        end
        @inbounds for n in iBx(Eq):iHypE(Eq)
            unew[n] = c1 * u0[n] + c2 * unew[n]
        end
    end

    @inbounds for n in 1:NV
        isnan(unew[n]) && (is_bad = true)
    end

    # 4. GLM divergence-cleaning damping on final stage
    if stage.i_stage == stage.n_stage && phys.hyp_decay > 0.0
        dec = exp(-dt * phys.c_light * phys.hyp_decay)
        unew[iHypB(Eq)] *= dec
        unew[iHypE(Eq)] *= dec
    end

    return SVector{NV, Float64}(unew), is_bad
end

# ==============================================================================
# Gkeyll Local k0 Heat-Flux Relaxation Closure & Collisional Isotropization
# ==============================================================================

"""
    after_step_cell(phys::TenMomentPhysics{NF, NV}, u, dt) -> SVector{NV, Float64}

Exact exponential integration of Gkeyll's local `k0` Hammett-Perkins pressure-tensor
relaxation closure (Wang et al. 2015) and optional collisional isotropization:
`dP_ij/dt = -ν_s (P_ij - p_s δ_ij)`, where `p_s = Tr(P_s)/3` and `ν_s = |k0_s| √(p_s/ρ_s) + ν_iso,s`.
Preserves `Tr(P_s)` and SPD realizability identically for arbitrary `ν_s Δt`.
"""
@inline function after_step_cell(
        phys::TenMomentPhysics{NF, NV}, u::SVector{NV, Float64}, dt::Float64,
    )::SVector{NV, Float64} where {NF, NV}
    Eq = TenMomentEq{NF}
    dt > 0.0 || return u
    out = MVector{NV, Float64}(u)
    rho_floor = phys.rho_min > 0.0 ? phys.rho_min : 1.0e-30
    @inbounds for f in 1:NF
        k0_f = abs(phys.k0[f])
        nu0_f = max(0.0, phys.nu_iso[f])
        (k0_f > 0.0 || nu0_f > 0.0) || continue

        ir = iFluidRho(Eq, f)
        ipxx = iFluidPxx(Eq, f); ipxy = iFluidPxy(Eq, f); ipxz = iFluidPxz(Eq, f)
        ipyy = iFluidPyy(Eq, f); ipyz = iFluidPyz(Eq, f); ipzz = iFluidPzz(Eq, f)

        rho = max(rho_floor, out[ir])
        pxx = out[ipxx]; pxy = out[ipxy]; pxz = out[ipxz]
        pyy = out[ipyy]; pyz = out[ipyz]; pzz = out[ipzz]
        p_iso = (pxx + pyy + pzz) / 3.0
        v_th = sqrt(max(0.0, p_iso) / rho)
        nu = k0_f * v_th + nu0_f
        dec = exp(-nu * dt)

        out[ipxx] = p_iso + dec * (pxx - p_iso)
        out[ipxy] = dec * pxy
        out[ipxz] = dec * pxz
        out[ipyy] = p_iso + dec * (pyy - p_iso)
        out[ipyz] = dec * pyz
        out[ipzz] = p_iso + dec * (pzz - p_iso)
    end
    return SVector{NV, Float64}(out)
end

@inline function _cell_wave_rate(
        phys::TenMomentPhysics{NF, NV}, uc::SVector{NV, Float64},
        ::NTuple{3, Float64}, ::NTuple{3, Float64},
        inv_dx::NTuple{3, Float64}, active::NTuple{3, Bool},
        ::Int, ::Int, ::Int,
    )::Float64 where {NF, NV}
    Eq = TenMomentEq{NF}
    w = cons_to_prim(phys, uc)
    rate = 0.0
    @inbounds for d in 1:3
        active[d] || continue
        c_d = phys.c_light
        for f in 1:NF
            un = w[iFluidMx(Eq, f) + d - 1]
            cs = _tenmom_fluid_cs(Eq, w, f, d)
            cf = abs(un) + cs
            cf > c_d && (c_d = cf)
        end
        rate += c_d * inv_dx[d]
    end
    return rate
end
