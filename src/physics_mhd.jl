# Single-fluid MHD Physics (matching FLX include/physics/MhdPhysics.h)
# Supports MhdEq, MhdHypEq, MhdPeEq, MhdHypPeEq, MhdAnisoPEq, and MhdMultiSpeciesEq{NS}.

"""
    AbstractResistivityModel

Abstract supertype for single-fluid MHD resistivity closures `η(ρ, P, |J|)`.
"""
abstract type AbstractResistivityModel end

"""
    UniformResistivity(eta0=0.0)

Spatially constant resistivity `η = eta0`.
"""
struct UniformResistivity <: AbstractResistivityModel
    eta0::Float64
end
UniformResistivity(; eta0::Float64 = 0.0) = UniformResistivity(eta0)

"""
    SpitzerResistivity(eta0=1e-3, T_floor=1e-4, eta_max=1.0)

Spitzer temperature-dependent resistivity `η = min(eta_max, eta0 * max(T, T_floor)^(-3/2))`
where `T = P / ρ` in normalized plasma units.
"""
struct SpitzerResistivity <: AbstractResistivityModel
    eta0::Float64
    T_floor::Float64
    eta_max::Float64
end
SpitzerResistivity(; eta0::Float64 = 1.0e-3, T_floor::Float64 = 1.0e-4, eta_max::Float64 = 1.0) =
    SpitzerResistivity(eta0, T_floor, eta_max)

"""
    AnomalousResistivity(eta0=0.0, eta_anom=1e-2, j_crit=1.0)

Current-driven anomalous resistivity `η = eta0 + eta_anom * max(0.0, |J| / j_crit - 1.0)`
for reconnection current sheets above threshold `j_crit`.
"""
struct AnomalousResistivity <: AbstractResistivityModel
    eta0::Float64
    eta_anom::Float64
    j_crit::Float64
end
AnomalousResistivity(; eta0::Float64 = 0.0, eta_anom::Float64 = 1.0e-2, j_crit::Float64 = 1.0) =
    AnomalousResistivity(eta0, eta_anom, j_crit)

@inline has_resistivity(m::UniformResistivity)::Bool = m.eta0 > 0.0
@inline has_resistivity(m::SpitzerResistivity)::Bool = m.eta0 > 0.0
@inline has_resistivity(m::AnomalousResistivity)::Bool = m.eta0 > 0.0 || m.eta_anom > 0.0

@inline eval_resistivity(m::UniformResistivity, ::Float64, ::Float64, ::Float64)::Float64 = m.eta0

@inline function eval_resistivity(m::SpitzerResistivity, rho::Float64, p::Float64, ::Float64)::Float64
    m.eta0 <= 0.0 && return 0.0
    T = max(m.T_floor, p / max(1.0e-30, rho))
    return min(m.eta_max, m.eta0 * T^(-1.5))
end

@inline function eval_resistivity(m::AnomalousResistivity, ::Float64, ::Float64, jmag::Float64)::Float64
    return m.eta0 + m.eta_anom * max(0.0, jmag / max(1.0e-30, m.j_crit) - 1.0)
end

@inline max_resistivity_estimate(m::UniformResistivity, ::Float64, ::Float64)::Float64 = m.eta0
@inline max_resistivity_estimate(m::SpitzerResistivity, rho::Float64, p::Float64)::Float64 =
    eval_resistivity(m, rho, p, 0.0)
@inline max_resistivity_estimate(m::AnomalousResistivity, ::Float64, ::Float64)::Float64 =
    m.eta0 + m.eta_anom

"""
    MhdPhysics{Eq<:AbstractSingleFluidMhd}

Single-fluid MHD physics configuration and device-equivalent pure Julia kernels for:
- `MhdEq` (ideal MHD)
- `MhdHypEq` (hyperbolic GLM div-B cleaning)
- `MhdPeEq` (separate electron pressure / entropy)
- `MhdHypPeEq` (GLM + electron pressure)
- `MhdAnisoPEq` (anisotropic parallel/perpendicular pressure + relaxation)
- `MhdMultiSpeciesEq{NS}` (multi-species advected densities)

State vector stores `(Rho, [Sp...], Mx, My, Mz, Bx1, By1, Bz1, [Hyp], [Pe], [Ppar], P)` with
pressures (not total energy) in the state array, matching BATS-R-US / C++ LingXiaoFluid.
"""
struct MhdPhysics{Eq <: AbstractSingleFluidMhd, NV, UseB0, BF <: Union{Nothing, AbstractMagneticField}, RM <: AbstractResistivityModel} <: AbstractPhysics{Eq}
    gamma::Float64
    gamma_m1::Float64
    inv_gamma_m1::Float64
    gamma_e::Float64
    gamma_e_m1::Float64
    inv_gamma_e_m1::Float64
    # Hyperbolic GLM cleaning
    use_hyp::Bool
    speed_hyp::Float64
    hyp_decay::Float64
    # Powell 8-wave & B0 sources
    use_divb_source::Bool
    use_b0_source::Bool
    use_db_trick::Bool
    # Non-conservative pressure & electron pressure/entropy
    use_non_conservative::Bool
    use_electron_entropy::Bool
    use_electron_energy::Bool
    electron_per_mass::Float64
    # Boris correction (simple or full)
    use_boris::Bool
    use_boris_simple::Bool
    c_light_factor::Float64
    inv_clight2::Float64
    clight2::Float64
    # Anisotropic pressure relaxation
    tau_aniso::Float64
    # Resistivity & Hall (explicit / semi-implicit)
    eta_resist::Float64
    resistivity_model::RM
    use_hall::Bool
    hall_factor::Float64
    # Floors & positivity repair
    rho_min::Float64
    p_min::Float64
    pe_min::Float64
    use_fofc_repair::Bool
    # Split dipole B0
    use_b0::Bool
    dipole_center::NTuple{3, Float64}
    dipole_moment::NTuple{3, Float64}
    # Boundary & body states (primitive)
    body_state::SVector{NV, Float64}
    solar_wind::SVector{NV, Float64}
    b0_field::BF
end

function MhdPhysics(
        ::Type{Eq} = MhdEq;
        gamma::Float64 = 5.0 / 3.0,
        gamma_e::Float64 = gamma,
        use_hyp::Bool = use_hyp(Eq),
        speed_hyp::Float64 = 1.0,
        hyp_decay::Float64 = 0.1,
        use_divb_source::Bool = true,
        use_b0_source::Bool = true,
        use_db_trick::Bool = true,
        use_non_conservative::Bool = false,
        use_electron_entropy::Bool = use_pe(Eq),
        use_electron_energy::Bool = use_pe(Eq),
        electron_per_mass::Float64 = 1.0,
        use_boris::Bool = false,
        use_boris_simple::Bool = false,
        c_light_factor::Float64 = 1.0,
        c_light::Float64 = 1.0e4,
        tau_aniso::Float64 = -1.0,
        eta_resist::Float64 = 0.0,
        resistivity_model::Union{Nothing, AbstractResistivityModel} = nothing,
        use_hall::Bool = false,
        hall_factor::Float64 = 1.0,
        rho_min::Float64 = -1.0,
        p_min::Float64 = -1.0,
        pe_min::Float64 = -1.0,
        use_fofc_repair::Bool = false,
        use_b0::Bool = false,
        dipole_center::NTuple{3, Float64} = (0.0, 0.0, 0.0),
        dipole_moment::NTuple{3, Float64} = (0.0, 0.0, 0.0),
        body_state::Union{Nothing, AbstractVector{<:Real}, Tuple} = nothing,
        solar_wind::Union{Nothing, AbstractVector{<:Real}, Tuple} = nothing,
        b0_field::BF = nothing,
    ) where {Eq <: AbstractSingleFluidMhd, BF <: Union{Nothing, AbstractMagneticField}}
    nv = nvar(Eq)
    bs = body_state === nothing ? _default_mhd_prim(Eq) : SVector{nv, Float64}(body_state)
    sw = solar_wind === nothing ? _default_mhd_prim(Eq) : SVector{nv, Float64}(solar_wind)
    c_eff = c_light * c_light_factor
    c2 = c_eff * c_eff
    inv_c2 = (use_boris || use_boris_simple) ? (1.0 / c2) : 0.0
    effective_use_b0 = use_b0 || (b0_field !== nothing)
    rmodel = resistivity_model === nothing ? UniformResistivity(eta_resist) : resistivity_model
    eta_eff = rmodel isa AnomalousResistivity ? rmodel.eta0 : rmodel.eta0
    return MhdPhysics{Eq, nv, effective_use_b0, BF, typeof(rmodel)}(
        gamma, gamma - 1.0, 1.0 / (gamma - 1.0),
        gamma_e, gamma_e - 1.0, 1.0 / (gamma_e - 1.0),
        use_hyp && LingXiaoFluid.use_hyp(Eq), speed_hyp, hyp_decay,
        use_divb_source, use_b0_source, use_db_trick,
        use_non_conservative, use_electron_entropy && use_pe(Eq),
        use_electron_energy && use_pe(Eq), electron_per_mass,
        use_boris, use_boris_simple, c_light_factor, inv_c2, c2,
        tau_aniso, eta_eff, rmodel, use_hall, hall_factor,
        rho_min, p_min, pe_min, use_fofc_repair,
        effective_use_b0, dipole_center, dipole_moment, bs, sw, b0_field,
    )
end

function _default_mhd_prim(::Type{Eq}) where {Eq <: AbstractSingleFluidMhd}
    nv = nvar(Eq)
    v = MVector{nv, Float64}(undef)
    fill!(v, 0.0)
    v[iRho(Eq)] = 1.0
    v[iP(Eq)] = 1.0
    if use_pe(Eq)
        v[iPe(Eq)] = 0.5
    end
    if use_aniso(Eq)
        v[iPpar(Eq)] = 1.0
    end
    if nspecies(Eq) > 0
        ns = nspecies(Eq)
        sp0 = iSp0(Eq)
        for s in 0:(ns - 1)
            v[sp0 + s] = 1.0 / ns
        end
    end
    return SVector{nv, Float64}(v)
end

# Compact face data layout for MhdPhysics{Eq, NV, UseB0}:
#   1..nflux(Eq)       : numerical fluxes (state vars + Energy)
#   nflux+1            : cmax (max wave speed)
#   nflux+2            : Bn (face average of normal B1)
#   nflux+3            : Un (normal velocity for div u)
#   if UseB0:
#     nflux+4          : dBn (half jump of normal B1)
#     nflux+5..7       : B0x, B0y, B0z at face
#   if use_aniso(Eq):
#     next 3 slots     : Uavg_x, Uavg_y, Uavg_z (for anisotropic grad u)
@inline nface_comp(::MhdPhysics{Eq, NV, UseB0}) where {Eq, NV, UseB0} =
    nflux(Eq) + 3 + (UseB0 ? 4 : 0) + (use_aniso(Eq) ? 3 : 0)
@inline icmax(::MhdPhysics{Eq}) where {Eq} = nflux(Eq) + 1
@inline ibn(::MhdPhysics{Eq}) where {Eq} = nflux(Eq) + 2
@inline iun(::MhdPhysics{Eq}) where {Eq} = nflux(Eq) + 3
@inline idbn(::MhdPhysics{Eq}) where {Eq} = nflux(Eq) + 4
@inline ib0_face(::MhdPhysics{Eq}) where {Eq} = nflux(Eq) + 5
@inline iuavg_face(::MhdPhysics{Eq, NV, UseB0}) where {Eq, NV, UseB0} =
    nflux(Eq) + 4 + (UseB0 ? 4 : 0)
@inline has_b0(::MhdPhysics{Eq, NV, UseB0}) where {Eq, NV, UseB0} = UseB0
@inline has_after_step(phys::MhdPhysics{Eq}) where {Eq} = use_aniso(Eq) && phys.tau_aniso > 0.0

"""
    eval_b0(phys::MhdPhysics, x, y, z) -> (B0x, B0y, B0z)

Analytic dipole magnetic field `B0(r) = (3 (m·r̂) r̂ - m) / r^3`.
"""
@inline eval_b0(::MhdPhysics{Eq, NV, false}, ::Float64, ::Float64, ::Float64) where {Eq, NV} = (0.0, 0.0, 0.0)

@inline function eval_b0(phys::MhdPhysics{Eq, NV, true, Nothing}, x::Float64, y::Float64, z::Float64)::NTuple{3, Float64} where {Eq, NV}
    rx = x - phys.dipole_center[1]
    ry = y - phys.dipole_center[2]
    rz = z - phys.dipole_center[3]
    r2 = rx * rx + ry * ry + rz * rz
    r2 < 1.0e-12 && return (0.0, 0.0, 0.0)
    inv_r2 = 1.0 / r2
    inv_r3 = inv_r2 * sqrt(inv_r2)
    mx, my, mz = phys.dipole_moment
    mdotr = (mx * rx + my * ry + mz * rz) * inv_r2
    return (
        (3.0 * mdotr * rx - mx) * inv_r3,
        (3.0 * mdotr * ry - my) * inv_r3,
        (3.0 * mdotr * rz - mz) * inv_r3,
    )
end

@inline function eval_b0(
        phys::MhdPhysics{Eq, NV, true, BF}, x::Float64, y::Float64, z::Float64
    )::NTuple{3, Float64} where {Eq, NV, BF <: AbstractMagneticField}
    b = phys.b0_field(x, y, z)
    return (Float64(b[1]), Float64(b[2]), Float64(b[3]))
end

@inline function cons_to_prim(::MhdPhysics{MhdEq, 8}, u::SVector{8, Float64})::SVector{8, Float64}
    inv_rho = 1.0 / u[1]
    return SVector{8, Float64}(
        u[1], u[2] * inv_rho, u[3] * inv_rho, u[4] * inv_rho,
        u[5], u[6], u[7], u[8],
    )
end

@inline function cons_to_prim(::MhdPhysics{Eq, NV}, u::SVector{NV, Float64})::SVector{NV, Float64} where {Eq, NV}
    inv_rho = 1.0 / u[iRho(Eq)]
    w = Base.setindex(u, u[iRhoUx(Eq)] * inv_rho, iRhoUx(Eq))
    w = Base.setindex(w, u[iRhoUy(Eq)] * inv_rho, iRhoUy(Eq))
    w = Base.setindex(w, u[iRhoUz(Eq)] * inv_rho, iRhoUz(Eq))
    return w
end

@inline function prim_to_cons_state(::MhdPhysics{MhdEq, 8}, w::SVector{8, Float64})::SVector{8, Float64}
    rho = w[1]
    return SVector{8, Float64}(
        rho, rho * w[2], rho * w[3], rho * w[4],
        w[5], w[6], w[7], w[8],
    )
end

@inline function prim_to_cons_state(::MhdPhysics{Eq, NV}, w::SVector{NV, Float64})::SVector{NV, Float64} where {Eq, NV}
    rho = w[iRho(Eq)]
    u = Base.setindex(w, rho * w[iRhoUx(Eq)], iRhoUx(Eq))
    u = Base.setindex(u, rho * w[iRhoUy(Eq)], iRhoUy(Eq))
    u = Base.setindex(u, rho * w[iRhoUz(Eq)], iRhoUz(Eq))
    return u
end

@inline function fast_speed(
        phys::MhdPhysics{Eq, NV}, w::SVector{NV, Float64},
        ::Val{Dir}, b0::NTuple{3, Float64}, dB1dB1::Float64 = 0.0,
    )::Float64 where {Eq, NV, Dir}
    inv_rho = 1.0 / w[iRho(Eq)]
    p = w[iP(Eq)]
    fbx = w[iBx(Eq)] + b0[1]
    fby = w[iBy(Eq)] + b0[2]
    fbz = w[iBz(Eq)] + b0[3]
    full_b2 = fbx * fbx + fby * fby + fbz * fbz
    full_bn = Dir == 1 ? fbx : (Dir == 2 ? fby : fbz)

    alfven2 = inv_rho * (full_b2 + dB1dB1)
    alfven2_n = inv_rho * full_bn * full_bn
    gamma_pe = use_pe(Eq) ? phys.gamma_e * w[iPe(Eq)] : 0.0

    if use_aniso(Eq) && full_b2 > 0.0
        ppar = w[iPpar(Eq)]
        pperp = 0.5 * (3.0 * p - ppar)
        bn_inv_b2 = (full_bn * full_bn) / full_b2
        sound2 = inv_rho * (2.0 * pperp + (2.0 * ppar - pperp) * bn_inv_b2 + gamma_pe)
        fast2 = sound2 + alfven2
        term = fast2 * fast2 + 4.0 * (
            (pperp * inv_rho)^2 * bn_inv_b2 * (1.0 - bn_inv_b2) -
                3.0 * ppar * pperp * inv_rho * inv_rho * bn_inv_b2 * (2.0 - bn_inv_b2) +
                3.0 * ppar * ppar * (inv_rho * bn_inv_b2)^2 -
                (3.0 * ppar + gamma_pe) * inv_rho * alfven2_n +
                gamma_pe * inv_rho * inv_rho * (4.0 * ppar * bn_inv_b2 - 3.0 * ppar - pperp * bn_inv_b2) * bn_inv_b2
        )
        discr = sqrt(max(0.0, term))
    else
        sound2 = inv_rho * (phys.gamma * p + gamma_pe)
        fast2 = sound2 + alfven2
        discr = sqrt(max(0.0, fast2 * fast2 - 4.0 * sound2 * alfven2_n))
    end

    c_fast = sqrt(0.5 * (fast2 + discr))
    if phys.use_boris_simple || phys.use_boris
        c_fast /= sqrt(1.0 + alfven2 * phys.inv_clight2)
    end
    return c_fast
end

@inline function fast_speed(
        phys::MhdPhysics{Eq, NV}, w::SVector{NV, Float64},
        dir::Int, b0::NTuple{3, Float64}, dB1dB1::Float64 = 0.0,
    )::Float64 where {Eq, NV}
    return dir == 1 ? fast_speed(phys, w, Val(1), b0, dB1dB1) :
           dir == 2 ? fast_speed(phys, w, Val(2), b0, dB1dB1) :
                      fast_speed(phys, w, Val(3), b0, dB1dB1)
end

@inline function physical_flux(
        phys::MhdPhysics{MhdEq, 8}, w::SVector{8, Float64},
        ::Val{Dir}, b0::NTuple{3, Float64},
    ) where {Dir}
    rho = w[1]; ux = w[2]; uy = w[3]; uz = w[4]
    bx = w[5]; by = w[6]; bz = w[7]; p = w[8]

    fbx = bx + b0[1]; fby = by + b0[2]; fbz = bz + b0[3]
    un = Dir == 1 ? ux : (Dir == 2 ? uy : uz)
    bn = Dir == 1 ? bx : (Dir == 2 ? by : bz)
    b0n = b0[Dir]
    full_bn = bn + b0n

    f_bx = un * fbx - ux * full_bn
    f_by = un * fby - uy * full_bn
    f_bz = un * fbz - uz * full_bn

    b2 = bx * bx + by * by + bz * bz
    b0b1 = b0[1] * bx + b0[2] * by + b0[3] * bz
    p_mag_tot = 0.5 * b2 + b0b1 + p

    mx = rho * ux; my = rho * uy; mz = rho * uz
    f_mx = un * mx + (Dir == 1 ? p_mag_tot : 0.0) - bn * fbx - b0n * bx
    f_my = un * my + (Dir == 2 ? p_mag_tot : 0.0) - bn * fby - b0n * by
    f_mz = un * mz + (Dir == 3 ? p_mag_tot : 0.0) - bn * fbz - b0n * bz

    u2 = ux * ux + uy * uy + uz * uz
    e_kin_int = phys.inv_gamma_m1 * p + 0.5 * rho * u2
    f_energy = un * (e_kin_int + p) + f_bx * bx + f_by * by + f_bz * bz
    u_energy = e_kin_int + 0.5 * b2

    if phys.use_boris_simple
        full_b2 = fbx * fbx + fby * fby + fbz * fbz
        g2 = 1.0 + (full_b2 / rho) * phys.inv_clight2
        mx *= g2; my *= g2; mz *= g2
    end

    return SVector{9, Float64}(rho * un, f_mx, f_my, f_mz, f_bx, f_by, f_bz, un * p, f_energy),
           SVector{9, Float64}(rho, mx, my, mz, bx, by, bz, p, u_energy)
end

@inline function physical_flux(
        phys::MhdPhysics{Eq, NV}, w::SVector{NV, Float64},
        ::Val{Dir}, b0::NTuple{3, Float64},
    ) where {Eq, NV, Dir}
    NF = nflux(Eq)
    F = MVector{NF, Float64}(undef)
    U = MVector{NF, Float64}(undef)
    @inbounds for n in 1:NV
        U[n] = w[n]
    end

    nx = Dir == 1 ? 1.0 : 0.0
    ny = Dir == 2 ? 1.0 : 0.0
    nz = Dir == 3 ? 1.0 : 0.0

    rho = w[iRho(Eq)]
    ux = w[iRhoUx(Eq)]
    uy = w[iRhoUy(Eq)]
    uz = w[iRhoUz(Eq)]
    bx = w[iBx(Eq)]
    by = w[iBy(Eq)]
    bz = w[iBz(Eq)]
    p = w[iP(Eq)]

    fbx = bx + b0[1]
    fby = by + b0[2]
    fbz = bz + b0[3]

    un = Dir == 1 ? ux : (Dir == 2 ? uy : uz)
    bn = Dir == 1 ? bx : (Dir == 2 ? by : bz)
    b0n = b0[Dir]
    full_bn = bn + b0n

    F[iRho(Eq)] = rho * un
    if nspecies(Eq) > 0
        sp0 = iSp0(Eq)
        for s in 0:(nspecies(Eq) - 1)
            F[sp0 + s] = un * w[sp0 + s]
        end
    end

    p_perp = use_aniso(Eq) ? (1.5 * p - 0.5 * w[iPpar(Eq)]) : p

    # Induction flux
    F[iBx(Eq)] = un * fbx - ux * full_bn
    F[iBy(Eq)] = un * fby - uy * full_bn
    F[iBz(Eq)] = un * fbz - uz * full_bn

    # Momentum flux & conservative momentum
    p_extra = use_pe(Eq) ? w[iPe(Eq)] : 0.0
    b2 = bx * bx + by * by + bz * bz
    b0b1 = b0[1] * bx + b0[2] * by + b0[3] * bz
    p_mag_tot = 0.5 * b2 + b0b1 + p_perp + p_extra

    U[iRhoUx(Eq)] = rho * ux
    U[iRhoUy(Eq)] = rho * uy
    U[iRhoUz(Eq)] = rho * uz

    F[iRhoUx(Eq)] = un * rho * ux + p_mag_tot * nx - bn * fbx - b0n * bx
    F[iRhoUy(Eq)] = un * rho * uy + p_mag_tot * ny - bn * fby - b0n * by
    F[iRhoUz(Eq)] = un * rho * uz + p_mag_tot * nz - bn * fbz - b0n * bz

    # Energy & pressure flux
    u2 = ux * ux + uy * uy + uz * uz
    e_kin_int = phys.inv_gamma_m1 * p + 0.5 * rho * u2
    f_energy = un * (e_kin_int + p_perp)

    if use_pe(Eq) && phys.use_electron_energy
        e_kin_int += phys.inv_gamma_e_m1 * w[iPe(Eq)]
    end

    if use_aniso(Eq)
        full_b2 = fbx * fbx + fby * fby + fbz * fbz
        dp_per_b = 1.5 * (w[iPpar(Eq)] - p) * full_bn / max(1.0e-30, full_b2)
        F[iRhoUx(Eq)] += fbx * dp_per_b
        F[iRhoUy(Eq)] += fby * dp_per_b
        F[iRhoUz(Eq)] += fbz * dp_per_b
        f_energy += dp_per_b * (ux * fbx + uy * fby + uz * fbz)
        F[iPpar(Eq)] = un * w[iPpar(Eq)]
    end

    F[iP(Eq)] = un * p

    # Conservative energy (B1 energy)
    U[iEnergy(Eq)] = e_kin_int + 0.5 * b2
    if phys.use_boris_simple
        full_b2 = fbx * fbx + fby * fby + fbz * fbz
        g2 = 1.0 + (full_b2 / rho) * phys.inv_clight2
        U[iRhoUx(Eq)] *= g2
        U[iRhoUy(Eq)] *= g2
        U[iRhoUz(Eq)] *= g2
    end

    # Poynting flux of B1 energy
    f_energy += F[iBx(Eq)] * bx + F[iBy(Eq)] * by + F[iBz(Eq)] * bz

    if use_pe(Eq)
        f_energy += un * p_extra
        if phys.use_electron_energy
            f_energy += un * w[iPe(Eq)] * phys.inv_gamma_e_m1
        end
        if phys.use_electron_entropy
            U[iPe(Eq)] = w[iPe(Eq)] * (rho * phys.electron_per_mass)^(-phys.gamma_e_m1)
        end
        F[iPe(Eq)] = un * U[iPe(Eq)]
    end

    if use_hyp(Eq)
        if phys.use_hyp
            hyp = w[iHyp(Eq)]
            F[iBx(Eq)] += phys.speed_hyp * nx * hyp
            F[iBy(Eq)] += phys.speed_hyp * ny * hyp
            F[iBz(Eq)] += phys.speed_hyp * nz * hyp
            F[iHyp(Eq)] = phys.speed_hyp * bn
            f_energy += phys.speed_hyp * bn * hyp
        else
            F[iHyp(Eq)] = 0.0
        end
    end

    F[iEnergy(Eq)] = f_energy
    return SVector{NF, Float64}(F), SVector{NF, Float64}(U)
end

@inline function physical_flux(
        phys::MhdPhysics{Eq, NV}, w::SVector{NV, Float64},
        dir::Int, b0::NTuple{3, Float64},
    ) where {Eq, NV}
    return dir == 1 ? physical_flux(phys, w, Val(1), b0) :
           dir == 2 ? physical_flux(phys, w, Val(2), b0) :
                      physical_flux(phys, w, Val(3), b0)
end

@inline function _hlld_star_side(
        ds_rho::Float64, ds::Float64, s_minus_un::Float64, un::Float64, un_s::Float64,
        ut1::Float64, ut2::Float64, bt1::Float64, bt2::Float64,
        b1t1::Float64, b1t2::Float64, b0t1::Float64, b0t2::Float64,
        bn::Float64, bn2::Float64,
    )
    t = ds_rho * s_minus_un - bn2
    if t < 1.0e-6
        return ut1, ut2, b1t1, b1t2
    else
        inv_t = 1.0 / t
        return (
            ut1 - bn * bt1 * (un - un_s) * inv_t,
            ut2 - bn * bt2 * (un - un_s) * inv_t,
            bt1 * (ds_rho * ds - bn2) * inv_t - b0t1,
            bt2 * (ds_rho * ds - bn2) * inv_t - b0t2,
        )
    end
end

@inline function _hlld_star_two(
        sqL::Float64, sqR::Float64, sign_bn::Float64,
        ut1L::Float64, ut2L::Float64, b1t1L::Float64, b1t2L::Float64,
        ut1R::Float64, ut2R::Float64, b1t1R::Float64, b1t2R::Float64,
    )
    inv_s = 1.0 / (sqL + sqR)
    sqLR = sqL * sqR * sign_bn
    return (
        (sqL * ut1L + sqR * ut1R + (b1t1R - b1t1L) * sign_bn) * inv_s,
        (sqL * ut2L + sqR * ut2R + (b1t2R - b1t2L) * sign_bn) * inv_s,
        (sqL * b1t1R + sqR * b1t1L + (ut1R - ut1L) * sqLR) * inv_s,
        (sqL * b1t2R + sqR * b1t2L + (ut2R - ut2L) * sqLR) * inv_s,
    )
end

@inline function hlld_star_flux(
        phys::MhdPhysics{Eq, NV},
        wL::SVector{NV, Float64}, wR::SVector{NV, Float64},
        ::Val{Dir}, b0::NTuple{3, Float64}, sL::Float64, sR::Float64,
    ) where {Eq, NV, Dir}
    NF = nflux(Eq)
    in_ = Dir
    it1 = mod1(Dir + 1, 3)
    it2 = mod1(Dir + 2, 3)

    rhoL = wL[iRho(Eq)]; pL = wL[iP(Eq)]
    rhoR = wR[iRho(Eq)]; pR = wR[iP(Eq)]

    iu0 = iRhoUx(Eq) - 1
    ib0 = iBx(Eq) - 1
    unL = wL[iu0 + in_]; ut1L = wL[iu0 + it1]; ut2L = wL[iu0 + it2]
    unR = wR[iu0 + in_]; ut1R = wR[iu0 + it1]; ut2R = wR[iu0 + it2]
    b1nL = wL[ib0 + in_]; b1t1L = wL[ib0 + it1]; b1t2L = wL[ib0 + it2]
    b1nR = wR[ib0 + in_]; b1t1R = wR[ib0 + it1]; b1t2R = wR[ib0 + it2]

    b0n = b0[in_]; b0t1 = b0[it1]; b0t2 = b0[it2]
    b1n = 0.5 * (b1nL + b1nR)
    b1n2 = b1n * b1n
    bn = b1n + b0n
    bt1L = b1t1L + b0t1; bt2L = b1t2L + b0t2
    bt1R = b1t1R + b0t1; bt2R = b1t2R + b0t2
    bn2 = bn * bn
    sign_bn = copysign(1.0, bn)

    pbL = 0.5 * (b1n2 + b1t1L * b1t1L + b1t2L * b1t2L)
    pbR = 0.5 * (b1n2 + b1t1R * b1t1R + b1t2R * b1t2R)
    ptotL = pL + pbL + b1n * b0n + b1t1L * b0t1 + b1t2L * b0t2
    ptotR = pR + pbR + b1n * b0n + b1t1R * b0t1 + b1t2R * b0t2

    dsL = sL - unL; dsR = sR - unR
    dsRhoL = dsL * rhoL; dsRhoR = dsR * rhoR
    inv_d = 1.0 / (dsRhoR - dsRhoL)
    un = (dsRhoR * unR - dsRhoL * unL - ptotR + ptotL) * inv_d
    ptot12 = (dsRhoR * ptotL - dsRhoL * ptotR + dsRhoR * dsRhoL * (unR - unL)) * inv_d

    if un >= 0.0
        inv_sLu = 1.0 / (sL - un)
        rho = dsRhoL * inv_sLu
        ut1L1, ut2L1, b1t1L1, b1t2L1 = _hlld_star_side(
            dsRhoL, dsL, sL - un, un, unL, ut1L, ut2L, bt1L, bt2L, b1t1L, b1t2L, b0t1, b0t2, bn, bn2,
        )
        eL = phys.inv_gamma_m1 * pL + pbL + 0.5 * rhoL * (unL * unL + ut1L * ut1L + ut2L * ut2L)
        uDotB1L = unL * b1n + ut1L * b1t1L + ut2L * b1t2L
        uDotB1L1 = un * b1n + ut1L1 * b1t1L1 + ut2L1 * b1t2L1
        e = (dsL * eL - ptotL * unL + ptot12 * un + bn * (uDotB1L - uDotB1L1)) * inv_sLu
        sqL1 = sqrt(max(1.0e-30, rho))
        sL1 = un - abs(bn) / sqL1
        if sL1 >= 0.0
            ut1, ut2, b1t1, b1t2, uDotB1 = ut1L1, ut2L1, b1t1L1, b1t2L1, uDotB1L1
        else
            sqR1 = sqrt(max(1.0e-30, dsRhoR / (sR - un)))
            ut1R1, ut2R1, b1t1R1, b1t2R1 = _hlld_star_side(
                dsRhoR, dsR, sR - un, un, unR, ut1R, ut2R, bt1R, bt2R, b1t1R, b1t2R, b0t1, b0t2, bn, bn2,
            )
            ut1, ut2, b1t1, b1t2 = _hlld_star_two(
                sqL1, sqR1, sign_bn, ut1L1, ut2L1, b1t1L1, b1t2L1, ut1R1, ut2R1, b1t1R1, b1t2R1,
            )
            uDotB1 = un * b1n + ut1 * b1t1 + ut2 * b1t2
            e = e - sqL1 * (uDotB1L1 - uDotB1) * sign_bn
        end
    else
        inv_sRu = 1.0 / (sR - un)
        rho = dsRhoR * inv_sRu
        ut1R1, ut2R1, b1t1R1, b1t2R1 = _hlld_star_side(
            dsRhoR, dsR, sR - un, un, unR, ut1R, ut2R, bt1R, bt2R, b1t1R, b1t2R, b0t1, b0t2, bn, bn2,
        )
        eR = phys.inv_gamma_m1 * pR + pbR + 0.5 * rhoR * (unR * unR + ut1R * ut1R + ut2R * ut2R)
        uDotB1R = unR * b1n + ut1R * b1t1R + ut2R * b1t2R
        uDotB1R1 = un * b1n + ut1R1 * b1t1R1 + ut2R1 * b1t2R1
        e = (dsR * eR - ptotR * unR + ptot12 * un + bn * (uDotB1R - uDotB1R1)) * inv_sRu
        sqR1 = sqrt(max(1.0e-30, rho))
        sR1 = un + abs(bn) / sqR1
        if sR1 <= 0.0
            ut1, ut2, b1t1, b1t2, uDotB1 = ut1R1, ut2R1, b1t1R1, b1t2R1, uDotB1R1
        else
            sqL1 = sqrt(max(1.0e-30, dsRhoL / (sL - un)))
            ut1L1, ut2L1, b1t1L1, b1t2L1 = _hlld_star_side(
                dsRhoL, dsL, sL - un, un, unL, ut1L, ut2L, bt1L, bt2L, b1t1L, b1t2L, b0t1, b0t2, bn, bn2,
            )
            ut1, ut2, b1t1, b1t2 = _hlld_star_two(
                sqL1, sqR1, sign_bn, ut1L1, ut2L1, b1t1L1, b1t2L1, ut1R1, ut2R1, b1t1R1, b1t2R1,
            )
            uDotB1 = un * b1n + ut1 * b1t1 + ut2 * b1t2
            e = e + sqR1 * (uDotB1R1 - uDotB1) * sign_bn
        end
    end

    flux = MVector{NF, Float64}(undef)
    fill!(flux, 0.0)
    rho_un = rho * un
    bt1 = b1t1 + b0t1
    bt2 = b1t2 + b0t2
    flux[iRho(Eq)] = rho_un
    flux[iu0 + in_] = rho_un * un - b1n * bn - b0n * b1n + ptot12
    flux[iu0 + it1] = rho_un * ut1 - b1n * bt1 - b0n * b1t1
    flux[iu0 + it2] = rho_un * ut2 - b1n * bt2 - b0n * b1t2
    flux[ib0 + in_] = 0.0
    flux[ib0 + it1] = un * bt1 - ut1 * bn
    flux[ib0 + it2] = un * bt2 - ut2 * bn
    flux[iP(Eq)] = (sR * unL * pL - sL * unR * pR + sR * sL * (pR - pL)) / (sR - sL)
    flux[iEnergy(Eq)] = un * (e + ptot12) - bn * uDotB1
    return SVector{NF, Float64}(flux), un
end

@inline function hlld_star_flux(
        phys::MhdPhysics{Eq, NV},
        wL::SVector{NV, Float64}, wR::SVector{NV, Float64},
        dir::Int, b0::NTuple{3, Float64}, sL::Float64, sR::Float64,
    ) where {Eq, NV}
    return dir == 1 ? hlld_star_flux(phys, wL, wR, Val(1), b0, sL, sR) :
           dir == 2 ? hlld_star_flux(phys, wL, wR, Val(2), b0, sL, sR) :
                      hlld_star_flux(phys, wL, wR, Val(3), b0, sL, sR)
end

"""
    face_flux(phys::MhdPhysics{Eq}, scheme, wL, wR, dir, b0) -> SVector{NFace, Float64}

Compute numerical flux and auxiliary face quantities (`cmax, Bn, Un, dBn, B0, Uavg`).
Matches `MhdPhysics::face_flux` in C++ LingXiaoFluid.
"""
@inline function face_flux(
        phys::MhdPhysics{Eq, NV, UseB0}, scheme::Flx,
        wLeft::SVector{NV, Float64}, wRight::SVector{NV, Float64},
        ::Val{Dir}, b0::NTuple{3, Float64},
    ) where {Eq, NV, UseB0, Flx <: AbstractFluxScheme, Dir}
    NF = nflux(Eq)
    NFC = nface_comp(phys)
    ibn_idx = iBx(Eq) + Dir - 1
    iun_idx = iRhoUx(Eq) + Dir - 1

    bn_avg = 0.5 * (wLeft[ibn_idx] + wRight[ibn_idx])
    dbn = 0.5 * (wRight[ibn_idx] - wLeft[ibn_idx])

    use_linde_fix = (use_hyp(Eq) && phys.use_hyp) || !(Flx === RusanovFlux)
    if use_linde_fix
        wL = Base.setindex(wLeft, wLeft[ibn_idx] + dbn, ibn_idx)
        wR = Base.setindex(wRight, wRight[ibn_idx] - dbn, ibn_idx)
        diff_e = 0.5 * (wR[ibn_idx] + wL[ibn_idx]) * dbn
    else
        wL = wLeft
        wR = wRight
        diff_e = 0.0
    end

    unL = wL[iun_idx]
    unR = wR[iun_idx]

    if Flx === RusanovFlux
        wHat = 0.5 * (wL + wR)
        fL, uL = physical_flux(phys, wL, Val(Dir), b0)
        fR, uR = physical_flux(phys, wR, Val(Dir), b0)
        unHat = wHat[iun_idx]
        fastHat = fast_speed(phys, wHat, Val(Dir), b0)
        cmax = abs(unHat) + fastHat
        flx = 0.5 * (fL + fR - cmax * (uR - uL))
        face_un = 0.5 * (unL + unR)
    elseif Flx === LindeFlux
        wHat = 0.5 * (wL + wR)
        fL, uL = physical_flux(phys, wL, Val(Dir), b0)
        fR, uR = physical_flux(phys, wR, Val(Dir), b0)
        unHat = wHat[iun_idx]
        fastHat = fast_speed(phys, wHat, Val(Dir), b0)
        cmax = abs(unHat) + fastHat
        fastL = fast_speed(phys, wL, Val(Dir), b0)
        fastR = fast_speed(phys, wR, Val(Dir), b0)
        cLeft = min(0.0, unL - fastL, unHat - fastHat)
        cRight = max(0.0, unR + fastR, unHat + fastHat)
        flx, face_un, _ = hll_combine(cLeft, cRight, fL, fR, uL, uR, unL, unR)
    elseif Flx === SokolovFlux
        wHat = 0.5 * (wL + wR)
        fL, uL = physical_flux(phys, wL, Val(Dir), b0)
        fR, uR = physical_flux(phys, wR, Val(Dir), b0)
        dBx = wR[iBx(Eq)] - wL[iBx(Eq)]
        dBy = wR[iBy(Eq)] - wL[iBy(Eq)]
        dBz = wR[iBz(Eq)] - wL[iBz(Eq)]
        dB1dB1 = 0.25 * (dBx * dBx + dBy * dBy + dBz * dBz)
        fast = fast_speed(phys, wHat, Val(Dir), b0, dB1dB1)
        cLeftAw = min(unL, unR) - fast
        cRightAw = max(unL, unR) + fast
        cmax = max(cRightAw, -cLeftAw)
        cLeft = min(0.0, cLeftAw)
        cRight = max(0.0, cRightAw)
        flx, face_un, _ = hll_combine(cLeft, cRight, fL, fR, uL, uR, unL, unR)
    else # HlldFlux
        fastL = fast_speed(phys, wL, Val(Dir), b0)
        fastR = fast_speed(phys, wR, Val(Dir), b0)
        sL = min(unL - fastL, unR - fastR)
        sR = max(unL + fastL, unR + fastR)
        cmax = max(sR, -sL)
        if sL >= 0.0
            flx, _ = physical_flux(phys, wL, Val(Dir), b0)
            face_un = unL
        elseif sR <= 0.0
            flx, _ = physical_flux(phys, wR, Val(Dir), b0)
            face_un = unR
        else
            flx, face_un = hlld_star_flux(phys, wL, wR, Val(Dir), b0, sL, sR)
        end
    end

    cmax_dt = cmax
    if use_linde_fix
        if use_hyp(Eq) && phys.use_hyp
            cmax = max(cmax, phys.speed_hyp)
            cmax_dt = max(cmax_dt, phys.speed_hyp)
            fL_hyp = phys.speed_hyp * wL[ibn_idx]
            fR_hyp = phys.speed_hyp * wR[ibn_idx]
            flx = Base.setindex(flx, 0.5 * (fL_hyp + fR_hyp - cmax * (wR[iHyp(Eq)] - wL[iHyp(Eq)])), iHyp(Eq))
        end
        flx = Base.setindex(flx, flx[ibn_idx] - cmax * dbn, ibn_idx)
        flx = Base.setindex(flx, flx[iEnergy(Eq)] - cmax * diff_e, iEnergy(Eq))
    elseif use_hyp(Eq) && phys.use_hyp
        cmax_dt = max(cmax_dt, phys.speed_hyp)
    end

    if Eq === MhdEq
        if !UseB0
            return SVector{12, Float64}(
                flx[1], flx[2], flx[3], flx[4], flx[5], flx[6], flx[7], flx[8], flx[9],
                cmax_dt, bn_avg, face_un,
            )
        else
            return SVector{16, Float64}(
                flx[1], flx[2], flx[3], flx[4], flx[5], flx[6], flx[7], flx[8], flx[9],
                cmax_dt, bn_avg, face_un, dbn, b0[1], b0[2], b0[3],
            )
        end
    end

    out = MVector{NFC, Float64}(undef)
    @inbounds for n in 1:NF
        out[n] = flx[n]
    end
    out[NF + 1] = cmax_dt
    out[NF + 2] = bn_avg
    out[NF + 3] = face_un
    if UseB0
        out[NF + 4] = dbn
        out[NF + 5] = b0[1]
        out[NF + 6] = b0[2]
        out[NF + 7] = b0[3]
    end
    if use_aniso(Eq)
        iu = iuavg_face(phys)
        out[iu] = 0.5 * (wLeft[iRhoUx(Eq)] + wRight[iRhoUx(Eq)])
        out[iu + 1] = 0.5 * (wLeft[iRhoUy(Eq)] + wRight[iRhoUy(Eq)])
        out[iu + 2] = 0.5 * (wLeft[iRhoUz(Eq)] + wRight[iRhoUz(Eq)])
    end
    return SVector{NFC, Float64}(out)
end

@inline function face_flux(
        phys::MhdPhysics{Eq, NV}, scheme::Flx,
        wLeft::SVector{NV, Float64}, wRight::SVector{NV, Float64},
        dir::Int, b0::NTuple{3, Float64},
    ) where {Eq, NV, Flx <: AbstractFluxScheme}
    return dir == 1 ? face_flux(phys, scheme, wLeft, wRight, Val(1), b0) :
           dir == 2 ? face_flux(phys, scheme, wLeft, wRight, Val(2), b0) :
                      face_flux(phys, scheme, wLeft, wRight, Val(3), b0)
end

@inline function _boris_gamma2(
        phys::MhdPhysics{Eq, NV}, u::SVector{NV, Float64}, b0::NTuple{3, Float64},
    )::Float64 where {Eq, NV}
    fbx = u[iBx(Eq)] + b0[1]
    fby = u[iBy(Eq)] + b0[2]
    fbz = u[iBz(Eq)] + b0[3]
    rho = max(1.0e-30, u[iRho(Eq)])
    return 1.0 + ((fbx * fbx + fby * fby + fbz * fbz) / rho) * phys.inv_clight2
end

@inline function _state_to_conservative(
        phys::MhdPhysics{Eq, NV}, u::SVector{NV, Float64}, is_conserv::Bool,
        b0::NTuple{3, Float64} = (0.0, 0.0, 0.0),
    )::SVector{NV, Float64} where {Eq, NV}
    out = MVector{NV, Float64}(u)
    if is_conserv
        rho = u[iRho(Eq)]
        mx = u[iRhoUx(Eq)]; my = u[iRhoUy(Eq)]; mz = u[iRhoUz(Eq)]
        bx = u[iBx(Eq)]; by = u[iBy(Eq)]; bz = u[iBz(Eq)]
        e = phys.inv_gamma_m1 * u[iP(Eq)] +
            0.5 * (mx * mx + my * my + mz * mz) / rho +
            0.5 * (bx * bx + by * by + bz * bz)
        if use_pe(Eq) && phys.use_electron_energy
            e += phys.inv_gamma_e_m1 * u[iPe(Eq)]
        end
        out[iP(Eq)] = e
    end
    if use_pe(Eq) && phys.use_electron_entropy
        out[iPe(Eq)] = u[iPe(Eq)] * (u[iRho(Eq)] * phys.electron_per_mass)^(-phys.gamma_e_m1)
    end
    if phys.use_boris_simple
        g2 = _boris_gamma2(phys, u, b0)
        out[iRhoUx(Eq)] *= g2
        out[iRhoUy(Eq)] *= g2
        out[iRhoUz(Eq)] *= g2
    end
    return SVector{NV, Float64}(out)
end

"""
    update_cell(phys::MhdPhysics{Eq}, u0, u, R, face_lo, face_hi, inv_dx, xyz, dt, stage) -> (u_new, is_bad)

Update one cell with flux divergence `R`, Powell 8-wave / B0 / Pe / Aniso sources,
Half-Step or SSP-RK2/3 stage combination, dB trick, GLM decay, and positivity check.
"""
@inline function update_cell(
        phys::MhdPhysics{Eq, NV, UseB0},
        u0::SVector{NV, Float64}, u::SVector{NV, Float64}, R::SVector{NF, Float64},
        face_lo::NTuple{3, SVector{NFC, Float64}}, face_hi::NTuple{3, SVector{NFC, Float64}},
        inv_dx::NTuple{3, Float64}, xyz::NTuple{3, Float64},
        dt::Float64, stage::StageInfo,
    )::Tuple{SVector{NV, Float64}, Bool} where {Eq, NV, UseB0, NF, NFC}
    b0 = eval_b0(phys, xyz[1], xyz[2], xyz[3])

    src = MVector{NF, Float64}(undef)
    fill!(src, 0.0)

    # Helper to compute divergence of extra face slot `idx`
    c_bn = ibn(phys)
    c_un = iun(phys)

    div_bn = (face_hi[1][c_bn] - face_lo[1][c_bn]) * inv_dx[1] +
        (face_hi[2][c_bn] - face_lo[2][c_bn]) * inv_dx[2] +
        (face_hi[3][c_bn] - face_lo[3][c_bn]) * inv_dx[3]
    div_un = (face_hi[1][c_un] - face_lo[1][c_un]) * inv_dx[1] +
        (face_hi[2][c_un] - face_lo[2][c_un]) * inv_dx[2] +
        (face_hi[3][c_un] - face_lo[3][c_un]) * inv_dx[3]

    is_conserv = !phys.use_non_conservative

    if use_aniso(Eq)
        c_uavg = iuavg_face(phys)
        fbx = u[iBx(Eq)] + b0[1]
        fby = u[iBy(Eq)] + b0[2]
        fbz = u[iBz(Eq)] + b0[3]
        b_abs = sqrt(fbx * fbx + fby * fby + fbz * fbz)
        if b_abs > 0.0
            bxu = fbx / b_abs; byu = fby / b_abs; bzu = fbz / b_abs
            b_dot_grad_ux = bxu * (face_hi[1][c_uavg] - face_lo[1][c_uavg]) * inv_dx[1] +
                byu * (face_hi[2][c_uavg] - face_lo[2][c_uavg]) * inv_dx[2] +
                bzu * (face_hi[3][c_uavg] - face_lo[3][c_uavg]) * inv_dx[3]
            b_dot_grad_uy = bxu * (face_hi[1][c_uavg + 1] - face_lo[1][c_uavg + 1]) * inv_dx[1] +
                byu * (face_hi[2][c_uavg + 1] - face_lo[2][c_uavg + 1]) * inv_dx[2] +
                bzu * (face_hi[3][c_uavg + 1] - face_lo[3][c_uavg + 1]) * inv_dx[3]
            b_dot_grad_uz = bxu * (face_hi[1][c_uavg + 2] - face_lo[1][c_uavg + 2]) * inv_dx[1] +
                byu * (face_hi[2][c_uavg + 2] - face_lo[2][c_uavg + 2]) * inv_dx[2] +
                bzu * (face_hi[3][c_uavg + 2] - face_lo[3][c_uavg + 2]) * inv_dx[3]
            bb_grad_u = bxu * b_dot_grad_ux + byu * b_dot_grad_uy + bzu * b_dot_grad_uz
            src[iPpar(Eq)] -= 2.0 * u[iPpar(Eq)] * bb_grad_u
            src[iP(Eq)] += (u[iP(Eq)] - u[iPpar(Eq)]) * bb_grad_u
        end
        src[iP(Eq)] -= (u[iP(Eq)] - u[iPpar(Eq)] / 3.0) * div_un
    elseif !is_conserv
        src[iP(Eq)] -= phys.gamma_m1 * u[iP(Eq)] * div_un
    end

    if use_pe(Eq)
        pe = u[iPe(Eq)]
        if !phys.use_electron_entropy
            src[iPe(Eq)] -= phys.gamma_e_m1 * pe * div_un
        end
        if !phys.use_electron_energy
            src[iEnergy(Eq)] += pe * div_un
        end
    end

    # Powell 8-wave div B source
    if phys.use_divb_source
        inv_rho = 1.0 / u[iRho(Eq)]
        vx = u[iRhoUx(Eq)] * inv_rho
        vy = u[iRhoUy(Eq)] * inv_rho
        vz = u[iRhoUz(Eq)] * inv_rho
        bx = u[iBx(Eq)]; by = u[iBy(Eq)]; bz = u[iBz(Eq)]
        src[iBx(Eq)] -= div_bn * vx
        src[iBy(Eq)] -= div_bn * vy
        src[iBz(Eq)] -= div_bn * vz
        src[iRhoUx(Eq)] -= div_bn * bx
        src[iRhoUy(Eq)] -= div_bn * by
        src[iRhoUz(Eq)] -= div_bn * bz
        src[iEnergy(Eq)] -= div_bn * (bx * vx + by * vy + bz * vz)

        if UseB0
            c_dbn = idbn(phys)
            c_b0 = ib0_face(phys)
            div_b_int = div_bn
            for d in 1:3
                dbn_lo = face_lo[d][c_dbn] * inv_dx[d]
                dbn_hi = face_hi[d][c_dbn] * inv_dx[d]
                div_b_int -= (dbn_lo + dbn_hi)
                src[iRhoUx(Eq)] -= face_lo[d][c_b0] * dbn_lo + face_hi[d][c_b0] * dbn_hi
                src[iRhoUy(Eq)] -= face_lo[d][c_b0 + 1] * dbn_lo + face_hi[d][c_b0 + 1] * dbn_hi
                src[iRhoUz(Eq)] -= face_lo[d][c_b0 + 2] * dbn_lo + face_hi[d][c_b0 + 2] * dbn_hi
            end
            src[iRhoUx(Eq)] -= div_b_int * b0[1]
            src[iRhoUy(Eq)] -= div_b_int * b0[2]
            src[iRhoUz(Eq)] -= div_b_int * b0[3]
            if phys.use_b0_source
                dB0xx = (face_hi[1][c_b0] - face_lo[1][c_b0]) * inv_dx[1]
                dB0yy = (face_hi[2][c_b0 + 1] - face_lo[2][c_b0 + 1]) * inv_dx[2]
                dB0zz = (face_hi[3][c_b0 + 2] - face_lo[3][c_b0 + 2]) * inv_dx[3]
                div_b0 = dB0xx + dB0yy + dB0zz
                curl_x = (face_hi[2][c_b0 + 2] - face_lo[2][c_b0 + 2]) * inv_dx[2] -
                    (face_hi[3][c_b0 + 1] - face_lo[3][c_b0 + 1]) * inv_dx[3]
                curl_y = (face_hi[3][c_b0] - face_lo[3][c_b0]) * inv_dx[3] -
                    (face_hi[1][c_b0 + 2] - face_lo[1][c_b0 + 2]) * inv_dx[1]
                curl_z = (face_hi[1][c_b0 + 1] - face_lo[1][c_b0 + 1]) * inv_dx[1] -
                    (face_hi[2][c_b0] - face_lo[2][c_b0]) * inv_dx[2]
                src[iRhoUx(Eq)] -= bx * div_b0 + (curl_y * bz - curl_z * by)
                src[iRhoUy(Eq)] -= by * div_b0 + (curl_z * bx - curl_x * bz)
                src[iRhoUz(Eq)] -= bz * div_b0 + (curl_x * by - curl_y * bx)
            end
        end
    end

    if use_pe(Eq)
        if phys.use_electron_energy
            src[iEnergy(Eq)] += phys.inv_gamma_e_m1 * src[iPe(Eq)]
        end
        if phys.use_electron_entropy
            ne = u[iRho(Eq)] * phys.electron_per_mass
            src[iPe(Eq)] = src[iPe(Eq)] * ne^(-phys.gamma_e_m1) -
                phys.gamma_e_m1 * u[iPe(Eq)] * ne^(-phys.gamma_e) * (phys.electron_per_mass * src[iRho(Eq)])
        end
    end

    @inbounds for n in 1:NF
        src[n] = dt * (src[n] + R[n])
    end

    if is_conserv
        src[iP(Eq)] = src[iEnergy(Eq)]
    end

    add_old = add_to_old_state(stage)
    need_old = add_old || stage.i_stage > 1
    old_c = need_old ? _state_to_conservative(phys, u0, is_conserv, b0) : u0
    base_c = add_old ? old_c : _state_to_conservative(phys, u, is_conserv, b0)

    unew = MVector{NV, Float64}(undef)
    @inbounds for n in 1:NV
        unew[n] = base_c[n] + src[n]
    end

    if !add_old && stage.i_stage > 1
        c1 = rk_old_weight(stage)
        @inbounds for n in 1:NV
            unew[n] = c1 * old_c[n] + (1.0 - c1) * unew[n]
        end
    end

    if use_pe(Eq) && phys.use_electron_entropy && unew[iPe(Eq)] > 0.0
        unew[iPe(Eq)] *= max(0.0, unew[iRho(Eq)] * phys.electron_per_mass)^phys.gamma_e_m1
    end

    if nspecies(Eq) > 0
        sp0 = iSp0(Eq)
        s_sum = 0.0
        for s in 0:(nspecies(Eq) - 1)
            v = max(0.0, unew[sp0 + s])
            unew[sp0 + s] = v
            s_sum += v
        end
        unew[iRho(Eq)] = s_sum
    end

    is_bad = !(unew[iRho(Eq)] > 0.0) && (phys.rho_min < 0.0 || phys.use_fofc_repair)
    if phys.rho_min >= 0.0
        unew[iRho(Eq)] = max(phys.rho_min, unew[iRho(Eq)])
    end

    if phys.use_boris_simple
        rho_b = max(1.0e-30, unew[iRho(Eq)])
        fbx_n = unew[iBx(Eq)] + b0[1]
        fby_n = unew[iBy(Eq)] + b0[2]
        fbz_n = unew[iBz(Eq)] + b0[3]
        inv_g2 = 1.0 / (1.0 + ((fbx_n * fbx_n + fby_n * fby_n + fbz_n * fbz_n) / rho_b) * phys.inv_clight2)
        unew[iRhoUx(Eq)] *= inv_g2
        unew[iRhoUy(Eq)] *= inv_g2
        unew[iRhoUz(Eq)] *= inv_g2
    end

    # BATS-R-US dB trick on stage 1 of 2-stage half-step
    if phys.use_db_trick && is_conserv && stage.is_half_step &&
            ((stage.n_stage == 2 && stage.i_stage == 1) || (stage.n_stage == 1 && !stage.is_time_accurate))
        unew[iP(Eq)] += 0.5 * (src[iBx(Eq)]^2 + src[iBy(Eq)]^2 + src[iBz(Eq)]^2)
    end

    # Convert energy back to thermal pressure
    if is_conserv
        rho_n = max(1.0e-30, unew[iRho(Eq)])
        mx = unew[iRhoUx(Eq)]; my = unew[iRhoUy(Eq)]; mz = unew[iRhoUz(Eq)]
        bx = unew[iBx(Eq)]; by = unew[iBy(Eq)]; bz = unew[iBz(Eq)]
        e_int = unew[iP(Eq)] - 0.5 * (mx * mx + my * my + mz * mz) / rho_n - 0.5 * (bx * bx + by * by + bz * bz)
        if use_pe(Eq) && phys.use_electron_energy
            e_int -= phys.inv_gamma_e_m1 * unew[iPe(Eq)]
        end
        unew[iP(Eq)] = phys.gamma_m1 * e_int
    end

    if !(unew[iP(Eq)] > 0.0) && (phys.p_min < 0.0 || phys.use_fofc_repair)
        is_bad = true
    end
    if phys.p_min >= 0.0
        unew[iP(Eq)] = max(phys.p_min, unew[iP(Eq)])
    end

    if use_pe(Eq)
        if !(unew[iPe(Eq)] > 0.0) && (phys.pe_min < 0.0 || phys.use_fofc_repair)
            is_bad = true
        end
        if phys.pe_min >= 0.0
            unew[iPe(Eq)] = max(phys.pe_min, unew[iPe(Eq)])
        end
    end

    if use_aniso(Eq)
        if !(unew[iPpar(Eq)] > 0.0)
            unew[iPpar(Eq)] = max(1.0e-30, min(unew[iP(Eq)], unew[iPpar(Eq)]))
        end
        # Keep p_perp = (3p - ppar)/2 > 0 -> ppar < 3p
        unew[iPpar(Eq)] = min(unew[iPpar(Eq)], 2.999 * unew[iP(Eq)])
    end

    # Hyperbolic GLM scalar exponential decay
    if use_hyp(Eq) && phys.use_hyp && phys.hyp_decay > 0.0
        # Decay factor exp(-dt * speed_hyp * hyp_decay) applied on final stage
        if stage.i_stage == stage.n_stage
            unew[iHyp(Eq)] *= exp(-dt * phys.speed_hyp * phys.hyp_decay)
        end
    end

    return SVector{NV, Float64}(unew), is_bad
end

"""
    after_step_cell(phys::MhdPhysics{MhdAnisoPEq}, u, dt) -> u_new

Isotropize anisotropic pressure `Ppar` toward `P` with relaxation time `tau_aniso`.
"""
@inline function after_step_cell(phys::MhdPhysics{MhdAnisoPEq, 9}, u::SVector{9, Float64}, dt::Float64)::SVector{9, Float64}
    phys.tau_aniso > 0.0 || return u
    p = u[iP(MhdAnisoPEq)]
    ppar = u[iPpar(MhdAnisoPEq)]
    ppar_new = p + (ppar - p) * exp(-dt / phys.tau_aniso)
    out = MVector{9, Float64}(u)
    out[iPpar(MhdAnisoPEq)] = ppar_new
    return SVector{9, Float64}(out)
end

@inline after_step_cell(::AbstractPhysics, u, ::Float64) = u
