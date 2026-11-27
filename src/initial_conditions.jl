# Preset initial conditions for LingXiaoFluid.jl (mirroring LingXiaoPIC.jl initial_conditions.jl & FLX InitialState.h)

abstract type AbstractInitialCondition end

"""
    ScalarAdvectionIC(; kind=:gaussian, center=(0.5, 0.5, 0.5), width=0.1, amplitude=1.0, k=(2π, 0.0, 0.0))

Initial condition for `ScalarEq`: `:gaussian`, `:sine`, or `:tophat`.
"""
Base.@kwdef struct ScalarAdvectionIC <: AbstractInitialCondition
    kind::Symbol = :gaussian
    center::NTuple{3, Float64} = (0.5, 0.5, 0.5)
    width::Float64 = 0.1
    amplitude::Float64 = 1.0
    k::NTuple{3, Float64} = (2π, 0.0, 0.0)
end

function (ic::ScalarAdvectionIC)(x::Float64, y::Float64, z::Float64)::SVector{1, Float64}
    if ic.kind === :sine
        return SVector{1, Float64}(ic.amplitude * sin(ic.k[1] * x + ic.k[2] * y + ic.k[3] * z))
    elseif ic.kind === :tophat
        r2 = (x - ic.center[1])^2 + (y - ic.center[2])^2
        return SVector{1, Float64}(r2 <= ic.width^2 ? ic.amplitude : 0.0)
    else
        r2 = (x - ic.center[1])^2 + (y - ic.center[2])^2
        return SVector{1, Float64}(ic.amplitude * exp(-r2 / (ic.width * ic.width)))
    end
end

"""
    ShockTubeIC(; kind=:brio_wu, x0=0.5)

1D Riemann problem along `x`: `:brio_wu` (classic MHD shock tube) or `:sod` (hydrodynamic Sod).
Returns primitive state `(Rho, ux, uy, uz, Bx, By, Bz, P)` for `MhdEq`.
"""
Base.@kwdef struct ShockTubeIC <: AbstractInitialCondition
    kind::Symbol = :brio_wu
    x0::Float64 = 0.5
end

function (ic::ShockTubeIC)(x::Float64, y::Float64, z::Float64)::SVector{8, Float64}
    return if ic.kind === :sod
        if x < ic.x0
            return SVector{8, Float64}(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
        else
            return SVector{8, Float64}(0.125, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1)
        end
    else # Brio-Wu
        if x < ic.x0
            return SVector{8, Float64}(1.0, 0.0, 0.0, 0.0, 0.75, 1.0, 0.0, 1.0)
        else
            return SVector{8, Float64}(0.125, 0.0, 0.0, 0.0, 0.75, -1.0, 0.0, 0.1)
        end
    end
end

"""
    AlfvenWaveIC(; rho0=1.0, p0=0.1, bx0=1.0, amp=0.1, wavelength=1.0)

Exact circularly polarized Alfvén wave propagating along `x` (ideal for convergence testing).
"""
Base.@kwdef struct AlfvenWaveIC <: AbstractInitialCondition
    rho0::Float64 = 1.0
    p0::Float64 = 0.1
    bx0::Float64 = 1.0
    amp::Float64 = 0.1
    wavelength::Float64 = 1.0
end

function (ic::AlfvenWaveIC)(x::Float64, y::Float64, z::Float64)::SVector{8, Float64}
    k = 2π / ic.wavelength
    phi = k * x
    # v_A = Bx / sqrt(rho0); for right-going wave du_perp = -dB_perp / sqrt(rho0)
    inv_sqrho = 1.0 / sqrt(ic.rho0)
    by = ic.amp * sin(phi)
    bz = ic.amp * cos(phi)
    uy = -by * inv_sqrho
    uz = -bz * inv_sqrho
    return SVector{8, Float64}(ic.rho0, 0.0, uy, uz, ic.bx0, by, bz, ic.p0)
end

"""
    OrszagTangIC(; gamma=5/3)

Classic 2D Orszag-Tang MHD vortex on `[0, 1] x [0, 1]` (or `[0, 2π]^2` if `L = 2π`).
"""
Base.@kwdef struct OrszagTangIC <: AbstractInitialCondition
    gamma::Float64 = 5.0 / 3.0
    L::Float64 = 1.0
end

function (ic::OrszagTangIC)(x::Float64, y::Float64, z::Float64)::SVector{8, Float64}
    k = 2π / ic.L
    rho = ic.gamma * ic.gamma / (4π)
    p = ic.gamma / (4π)
    ux = -sin(k * y)
    uy = sin(k * x)
    bx = -sin(k * y) / sqrt(4π)
    by = sin(2.0 * k * x) / sqrt(4π)
    return SVector{8, Float64}(rho, ux, uy, 0.0, bx, by, 0.0, p)
end

"""
    MhdBlastIC(; rho0=1.0, p_bg=0.1, p_blast=10.0, r_blast=0.1, b0=(1.0/sqrt(2), 1.0/sqrt(2), 0.0), center=(0.5, 0.5, 0.5))

2D/3D magnetized blast wave (standard test for positivity preservation and FOFC).
"""
Base.@kwdef struct MhdBlastIC <: AbstractInitialCondition
    rho0::Float64 = 1.0
    p_bg::Float64 = 0.1
    p_blast::Float64 = 10.0
    r_blast::Float64 = 0.1
    b0::NTuple{3, Float64} = (1.0 / sqrt(2.0), 1.0 / sqrt(2.0), 0.0)
    center::NTuple{3, Float64} = (0.5, 0.5, 0.5)
    is_2d::Bool = true
end

function (ic::MhdBlastIC)(x::Float64, y::Float64, z::Float64)::SVector{8, Float64}
    dx = x - ic.center[1]
    dy = y - ic.center[2]
    dz = ic.is_2d ? 0.0 : (z - ic.center[3])
    r2 = dx * dx + dy * dy + dz * dz
    p = r2 <= ic.r_blast * ic.r_blast ? ic.p_blast : ic.p_bg
    return SVector{8, Float64}(ic.rho0, 0.0, 0.0, 0.0, ic.b0[1], ic.b0[2], ic.b0[3], p)
end

"""
    GemReconnectIC(; B0=1.0, lambda=0.5, psi0=0.1, Lx=25.6, Ly=12.8, rho0=1.0, rho_bg=0.2)

GEM magnetic reconnection Harris current sheet initial condition.
"""
Base.@kwdef struct GemReconnectIC <: AbstractInitialCondition
    B0::Float64 = 1.0
    lambda::Float64 = 0.5
    psi0::Float64 = 0.1
    Lx::Float64 = 25.6
    Ly::Float64 = 12.8
    rho0::Float64 = 1.0
    rho_bg::Float64 = 0.2
end

function (ic::GemReconnectIC)(x::Float64, y::Float64, z::Float64)::SVector{8, Float64}
    s = sech(y / ic.lambda)
    rho = ic.rho_bg + ic.rho0 * s * s
    p = 0.5 * ic.B0 * ic.B0 * rho / ic.rho0
    kx = 2π / ic.Lx
    ky = π / ic.Ly
    bx = ic.B0 * tanh(y / ic.lambda) - ic.psi0 * ky * cos(kx * x) * sin(ky * y)
    by = ic.psi0 * kx * sin(kx * x) * cos(ky * y)
    return SVector{8, Float64}(rho, 0.0, 0.0, 0.0, bx, by, 0.0, p)
end

"""
    extend_mhd_prim(::Type{Eq}, w8::SVector{8, Float64}; pe_frac=0.5) -> SVector{NV, Float64}

Lift an 8-component ideal MHD primitive vector `(Rho, ux, uy, uz, Bx, By, Bz, P)` to
extended single-fluid MHD equations (`MhdHypEq`, `MhdPeEq`, `MhdHypPeEq`, `MhdAnisoPEq`, `MhdMultiSpeciesEq`).
"""
@inline extend_mhd_prim(::Type{MhdEq}, w8::SVector{8, Float64}; pe_frac::Float64 = 0.5) = w8

@inline function extend_mhd_prim(::Type{MhdHypEq}, w8::SVector{8, Float64}; pe_frac::Float64 = 0.5)
    return SVector{9, Float64}(w8[1], w8[2], w8[3], w8[4], w8[5], w8[6], w8[7], 0.0, w8[8])
end

@inline function extend_mhd_prim(::Type{MhdPeEq}, w8::SVector{8, Float64}; pe_frac::Float64 = 0.5)
    pe = pe_frac * w8[8]
    pi_ = (1.0 - pe_frac) * w8[8]
    return SVector{9, Float64}(w8[1], w8[2], w8[3], w8[4], w8[5], w8[6], w8[7], pe, pi_)
end

@inline function extend_mhd_prim(::Type{MhdHypPeEq}, w8::SVector{8, Float64}; pe_frac::Float64 = 0.5)
    pe = pe_frac * w8[8]
    pi_ = (1.0 - pe_frac) * w8[8]
    return SVector{10, Float64}(w8[1], w8[2], w8[3], w8[4], w8[5], w8[6], w8[7], 0.0, pe, pi_)
end

@inline function extend_mhd_prim(::Type{MhdAnisoPEq}, w8::SVector{8, Float64}; pe_frac::Float64 = 0.5)
    return SVector{9, Float64}(w8[1], w8[2], w8[3], w8[4], w8[5], w8[6], w8[7], w8[8], w8[8])
end

"""
    SixMomentShockTubeIC(; x0=0.0, mass_ratio=100.0, aniso_ratio=1.0)

1D ion-electron six-moment Brio-Wu shock tube along `x` (matching C++ FLX `sm_shock.in` /
BATS-R-US `Param/SIXMOMENT/PARAM.in.shock`). Returns a 20-component primitive state for
`SixMomentEq{2}`: `(Rho1, ux1, uy1, uz1, Ppar1, P1, Rho2, ..., P2, Bx..Bz, Ex..Ez, HypB, HypE)`.
"""
Base.@kwdef struct SixMomentShockTubeIC <: AbstractInitialCondition
    x0::Float64 = 0.0
    mass_ratio::Float64 = 100.0
    aniso_ratio::Float64 = 1.0
end

function (ic::SixMomentShockTubeIC)(x::Float64, y::Float64, z::Float64)::SVector{20, Float64}
    inv_mr = 1.0 / ic.mass_ratio
    if x < ic.x0
        rho_i = 1.0; p_i = 0.5e-4; ppar_i = ic.aniso_ratio * p_i
        rho_e = rho_i * inv_mr; p_e = 0.5e-4; ppar_e = ic.aniso_ratio * p_e
        bx = 0.75e-2; by = 1.0e-2
    else
        rho_i = 0.125; p_i = 0.05e-4; ppar_i = ic.aniso_ratio * p_i
        rho_e = rho_i * inv_mr; p_e = 0.05e-4; ppar_e = ic.aniso_ratio * p_e
        bx = 0.75e-2; by = -1.0e-2
    end
    return SVector{20, Float64}(
        rho_i, 0.0, 0.0, 0.0, ppar_i, p_i,
        rho_e, 0.0, 0.0, 0.0, ppar_e, p_e,
        bx, by, 0.0,
        0.0, 0.0, 0.0,
        0.0, 0.0,
    )
end

"""
    TenMomentShockTubeIC(; x0=0.0, mass_ratio=25.0)

1D ion-electron ten-moment Brio-Wu shock tube along `x` (Hakim 2008 / Gkeyll benchmark).
Returns a 28-component primitive state for `TenMomentEq{2}`.
"""
Base.@kwdef struct TenMomentShockTubeIC <: AbstractInitialCondition
    x0::Float64 = 0.0
    mass_ratio::Float64 = 25.0
end

function (ic::TenMomentShockTubeIC)(x::Float64, y::Float64, z::Float64)::SVector{28, Float64}
    inv_mr = 1.0 / ic.mass_ratio
    if x < ic.x0
        rho_i = 1.0; p_i = 0.5; rho_e = rho_i * inv_mr; p_e = 0.5
        bx = 0.75; by = 1.0
    else
        rho_i = 0.125; p_i = 0.05; rho_e = rho_i * inv_mr; p_e = 0.05
        bx = 0.75; by = -1.0
    end
    return SVector{28, Float64}(
        rho_i, 0.0, 0.0, 0.0, p_i, 0.0, 0.0, p_i, 0.0, p_i,
        rho_e, 0.0, 0.0, 0.0, p_e, 0.0, 0.0, p_e, 0.0, p_e,
        bx, by, 0.0,
        0.0, 0.0, 0.0,
        0.0, 0.0,
    )
end

"""
    TenMomentGemReconnectIC(; B0=1.0, lambda=0.5, psi0=0.1, Lx=25.6, Ly=12.8,
                              n0=1.0, n_bg=0.2, mass_ratio=25.0, Ti_over_Te=5.0)

2D GEM magnetic reconnection Harris sheet equilibrium for `TenMomentEq{2}` (Wang et al. 2015,
Gkeyll 10-moment benchmark) with exact two-fluid diamagnetic current balance for ions and
electrons (`E = 0`, `P_ij = p_s δ_ij`, `J_z,i / J_z,e = T_i / T_e`).
"""
Base.@kwdef struct TenMomentGemReconnectIC <: AbstractInitialCondition
    B0::Float64 = 1.0
    lambda::Float64 = 0.5
    psi0::Float64 = 0.1
    Lx::Float64 = 25.6
    Ly::Float64 = 12.8
    n0::Float64 = 1.0
    n_bg::Float64 = 0.2
    mass_ratio::Float64 = 25.0
    Ti_over_Te::Float64 = 5.0
end

function (ic::TenMomentGemReconnectIC)(x::Float64, y::Float64, z::Float64)::SVector{28, Float64}
    s = sech(y / ic.lambda)
    s2 = s * s
    n = ic.n_bg + ic.n0 * s2
    rho_i = n
    rho_e = n / ic.mass_ratio

    p_tot = 0.5 * ic.B0 * ic.B0 * (n / ic.n0)
    fi = ic.Ti_over_Te / (1.0 + ic.Ti_over_Te)
    fe = 1.0 / (1.0 + ic.Ti_over_Te)
    p_i = fi * p_tot
    p_e = fe * p_tot

    # Harris sheet current J_z = -∂_y B_x = -(B0 / lambda) sech^2(y / lambda)
    jz = -(ic.B0 / ic.lambda) * s2
    uz_i = fi * jz / n
    uz_e = -fe * jz / n

    kx = 2π / ic.Lx
    ky = π / ic.Ly
    bx = ic.B0 * tanh(y / ic.lambda) - ic.psi0 * ky * cos(kx * x) * sin(ky * y)
    by = ic.psi0 * kx * sin(kx * x) * cos(ky * y)

    return SVector{28, Float64}(
        rho_i, 0.0, 0.0, uz_i, p_i, 0.0, 0.0, p_i, 0.0, p_i,
        rho_e, 0.0, 0.0, uz_e, p_e, 0.0, 0.0, p_e, 0.0, p_e,
        bx, by, 0.0,
        0.0, 0.0, 0.0,
        0.0, 0.0,
    )
end
