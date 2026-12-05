# Shared setup, shielded line-dipole helpers, diagnostics, and PIC-compatible snapshot I/O
# for the 2D scaled global magnetosphere benchmarks in `LingXiaoFluid.jl/examples/`.

using AMReX
using LingXiaoFluid
using MagnetostaticsCore: LineDipole2D
using Printf
using StaticArrays
using Statistics

const _DEFAULT_OUT_DIR = joinpath(@__DIR__, "output_magnetosphere")

"""
    _shielded_delta_B(x, y, z, m_dip, B_imf_vec, r1, r2)

Initial perturbation field `δB(t = 0) = ∇×((g(r) - 1) A_z ẑ) + B_imf` such that
`B_tot(0) = B0 + δB(0)` is divergence-free everywhere, equals the unshielded 2D
line dipole + `B_imf` for `r <= r1`, and equals `B_imf` identically for `r >= r2`
(eliminating boundary-frozen dipole tilt), matching `LingXiaoPIC.jl`.
"""
function _shielded_delta_B(
        x::Real, y::Real, z::Real, m_dip::Real, B_imf_vec::NTuple{3, Float64}, r1::Real, r2::Real,
    )
    xf = Float64(x)
    yf = Float64(y)
    r = hypot(xf, yf)
    if r <= r1 || r < 1.0e-12
        return B_imf_vec
    end
    r2_inv = 1.0 / (r * r)
    r4_inv = r2_inv * r2_inv
    Az = Float64(m_dip) * xf * r2_inv
    b0x = -2.0 * Float64(m_dip) * xf * yf * r4_inv
    b0y = Float64(m_dip) * (xf * xf - yf * yf) * r4_inv
    if r >= r2
        w = -1.0
        dg_dr = 0.0
    else
        s = (r - r1) / (r2 - r1)
        g = 1.0 - s^3 * (10.0 - 15.0 * s + 6.0 * s^2)
        w = g - 1.0
        dg_dr = -30.0 * s^2 * (1.0 - s)^2 / (r2 - r1)
    end
    coeff = Az * dg_dr / r
    return (
        B_imf_vec[1] + w * b0x + coeff * yf,
        B_imf_vec[2] + w * b0y - coeff * xf,
        B_imf_vec[3],
    )
end

struct _MagnetosphereParams{BF}
    imf_sign::Float64
    va_over_c::Float64
    c_light::Float64
    beta_i::Float64
    beta_e::Float64
    p_i_sw::Float64
    p_e_sw::Float64
    p_tot_sw::Float64
    u_sw::Float64
    B_imf_vec::NTuple{3, Float64}
    E_sw_z::Float64
    E_sw_vec::NTuple{3, Float64}
    R_mp_init::Float64
    scale::Float64
    R_body::Float64
    R_collar::Float64
    m_dip::Float64
    r_shield_1::Float64
    r_shield_2::Float64
    tanh_width::Float64
    dx::Float64
    x_lo::Float64
    x_hi::Float64
    y_half::Float64
    nx::Int
    ny::Int
    y_bc::String
    t_end::Float64
    diag_every_t::Float64
    snap_every_t::Float64
    max_steps::Int
    rho_body_frac::Float64
    t_body_frac::Float64
    write_idl::Bool
    out_dir::String
    b0_model::BF
end

function _parse_bool_env(key::String, default::Bool)
    val = lowercase(strip(get(ENV, key, default ? "true" : "false")))
    return val in ("1", "true", "yes", "on")
end

function _load_magnetosphere_params(; default_out_dir::String = _DEFAULT_OUT_DIR)
    imf_sign = parse(Float64, get(ENV, "IMF_SIGN", "-1.0"))
    va_over_c = parse(Float64, get(ENV, "VA_OVER_C", "0.06"))
    c_light = 1.0 / va_over_c
    beta_i = parse(Float64, get(ENV, "BETA_I", "0.25"))
    beta_e = parse(Float64, get(ENV, "BETA_E", "0.75"))
    p_i_sw = 0.5 * beta_i
    p_e_sw = 0.5 * beta_e
    p_tot_sw = p_i_sw + p_e_sw
    u_sw = 3.5
    B_imf_vec = (0.0, imf_sign, 0.0)
    E_sw_z = -imf_sign * u_sw
    E_sw_vec = (0.0, 0.0, E_sw_z)

    R_mp_init = parse(Float64, get(ENV, "R_MP", "10.0"))
    scale = R_mp_init / 10.0
    R_body = 3.2 * scale
    R_collar = 5.6 * scale
    m_dip = 400.0 * scale * scale
    r_shield_1 = 6.5 * scale
    r_shield_2 = 17.5 * scale
    tanh_width = 1.5 * scale

    dx = parse(Float64, get(ENV, "DX", "0.8"))
    x_lo = parse(Float64, get(ENV, "X_LO", string(-36.0 * scale)))
    x_hi = parse(Float64, get(ENV, "X_HI", string(44.0 * scale)))
    y_half = parse(Float64, get(ENV, "Y_HALF", string(32.0 * scale)))
    nx = round(Int, (x_hi - x_lo) / dx)
    ny = round(Int, (2.0 * y_half) / dx)
    y_bc = lowercase(strip(get(ENV, "Y_BC", "open")))
    y_bc in ("open", "outflow", "inflow") ||
        throw(ArgumentError("Unsupported Y_BC=$y_bc (expected open, outflow, or inflow)"))

    t_end = parse(Float64, get(ENV, "T_END", "11.52"))
    diag_every_t = parse(Float64, get(ENV, "DIAG_EVERY_T", "0.36"))
    snap_every_t = parse(Float64, get(ENV, "SNAP_EVERY_T", "0.0"))
    max_steps = parse(Int, get(ENV, "MAX_STEPS", "0"))
    rho_body_frac = parse(Float64, get(ENV, "RHO_BODY_FRAC", "0.35"))
    t_body_frac = parse(Float64, get(ENV, "T_BODY_FRAC", "0.5"))
    write_idl = _parse_bool_env("WRITE_IDL", false)
    out_dir = get(ENV, "OUT_DIR", default_out_dir)
    mkpath(out_dir)

    b0_model = LineDipole2D(SVector(0.0, -m_dip); r_min = 0.5 * R_body, k = 1.0)

    return _MagnetosphereParams(
        imf_sign, va_over_c, c_light, beta_i, beta_e, p_i_sw, p_e_sw, p_tot_sw,
        u_sw, B_imf_vec, E_sw_z, E_sw_vec,
        R_mp_init, scale, R_body, R_collar, m_dip, r_shield_1, r_shield_2, tanh_width,
        dx, x_lo, x_hi, y_half, nx, ny, y_bc,
        t_end, diag_every_t, snap_every_t, max_steps,
        rho_body_frac, t_body_frac, write_idl, out_dir, b0_model,
    )
end

"""
    _ShieldedInflowBC{NV, BF}

`isbitstype` callable for `BC_VARY` enforcing `B_tot = B_imf` (`B1 = B_imf - B0(x, y, z)`)
on upstream inflow ghost cells so `LineDipole2D` does not induce boundary current layers.
"""
struct _ShieldedInflowBC{NV, BF}
    u_base::SVector{NV, Float64}
    ibx::Int
    b0_field::BF
end

@inline function (bc::_ShieldedInflowBC{NV, BF})(
        x::Float64, y::Float64, z::Float64, ::Float64,
    )::SVector{NV, Float64} where {NV, BF}
    b0 = bc.b0_field(x, y, z)
    u = MVector{NV, Float64}(bc.u_base)
    @inbounds begin
        u[bc.ibx] -= Float64(b0[1])
        u[bc.ibx + 1] -= Float64(b0[2])
        u[bc.ibx + 2] -= Float64(b0[3])
    end
    return SVector{NV, Float64}(u)
end

function _build_magnetosphere_grid(
        p::_MagnetosphereParams;
        max_level::Int = 0,
        refine_shapes::Vector{AbstractGeoShape} = AbstractGeoShape[],
        n_ghost::Int = 2,
        max_grid_size::Int = 64,
        body_fix_b::Bool = true,
    )
    gcfg = GridConfig(
        n_cells = (p.nx, p.ny, 1),
        prob_lo = (p.x_lo, -p.y_half, -0.5 * p.dx),
        prob_hi = (p.x_hi, p.y_half, 0.5 * p.dx),
        is_periodic = (false, false, true),
        max_level = max_level,
        max_grid_size = max_grid_size,
        n_ghost = n_ghost,
        use_body = true,
        body_center = (0.0, 0.0, 0.0),
        body_radius = p.R_body,
        body_fix_b = body_fix_b,
    )
    return FluidGrid(gcfg; refine_shapes = refine_shapes)
end

function _build_magnetosphere_bc(p::_MagnetosphereParams)
    y_bct = p.y_bc == "inflow" ? BC_VARY : BC_FLOAT
    return BCConfig(
        xlo = BC_VARY,
        xhi = BC_FLOAT,
        ylo = y_bct,
        yhi = y_bct,
        zlo = BC_PERIODIC,
        zhi = BC_PERIODIC,
    )
end

@inline _sw_taper(p::_MagnetosphereParams, x::Float64, y::Float64) =
    0.5 * (1.0 + tanh((hypot(x, y) - p.R_mp_init) / p.tanh_width))

function _extract_level0_2d(solver::FluidSolver, comp::Int)
    grid = solver.grid
    dlo = grid.domain_lo[1]
    dhi = grid.domain_hi[1]
    nx = dhi[1] - dlo[1] + 1
    ny = dhi[2] - dlo[2] + 1
    k0 = dlo[3]
    plo = AMReX.prob_lo(grid, 0)
    dx = AMReX.cell_size(grid, 0)
    xr = [plo[1] + (dlo[1] + i - 0.5) * dx[1] for i in 1:nx]
    yr = [plo[2] + (dlo[2] + j - 0.5) * dx[2] for j in 1:ny]
    mat = zeros(Float64, nx, ny)

    mf = solver.state_new[1]
    if grid.is_gpu
        AMReX.sync_julia_stream!()
        mf_h = AMReX.pinned_multifab(mf)
        AMReX.copy_mf_to_host!(mf_h, mf; nghost = Int32(0))
        AMReX.each_fab(mf_h; tiling = false) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            k0 in rz || return
            @inbounds for j in ry, i in rx
                mat[i - dlo[1] + 1, j - dlo[2] + 1] = Float64(arr[i, j, k0, comp])
            end
        end
    else
        AMReX.each_fab(mf; tiling = false) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            k0 in rz || return
            @inbounds for j in ry, i in rx
                mat[i - dlo[1] + 1, j - dlo[2] + 1] = Float64(arr[i, j, k0, comp])
            end
        end
    end
    return xr, yr, mat
end

function _compute_curl_2d(
        bx1::Matrix{Float64}, by1::Matrix{Float64}, bz1::Matrix{Float64}, dx::Float64,
    )
    nx, ny = size(bx1)
    jx = zeros(Float64, nx, ny)
    jy = zeros(Float64, nx, ny)
    jz = zeros(Float64, nx, ny)
    inv_2dx = 0.5 / dx
    @inbounds for j in 2:(ny - 1), i in 2:(nx - 1)
        jx[i, j] = (bz1[i, j + 1] - bz1[i, j - 1]) * inv_2dx
        jy[i, j] = -(bz1[i + 1, j] - bz1[i - 1, j]) * inv_2dx
        jz[i, j] = (by1[i + 1, j] - by1[i - 1, j]) * inv_2dx -
            (bx1[i, j + 1] - bx1[i, j - 1]) * inv_2dx
    end
    return jx, jy, jz
end

function _compute_grad_2d(f::Matrix{Float64}, dx::Float64)
    nx, ny = size(f)
    gx = zeros(Float64, nx, ny)
    gy = zeros(Float64, nx, ny)
    inv_2dx = 0.5 / dx
    @inbounds for j in 2:(ny - 1), i in 2:(nx - 1)
        gx[i, j] = (f[i + 1, j] - f[i - 1, j]) * inv_2dx
        gy[i, j] = (f[i, j + 1] - f[i, j - 1]) * inv_2dx
    end
    return gx, gy
end

function _compute_b0_grid(p::_MagnetosphereParams, xr::Vector{Float64}, yr::Vector{Float64})
    nx, ny = length(xr), length(yr)
    b0x = zeros(Float64, nx, ny)
    b0y = zeros(Float64, nx, ny)
    @inbounds for j in 1:ny, i in 1:nx
        b = p.b0_model(xr[i], yr[j], 0.0)
        b0x[i, j] = Float64(b[1])
        b0y[i, j] = Float64(b[2])
    end
    return b0x, b0y
end

function _compute_shell_and_epar(
        xr::Vector{Float64}, yr::Vector{Float64},
        ni_norm::Matrix{Float64},
        bx::Matrix{Float64}, by::Matrix{Float64}, bz::Matrix{Float64},
        ex::Matrix{Float64}, ey::Matrix{Float64}, ez::Matrix{Float64},
        R_body::Float64, dx::Float64, E_sw_z::Float64,
    )
    nx, ny = size(ni_norm)
    epar_norm = zeros(Float64, nx, ny)
    r_shell_hi = R_body + 3.0 * dx
    inv_E_sw = 1.0 / max(1.0e-30, abs(E_sw_z))

    max_ni_norm = 0.0
    epar_shell_sq = 0.0
    epar_shell_max = 0.0
    n_shell = 0

    @inbounds for j in 1:ny, i in 1:nx
        r = hypot(xr[i], yr[j])
        bmag = sqrt(bx[i, j]^2 + by[i, j]^2 + bz[i, j]^2)
        ep = bmag > 1.0e-12 ? (ex[i, j] * bx[i, j] + ey[i, j] * by[i, j] + ez[i, j] * bz[i, j]) / bmag : 0.0
        ep_n = ep * inv_E_sw
        epar_norm[i, j] = ep_n
        if r > R_body
            ni_norm[i, j] > max_ni_norm && (max_ni_norm = ni_norm[i, j])
        end
        if R_body < r <= r_shell_hi
            n_shell += 1
            epar_shell_sq += ep_n * ep_n
            abs(ep_n) > epar_shell_max && (epar_shell_max = abs(ep_n))
        end
    end
    rms_Epar_shell = n_shell > 0 ? sqrt(epar_shell_sq / n_shell) : 0.0
    return epar_norm, max_ni_norm, rms_Epar_shell, epar_shell_max
end

"""
    _compute_subsolar_metrics(xr, yr, ni_norm, ux, by_tot, R_body, imf_sign, u_sw)

Estimate dayside bow-shock location `x_bs` (`ni_norm >= 1.5`) and magnetopause standoff
`x_mp` (outermost `By` reversal for southward IMF, or flow stagnation `ux <= 0.25 * u_sw`
fallback for northward IMF) along the subsolar line `y ≈ 0`, `x < -R_body`.
"""
function _compute_subsolar_metrics(
        xr::Vector{Float64}, yr::Vector{Float64},
        ni_norm::Matrix{Float64}, ux::Matrix{Float64}, by_tot::Matrix{Float64},
        R_body::Float64, imf_sign::Float64, u_sw::Float64,
    )
    # Average over the two cells straddling y = 0 (or nearest row if odd ny)
    abs_y = abs.(yr)
    min_ay = minimum(abs_y)
    j_rows = findall(v -> abs(v - min_ay) <= 1.0e-9 + 1.0e-6, abs_y)
    nx = length(xr)

    x_bs = NaN
    x_mp = NaN
    prev_by = NaN
    prev_x = NaN

    for i in 1:nx
        x = xr[i]
        x >= -R_body && break
        ni_c = mean(@view ni_norm[i, j_rows])
        ux_c = mean(@view ux[i, j_rows])
        by_c = mean(@view by_tot[i, j_rows])

        if isnan(x_bs) && ni_c >= 1.5
            x_bs = x
        end
        if imf_sign < 0.0
            if !isnan(prev_by) && prev_by <= 0.0 && by_c > 0.0
                alpha = abs(prev_by) / max(1.0e-30, abs(prev_by) + abs(by_c))
                x_mp = prev_x + alpha * (x - prev_x)
            end
        elseif isnan(x_mp) && !isnan(x_bs) && ux_c <= 0.25 * u_sw
            x_mp = x
        end
        prev_by = by_c
        prev_x = x
    end
    return x_bs, x_mp
end

function _write_magnetosphere_snapshot_bin(
        path::String,
        xr::Vector{Float64}, yr::Vector{Float64},
        ni_norm::Matrix{Float64}, ne_norm::Matrix{Float64},
        rhoq_norm::Matrix{Float64}, epar_norm::Matrix{Float64},
        bx::Matrix{Float64}, by::Matrix{Float64}, bz::Matrix{Float64},
        ex::Matrix{Float64}, ey::Matrix{Float64}, ez::Matrix{Float64},
        R_body::Float64, R_collar::Float64,
    )
    nx, ny = size(ni_norm)
    open(path, "w") do io
        write(
            io,
            Float64(nx), Float64(ny),
            Float64(first(xr)), Float64(last(xr)),
            Float64(first(yr)), Float64(last(yr)),
            R_body, R_collar,
        )
        write(io, Matrix{Float64}(ni_norm))
        write(io, Matrix{Float64}(ne_norm))
        write(io, Matrix{Float64}(rhoq_norm))
        write(io, Matrix{Float64}(epar_norm))
        write(io, Matrix{Float64}(bx))
        write(io, Matrix{Float64}(by))
        write(io, Matrix{Float64}(bz))
        write(io, Matrix{Float64}(ex))
        write(io, Matrix{Float64}(ey))
        write(io, Matrix{Float64}(ez))
    end
    return path
end
