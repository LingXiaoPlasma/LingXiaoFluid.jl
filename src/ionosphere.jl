# Magnetosphere-Ionosphere (MI) coupling via IonosphereElectrodynamics.jl
#
# Extracts field-aligned currents J_parallel = (J ⋅ B) / |B| on a shell at radius r_fac,
# maps along the planet's internal field model (dipole or multipole/IGRF) onto the
# spherical ionospheric grid using a single batched MPI reduction per AMR level, solves for
# the electrostatic potential Φ, and imposes the mapped E×B + corotation convection flow
# inside planet body cells.

"""
    FluidIonosphereCoupler(solver::IonosphereSolver; r_fac, field_model = DipoleFieldModel(solver.frame),
                           cadence_steps = 1, cadence_dt = 0.0, fac_scale = 1.0,
                           u_scale = 1.0, u_max = Inf, active = true)

Coupler connecting a [`FluidSolver`](@ref) to an [`IonosphereSolver`](@ref) from
`IonosphereElectrodynamics.jl`.

All `(theta[i], phi[j])` FAC sample points at radius `r_fac` are pre-mapped on construction
and reduced across MPI ranks using batched `AMReX.parallel_reduce_sum_real_vec!` calls.
"""
mutable struct FluidIonosphereCoupler{FT <: AbstractFloat, FM <: AbstractIonosphereFieldModel}
    solver::IonosphereSolver{FT}
    field_model::FM
    r_fac::Float64
    cadence_steps::Int
    cadence_dt::Float64
    last_solve_step::Int
    last_solve_time::Float64
    fac_scale::Float64
    u_scale::Float64
    u_max::Float64
    active::Bool
    jr_buf::Matrix{FT}
    flat_buf::Vector{Float64}
    found_mask::BitVector
    sample_pts::Vector{NTuple{3, Float64}}
    br_over_b::Vector{Float64}
    b_iono_mag::Vector{Float64}
    pt_valid::BitVector
end

function FluidIonosphereCoupler(
        solver::IonosphereSolver{FT};
        r_fac::Real = 1.5 * Float64(solver.frame.r_iono),
        field_model::AbstractIonosphereFieldModel = DipoleFieldModel(solver.frame),
        cadence_steps::Int = 1,
        cadence_dt::Real = 0.0,
        fac_scale::Real = 1.0,
        u_scale::Real = 1.0,
        u_max::Real = solver.config.u_max,
        active::Bool = true,
    ) where {FT <: AbstractFloat}
    rf = Float64(r_fac)
    rf > Float64(solver.frame.r_iono) || throw(
        ArgumentError("r_fac ($rf) must exceed solver.frame.r_iono ($(solver.frame.r_iono))"),
    )
    nt = solver.n_theta
    np = solver.n_phi
    npts = nt * np
    jr_buf = zeros(FT, nt, np)
    flat_buf = zeros(Float64, 2 * npts)
    found_mask = falses(npts)
    sample_pts = Vector{NTuple{3, Float64}}(undef, npts)
    br_over_b = Vector{Float64}(undef, npts)
    b_iono_mag = Vector{Float64}(undef, npts)
    pt_valid = falses(npts)

    idx = 0
    for j in 1:np, i in 1:nt
        idx += 1
        ok, x_fac, _, _, b_mag, br_b = map_fac_sample_point(
            field_model, Float64(solver.theta[i]), Float64(solver.phi[j]), rf,
        )
        pt_valid[idx] = ok
        if ok
            sample_pts[idx] = (Float64(x_fac[1]), Float64(x_fac[2]), Float64(x_fac[3]))
            b_iono_mag[idx] = Float64(b_mag)
            br_over_b[idx] = Float64(br_b)
        else
            sample_pts[idx] = (0.0, 0.0, 0.0)
            b_iono_mag[idx] = 0.0
            br_over_b[idx] = 0.0
        end
    end

    return FluidIonosphereCoupler{FT, typeof(field_model)}(
        solver,
        field_model,
        rf,
        max(1, cadence_steps),
        Float64(cadence_dt),
        -1,
        -Inf,
        Float64(fac_scale),
        Float64(u_scale),
        Float64(u_max),
        active,
        jr_buf,
        flat_buf,
        found_mask,
        sample_pts,
        br_over_b,
        b_iono_mag,
        pt_valid,
    )
end

@inline function _cell_curl_b1(
        arr, i::Int, j::Int, k::Int,
        ibx::Int, iby::Int, ibz::Int,
        inv_dx::NTuple{3, Float64},
        active::NTuple{3, Bool},
    )::NTuple{3, Float64}
    ax = axes(arr, 1)
    ay = axes(arr, 2)
    az = axes(arr, 3)

    dBx_dy = 0.0; dBx_dz = 0.0
    dBy_dx = 0.0; dBy_dz = 0.0
    dBz_dx = 0.0; dBz_dy = 0.0

    @inbounds begin
        if active[1]
            im = max(first(ax), i - 1)
            ip = min(last(ax), i + 1)
            span = Float64(ip - im)
            if span > 0.0
                scale = inv_dx[1] / span
                dBy_dx = (arr[ip, j, k, iby] - arr[im, j, k, iby]) * scale
                dBz_dx = (arr[ip, j, k, ibz] - arr[im, j, k, ibz]) * scale
            end
        end
        if active[2]
            jm = max(first(ay), j - 1)
            jp = min(last(ay), j + 1)
            span = Float64(jp - jm)
            if span > 0.0
                scale = inv_dx[2] / span
                dBx_dy = (arr[i, jp, k, ibx] - arr[i, jm, k, ibx]) * scale
                dBz_dy = (arr[i, jp, k, ibz] - arr[i, jm, k, ibz]) * scale
            end
        end
        if active[3]
            km = max(first(az), k - 1)
            kp = min(last(az), k + 1)
            span = Float64(kp - km)
            if span > 0.0
                scale = inv_dx[3] / span
                dBx_dz = (arr[i, j, kp, ibx] - arr[i, j, km, ibx]) * scale
                dBy_dz = (arr[i, j, kp, iby] - arr[i, j, km, iby]) * scale
            end
        end
    end
    return (dBz_dy - dBy_dz, dBx_dz - dBz_dx, dBy_dx - dBx_dy)
end

@inline function _trilin_scalar(
        arr, i0::Int, j0::Int, k0::Int, i1::Int, j1::Int, k1::Int,
        wx::Float64, wy::Float64, wz::Float64, c::Int,
    )::Float64
    ax = axes(arr, 1); ay = axes(arr, 2); az = axes(arr, 3)
    xa = clamp(i0, first(ax), last(ax)); xb = clamp(i1, first(ax), last(ax))
    ya = clamp(j0, first(ay), last(ay)); yb = clamp(j1, first(ay), last(ay))
    za = clamp(k0, first(az), last(az)); zb = clamp(k1, first(az), last(az))
    @inbounds begin
        c00 = (1.0 - wx) * arr[xa, ya, za, c] + wx * arr[xb, ya, za, c]
        c10 = (1.0 - wx) * arr[xa, yb, za, c] + wx * arr[xb, yb, za, c]
        c01 = (1.0 - wx) * arr[xa, ya, zb, c] + wx * arr[xb, ya, zb, c]
        c11 = (1.0 - wx) * arr[xa, yb, zb, c] + wx * arr[xb, yb, zb, c]
        c0 = (1.0 - wy) * c00 + wy * c10
        c1 = (1.0 - wy) * c01 + wy * c11
        return (1.0 - wz) * c0 + wz * c1
    end
end

@inline function _trilin_curl_b1(
        arr, i0::Int, j0::Int, k0::Int, i1::Int, j1::Int, k1::Int,
        wx::Float64, wy::Float64, wz::Float64,
        ibx::Int, iby::Int, ibz::Int,
        inv_dx::NTuple{3, Float64},
        active::NTuple{3, Bool},
    )::NTuple{3, Float64}
    ax = axes(arr, 1); ay = axes(arr, 2); az = axes(arr, 3)
    xa = clamp(i0, first(ax), last(ax)); xb = clamp(i1, first(ax), last(ax))
    ya = clamp(j0, first(ay), last(ay)); yb = clamp(j1, first(ay), last(ay))
    za = clamp(k0, first(az), last(az)); zb = clamp(k1, first(az), last(az))

    j000 = _cell_curl_b1(arr, xa, ya, za, ibx, iby, ibz, inv_dx, active)
    j100 = _cell_curl_b1(arr, xb, ya, za, ibx, iby, ibz, inv_dx, active)
    j010 = _cell_curl_b1(arr, xa, yb, za, ibx, iby, ibz, inv_dx, active)
    j110 = _cell_curl_b1(arr, xb, yb, za, ibx, iby, ibz, inv_dx, active)
    j001 = _cell_curl_b1(arr, xa, ya, zb, ibx, iby, ibz, inv_dx, active)
    j101 = _cell_curl_b1(arr, xb, ya, zb, ibx, iby, ibz, inv_dx, active)
    j011 = _cell_curl_b1(arr, xa, yb, zb, ibx, iby, ibz, inv_dx, active)
    j111 = _cell_curl_b1(arr, xb, yb, zb, ibx, iby, ibz, inv_dx, active)

    return ntuple(3) do d
        c00 = (1.0 - wx) * j000[d] + wx * j100[d]
        c10 = (1.0 - wx) * j010[d] + wx * j110[d]
        c01 = (1.0 - wx) * j001[d] + wx * j101[d]
        c11 = (1.0 - wx) * j011[d] + wx * j111[d]
        c0 = (1.0 - wy) * c00 + wy * c10
        c1 = (1.0 - wy) * c01 + wy * c11
        (1.0 - wz) * c0 + wz * c1
    end
end

"""
    extract_fac!(coupler::FluidIonosphereCoupler, solver::FluidSolver{Eq}) -> Matrix

Sample `J = ∇ × B1` and `B = B1 + B0` on the finest covering AMR level at every mapped
`r_fac` shell footpoint, project `J_parallel = (J ⋅ B) / |B|`, map `Jr` into
`coupler.jr_buf` using `|B_iono| / |B_fac| * (B_r_iono / |B_iono|)`, and reduce across MPI
ranks via batched `AMReX.parallel_reduce_sum_real_vec!`.
"""
function extract_fac!(coupler::FluidIonosphereCoupler{FT}, solver::FluidSolver{Eq}) where {FT, Eq}
    use_b(Eq) || throw(ArgumentError("FluidIonosphereCoupler requires an equation with magnetic field"))
    nt = coupler.solver.n_theta
    np = coupler.solver.n_phi
    npts = nt * np
    ibx, iby, ibz = iBx(Eq), iBy(Eq), iBz(Eq)

    fill!(coupler.jr_buf, zero(FT))
    fill!(coupler.found_mask, false)

    grid = solver.grid
    active = grid.active_dirs
    nlev = n_levels(grid)
    flat = coupler.flat_buf
    phys = solver.phys
    has_b = has_b0(phys)

    for lev in (nlev - 1):-1:0
        fill!(flat, 0.0)
        plo = AMReX.prob_lo(grid, lev)
        phi_hi = AMReX.prob_hi(grid, lev)
        dx = AMReX.cell_size(grid, lev)
        inv_dx = (
            active[1] ? 1.0 / dx[1] : 0.0,
            active[2] ? 1.0 / dx[2] : 0.0,
            active[3] ? 1.0 / dx[3] : 0.0,
        )
        nx_dom = round(Int, (phi_hi[1] - plo[1]) / dx[1])
        ny_dom = round(Int, (phi_hi[2] - plo[2]) / dx[2])
        nz_dom = round(Int, (phi_hi[3] - plo[3]) / dx[3])
        u_mf = solver.state_new[lev + 1]
        AMReX.fill_boundary!(u_mf, AMReX.geometry(grid, lev))
        u_host = if _is_gpu_mf(u_mf)
            hmf = AMReX.pinned_multifab(u_mf)
            AMReX.copy_mf_to_host!(hmf, u_mf; nghost = -1)
            hmf
        else
            u_mf
        end

        AMReX.each_fab(u_host) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for idx in 1:npts
                coupler.found_mask[idx] && continue
                coupler.pt_valid[idx] || continue
                x, y, z = coupler.sample_pts[idx]

                rx_rel = active[1] ? (x - plo[1]) * inv_dx[1] : 0.0
                ry_rel = active[2] ? (y - plo[2]) * inv_dx[2] : 0.0
                rz_rel = active[3] ? (z - plo[3]) * inv_dx[3] : 0.0

                ic = active[1] ? (x == phi_hi[1] ? min(floor(Int, rx_rel), nx_dom - 1) : floor(Int, rx_rel)) : 0
                jc = active[2] ? (y == phi_hi[2] ? min(floor(Int, ry_rel), ny_dom - 1) : floor(Int, ry_rel)) : 0
                kc = active[3] ? (z == phi_hi[3] ? min(floor(Int, rz_rel), nz_dom - 1) : floor(Int, rz_rel)) : 0

                if (ic in rx) && (jc in ry) && (kc in rz)
                    fi = active[1] ? (rx_rel - 0.5) : 0.0
                    fj = active[2] ? (ry_rel - 0.5) : 0.0
                    fk = active[3] ? (rz_rel - 0.5) : 0.0
                    i0 = floor(Int, fi); j0 = floor(Int, fj); k0 = floor(Int, fk)
                    wx = fi - i0; wy = fj - j0; wz = fk - k0
                    i1 = active[1] ? (i0 + 1) : i0
                    j1 = active[2] ? (j0 + 1) : j0
                    k1 = active[3] ? (k0 + 1) : k0

                    bx1 = _trilin_scalar(arr, i0, j0, k0, i1, j1, k1, wx, wy, wz, ibx)
                    by1 = _trilin_scalar(arr, i0, j0, k0, i1, j1, k1, wx, wy, wz, iby)
                    bz1 = _trilin_scalar(arr, i0, j0, k0, i1, j1, k1, wx, wy, wz, ibz)
                    b0 = has_b ? eval_b0(phys, x, y, z) : let b0s = eval_B0(coupler.field_model, (x, y, z))
                            (Float64(b0s[1]), Float64(b0s[2]), Float64(b0s[3]))
                    end
                    bx = bx1 + b0[1]; by = by1 + b0[2]; bz = bz1 + b0[3]
                    bmag2 = bx * bx + by * by + bz * bz

                    if bmag2 > 1.0e-30
                        bmag = sqrt(bmag2)
                        jx, jy, jz = _trilin_curl_b1(
                            arr, i0, j0, k0, i1, j1, k1, wx, wy, wz,
                            ibx, iby, ibz, inv_dx, active,
                        )
                        jpar = (jx * bx + jy * by + jz * bz) / bmag
                        jr_val = coupler.fac_scale * jpar * (coupler.b_iono_mag[idx] / bmag) *
                            coupler.br_over_b[idx]
                        flat[idx] = jr_val
                    else
                        flat[idx] = 0.0
                    end
                    flat[npts + idx] = 1.0
                end
            end
        end

        AMReX.parallel_reduce_sum_real_vec!(flat)

        all_done = true
        @inbounds for idx in 1:npts
            if !coupler.found_mask[idx]
                cnt = flat[npts + idx]
                if cnt > 0.0
                    i = mod1(idx, nt)
                    j = fld1(idx, nt)
                    coupler.jr_buf[i, j] = FT(flat[idx] / cnt)
                    coupler.found_mask[idx] = true
                elseif coupler.pt_valid[idx]
                    all_done = false
                end
            end
        end
        all_done && break
    end

    return coupler.jr_buf
end

"""
    update_ionosphere!(coupler::FluidIonosphereCoupler, solver::FluidSolver; force = false) -> Bool

Extract FACs when due according to `cadence_steps` / `cadence_dt` (or `force = true`) and
solve the global ionospheric potential equation. Returns `true` if a solve ran.
"""
function update_ionosphere!(
        coupler::FluidIonosphereCoupler, solver::FluidSolver; force::Bool = false,
    )::Bool
    coupler.active || return false
    due_step = coupler.last_solve_step < 0 || (solver.step - coupler.last_solve_step) >= coupler.cadence_steps
    due_dt = coupler.cadence_dt <= 0.0 || (solver.time - coupler.last_solve_time) >= coupler.cadence_dt - 1.0e-15
    (force || (due_step && due_dt)) || return false

    extract_fac!(coupler, solver)
    ok = solve_ionosphere!(coupler.solver, coupler.jr_buf)
    coupler.last_solve_step = solver.step
    coupler.last_solve_time = solver.time
    return ok
end

@inline function _set_body_velocity_state(
        phys::MhdPhysics{Eq, NV}, w_body::SVector{NV, Float64}, u_xyz::SVector{3, Float64},
    )::SVector{NV, Float64} where {Eq, NV}
    w = Base.setindex(w_body, u_xyz[1], iRhoUx(Eq))
    w = Base.setindex(w, u_xyz[2], iRhoUy(Eq))
    w = Base.setindex(w, u_xyz[3], iRhoUz(Eq))
    return prim_to_cons_state(phys, w)
end

@inline function _set_body_velocity_state(
        phys::MultiIonPhysics{NF, UsePe, NV}, w_body::SVector{NV, Float64}, u_xyz::SVector{3, Float64},
    )::SVector{NV, Float64} where {NF, UsePe, NV}
    Eq = MultiIonEq{NF, UsePe}
    w = MVector{NV, Float64}(w_body)
    @inbounds for f in 1:NF
        w[iFluidMx(Eq, f)] = u_xyz[1]
        w[iFluidMy(Eq, f)] = u_xyz[2]
        w[iFluidMz(Eq, f)] = u_xyz[3]
    end
    return prim_to_cons_state(phys, SVector{NV, Float64}(w))
end

@inline function _set_body_velocity_state(
        phys::AbstractPhysics{Eq}, w_body::SVector{NV, Float64}, ::SVector{3, Float64},
    )::SVector{NV, Float64} where {Eq, NV}
    return _body_cons_state(phys)
end

"""
    apply_ionosphere_body_bc!(mf, grid::FluidGrid, lev::Int, phys::AbstractPhysics{Eq},
                              coupler::FluidIonosphereCoupler;
                              use_threading = false, tile_buf = nothing)

Apply mapped ionospheric `E × B + corotation` convection velocity inside planetary body cells
while keeping body density, pressure, and intrinsic magnetic perturbation fixed to
`phys.body_state`.
"""
function apply_ionosphere_body_bc!(
        mf::AMReX.JlMultiFab,
        grid::FluidGrid,
        lev::Int,
        phys::AbstractPhysics{Eq},
        coupler::FluidIonosphereCoupler;
        use_threading::Bool = false,
        tile_buf::Union{Nothing, Vector{_TileEntry}} = nothing,
    ) where {Eq}
    grid.config.use_body || return nothing
    cs = grid.cell_status[lev + 1]
    nv = nvar(Eq)
    plo = AMReX.prob_lo(grid, lev)
    dx = AMReX.cell_size(grid, lev)
    iview = ionosphere_field_view(coupler.solver)
    fm = coupler.field_model
    has_b = has_b0(phys)
    body_w = _body_prim_state(phys)
    u_scl = coupler.u_scale
    u_max = coupler.u_max

    if grid.is_gpu
        mf_h = AMReX.pinned_multifab(mf)
        cs_h = AMReX.pinned_imultifab(cs)
        AMReX.copy_mf_to_host!(mf_h, mf; nghost = -1)
        AMReX.copy_mf_to_host!(cs_h, cs; nghost = -1)
        AMReX.each_fab(mf_h; tiling = false) do mfi, _, arr
            sarr = AMReX.iarray4(cs_h, mfi)
            ax, ay, az = axes(arr, 1), axes(arr, 2), axes(arr, 3)
            @inbounds for k in az, j in ay, i in ax
                if Bit.is_body(sarr[i, j, k, 1])
                    xc, yc, zc = cell_center(plo, dx, i, j, k)
                    pos = SVector{3, Float64}(xc, yc, zc)
                    b0 = has_b ? SVector{3, Float64}(eval_b0(phys, xc, yc, zc)) : eval_B0(fm, pos)
                    u_exb = eval_ionosphere_u_exb(iview, pos, b0; u_max = u_max, field_model = fm)
                    u_code = SVector{3, Float64}(u_scl * u_exb[1], u_scl * u_exb[2], u_scl * u_exb[3])
                    u_cons = _set_body_velocity_state(phys, body_w, u_code)
                    for n in 1:nv
                        arr[i, j, k, n] = u_cons[n]
                    end
                end
            end
        end
        AMReX.copy_mf_to_device!(mf, mf_h; nghost = -1)
        return nothing
    end

    _each_fab(mf, use_threading, tile_buf; allow_tiling = false) do mfi, _, arr
        sarr = AMReX.iarray4(cs, mfi)
        ax, ay, az = axes(arr, 1), axes(arr, 2), axes(arr, 3)
        @inbounds for k in az, j in ay, i in ax
            if Bit.is_body(sarr[i, j, k, 1])
                xc, yc, zc = cell_center(plo, dx, i, j, k)
                pos = SVector{3, Float64}(xc, yc, zc)
                b0 = has_b ? SVector{3, Float64}(eval_b0(phys, xc, yc, zc)) : eval_B0(fm, pos)
                u_exb = eval_ionosphere_u_exb(iview, pos, b0; u_max = u_max, field_model = fm)
                u_code = SVector{3, Float64}(u_scl * u_exb[1], u_scl * u_exb[2], u_scl * u_exb[3])
                u_cons = _set_body_velocity_state(phys, body_w, u_code)
                for n in 1:nv
                    arr[i, j, k, n] = u_cons[n]
                end
            end
        end
    end
    return nothing
end

@inline _body_prim_state(phys::MhdPhysics) = phys.body_state
@inline _body_prim_state(phys::MultiIonPhysics) = phys.body_state
@inline _body_prim_state(phys::AbstractPhysics{Eq}) where {Eq} = _body_cons_state(phys)
