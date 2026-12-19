module LingXiaoFluidIonosphereExt

using AMReX: AMReX
using IonosphereElectrodynamics: AbstractIonosphereFieldModel, DipoleFieldModel, IonosphereSolver,
    eval_B0, eval_ionosphere_u_exb, ionosphere_field_view, map_fac_sample_point, solve_ionosphere!
using LingXiaoBase: Bit
using LingXiaoFluid: LingXiaoFluid, AbstractPhysics, FluidGrid, FluidIonosphereCoupler,
    FluidSolver, _TileEntry, _body_b_bounds, _body_prim_state, _each_fab, _is_gpu_mf,
    _set_body_velocity_state, _trilin_curl_b1, _trilin_scalar, cell_center, eval_b0, has_b0,
    iBx, iBy, iBz, n_levels, nvar, use_b
using StaticArrays: SVector

const LF = LingXiaoFluid

function LF.FluidIonosphereCoupler(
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

    return FluidIonosphereCoupler{FT, typeof(field_model), IonosphereSolver{FT}}(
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
        -2,
        -Inf,
        falses(0),
        Vector{Tuple{Int, Int, Int, SVector{3, Float64}}}[],
    )
end

function LF.extract_fac!(coupler::FluidIonosphereCoupler{FT}, solver::FluidSolver{Eq}) where {FT, Eq}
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

function LF.update_ionosphere!(
        coupler::FluidIonosphereCoupler, solver::FluidSolver; force::Bool = false,
    )::Bool
    coupler.active || return false
    due_step = coupler.last_solve_step < 0 || (solver.step - coupler.last_solve_step) >= coupler.cadence_steps
    due_dt = coupler.cadence_dt <= 0.0 || (solver.time - coupler.last_solve_time) >= coupler.cadence_dt - 1.0e-15
    (force || (due_step && due_dt)) || return false

    LF.extract_fac!(coupler, solver)
    ok = solve_ionosphere!(coupler.solver, coupler.jr_buf)
    coupler.last_solve_step = solver.step
    coupler.last_solve_time = solver.time
    fill!(coupler.bc_cache_valid, false)
    return ok
end

@inline function _ensure_iono_bc_cache!(
        coupler::FluidIonosphereCoupler,
        cs_host,
        grid::FluidGrid,
        lev::Int,
        phys::AbstractPhysics,
    )
    nlev = n_levels(grid)
    l = lev + 1
    if length(coupler.bc_cache_valid) != nlev
        coupler.bc_cache_valid = falses(nlev)
        resize!(coupler.bc_cache_vel, nlev)
        for idx in 1:nlev
            coupler.bc_cache_vel[idx] = Tuple{Int, Int, Int, SVector{3, Float64}}[]
        end
    end
    if coupler.bc_cache_step != coupler.last_solve_step || coupler.bc_cache_time != coupler.last_solve_time
        fill!(coupler.bc_cache_valid, false)
        coupler.bc_cache_step = coupler.last_solve_step
        coupler.bc_cache_time = coupler.last_solve_time
    end
    coupler.bc_cache_valid[l] && return coupler.bc_cache_vel[l]

    plo = AMReX.prob_lo(grid, lev)
    dx = AMReX.cell_size(grid, lev)
    iview = ionosphere_field_view(coupler.solver)
    fm = coupler.field_model
    has_b = has_b0(phys)
    u_scl = coupler.u_scale
    u_max = coupler.u_max
    cache = coupler.bc_cache_vel[l]
    empty!(cache)
    AMReX.each_fab(cs_host; tiling = false) do _, _, sarr
        ax, ay, az = axes(sarr, 1), axes(sarr, 2), axes(sarr, 3)
        @inbounds for k in az, j in ay, i in ax
            if Bit.is_body(sarr[i, j, k, 1])
                xc, yc, zc = cell_center(plo, dx, i, j, k)
                pos = SVector{3, Float64}(xc, yc, zc)
                b0 = has_b ? SVector{3, Float64}(eval_b0(phys, xc, yc, zc)) : eval_B0(fm, pos)
                u_exb = eval_ionosphere_u_exb(iview, pos, b0; u_max = u_max, field_model = fm)
                u_code = SVector{3, Float64}(u_scl * u_exb[1], u_scl * u_exb[2], u_scl * u_exb[3])
                push!(cache, (i, j, k, u_code))
            end
        end
    end
    coupler.bc_cache_valid[l] = true
    return cache
end

@inline function _write_body_state_skip_b!(
        arr, i::Int, j::Int, k::Int, u_cons::SVector{NV, Float64},
        fix_b::Bool, iblo::Int, ibhi::Int,
    ) where {NV}
    @inbounds for n in 1:NV
        if !fix_b && iblo <= n <= ibhi
            continue
        end
        arr[i, j, k, n] = u_cons[n]
    end
    return nothing
end

function LF.apply_ionosphere_body_bc!(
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
    body_w = _body_prim_state(phys)
    fix_b = grid.config.body_fix_b
    iblo, ibhi = _body_b_bounds(Eq)

    if grid.is_gpu
        mf_h = AMReX.pinned_multifab(mf)
        cs_h = AMReX.pinned_imultifab(cs)
        AMReX.copy_mf_to_host!(mf_h, mf; nghost = -1)
        AMReX.copy_mf_to_host!(cs_h, cs; nghost = -1)
        cache = _ensure_iono_bc_cache!(coupler, cs_h, grid, lev, phys)
        isempty(cache) && return nothing
        AMReX.each_fab(mf_h; tiling = false) do _, _, arr
            ax, ay, az = axes(arr, 1), axes(arr, 2), axes(arr, 3)
            @inbounds for (i, j, k, u_code) in cache
                if (i in ax) && (j in ay) && (k in az)
                    u_cons = _set_body_velocity_state(phys, body_w, u_code)
                    _write_body_state_skip_b!(arr, i, j, k, u_cons, fix_b, iblo, ibhi)
                end
            end
        end
        AMReX.copy_mf_to_device!(mf, mf_h; nghost = -1)
        return nothing
    end

    cache = _ensure_iono_bc_cache!(coupler, cs, grid, lev, phys)
    isempty(cache) && return nothing
    _each_fab(mf, use_threading, tile_buf; allow_tiling = false) do _, _, arr
        ax, ay, az = axes(arr, 1), axes(arr, 2), axes(arr, 3)
        @inbounds for (i, j, k, u_code) in cache
            if (i in ax) && (j in ay) && (k in az)
                u_cons = _set_body_velocity_state(phys, body_w, u_code)
                _write_body_state_skip_b!(arr, i, j, k, u_cons, fix_b, iblo, ibhi)
            end
        end
    end
    return nothing
end

end # module LingXiaoFluidIonosphereExt
