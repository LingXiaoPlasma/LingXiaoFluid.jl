# Constrained Transport (CT) for staggered divergence-free magnetic fields (div B = 0)
# Uses Tóth (2000) / Balsara-Spicer flux-CT edge electric fields, AMReX EdgeFluxRegister,
# and AMReX FaceDivFree prolongation across AMR levels.

"""
    fill_face_B_ghosts_ct!(face_B, grid::FluidGrid, lev::Int)

Exchange periodic/interior ghost faces of staggered `face_B` via `AMReX.fill_boundary!`
and extrapolate physical non-periodic outer domain boundaries (0th-order clamp).
"""
function fill_face_B_ghosts_ct!(
        face_B::NTuple{3, AMReX.JlMultiFab}, grid::FluidGrid, lev::Int,
    )
    if grid.is_gpu
        return _gpu_fill_face_B_ghosts_ct!(face_B, grid, lev)
    end
    geom = AMReX.geometry(grid, lev)
    dlo = grid.domain_lo[lev + 1]
    dhi = grid.domain_hi[lev + 1]
    p1, p2, p3 = grid.config.is_periodic

    for d in 1:3
        mf = face_B[d]
        AMReX.fill_boundary!(mf, geom)
        if !(p1 && p2 && p3)
            lo1 = p1 ? typemin(Int) : dlo[1]
            hi1 = p1 ? typemax(Int) : (dhi[1] + (d == 1 ? 1 : 0))
            lo2 = p2 ? typemin(Int) : dlo[2]
            hi2 = p2 ? typemax(Int) : (dhi[2] + (d == 2 ? 1 : 0))
            lo3 = p3 ? typemin(Int) : dlo[3]
            hi3 = p3 ? typemax(Int) : (dhi[3] + (d == 3 ? 1 : 0))
            AMReX.each_fab(mf; tiling = false) do _, vbx, arr
                rx, ry, rz = AMReX.bounds(vbx)
                r1a, r1b = first(rx), last(rx)
                r2a, r2b = first(ry), last(ry)
                r3a, r3b = first(rz), last(rz)
                @inbounds for k in (r3a - 1):(r3b + 1), j in (r2a - 1):(r2b + 1), i in (r1a - 1):(r1b + 1)
                    (i in rx && j in ry && k in rz) && continue
                    if i < lo1 || i > hi1 || j < lo2 || j > hi2 || k < lo3 || k > hi3
                        arr[i, j, k, 1] = arr[clamp(i, r1a, r1b), clamp(j, r2a, r2b), clamp(k, r3a, r3b), 1]
                    end
                end
            end
        end
    end
    return nothing
end

function init_ct_face_B_from_ic!(
        solver::FluidSolver{Eq}, lev::Int, ic_fn, plo::NTuple{3, Float64}, dx::NTuple{3, Float64},
    ) where {Eq}
    fb = solver.face_B[lev + 1]
    ibx = iBx(Eq)
    iby = iBy(Eq)
    ibz = iBz(Eq)

    targets = solver.grid.is_gpu ? (
            AMReX.pinned_multifab(fb[1]),
            AMReX.pinned_multifab(fb[2]),
            AMReX.pinned_multifab(fb[3]),
        ) : fb

    AMReX.each_fab(targets[1]; tiling = false) do _, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            xf = plo[1] + i * dx[1]
            yc = plo[2] + (j + 0.5) * dx[2]
            zc = plo[3] + (k + 0.5) * dx[3]
            arr[i, j, k, 1] = Float64(ic_fn(xf, yc, zc)[ibx])
        end
    end
    AMReX.each_fab(targets[2]; tiling = false) do _, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            xc = plo[1] + (i + 0.5) * dx[1]
            yf = plo[2] + j * dx[2]
            zc = plo[3] + (k + 0.5) * dx[3]
            arr[i, j, k, 1] = Float64(ic_fn(xc, yf, zc)[iby])
        end
    end
    AMReX.each_fab(targets[3]; tiling = false) do _, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            xc = plo[1] + (i + 0.5) * dx[1]
            yc = plo[2] + (j + 0.5) * dx[2]
            zf = plo[3] + k * dx[3]
            arr[i, j, k, 1] = Float64(ic_fn(xc, yc, zf)[ibz])
        end
    end
    if solver.grid.is_gpu
        for d in 1:3
            AMReX.copy_mf_to_device!(fb[d], targets[d]; nghost = 0)
        end
    end
    return nothing
end

function finalize_ct_init!(solver::FluidSolver{Eq}) where {Eq}
    nlev = n_levels(solver.grid)
    nv = nvar(Eq)
    for lev in (nlev - 1):-1:1
        rr = AMReX.ref_ratio_tuple(solver.grid, lev - 1)
        cgeom = AMReX.geometry(solver.grid, lev - 1)
        AMReX.average_down_faces!(solver.face_B[lev + 1], solver.face_B[lev], rr, cgeom)
    end
    for lev in 0:(nlev - 1)
        fill_face_B_ghosts_ct!(solver.face_B[lev + 1], solver.grid, lev)
        for d in 1:3
            AMReX.copy_from!(solver.face_B_old[lev + 1][d], solver.face_B[lev + 1][d], 0, 0, 1, 0)
        end
        sync_cell_B_from_face_B_level!(solver, lev)
        AMReX.copy_from!(solver.state_old[lev + 1], solver.state_new[lev + 1], 0, 0, nv, 0)
    end
    return nothing
end

"""
    init_ct_from_potential!(solver::FluidSolver, A_fn)

Initialize staggered `face_B = ∇ × A` on all AMR levels from vector potential
`A_fn(x, y, z) -> (Ax, Ay, Az)`, then average down, sync cell-centered `B`,
refill ghost cells, and recompute `dt`. Guarantees discrete `div B == 0` to machine precision.
"""
function init_ct_from_potential!(solver::FluidSolver{Eq}, A_fn) where {Eq}
    solver.solver_cfg.use_ct || throw(ArgumentError("init_ct_from_potential! requires SolverConfig(use_ct=true)"))
    nlev = n_levels(solver.grid)
    ax1, ax2, ax3 = solver.grid.active_dirs

    for lev in 0:(nlev - 1)
        plo = AMReX.prob_lo(solver.grid, lev)
        dx = AMReX.cell_size(solver.grid, lev)
        inv_dx = (1.0 / dx[1], 1.0 / dx[2], 1.0 / dx[3])
        fb = solver.face_B[lev + 1]
        targets = solver.grid.is_gpu ? (
                AMReX.pinned_multifab(fb[1]),
                AMReX.pinned_multifab(fb[2]),
                AMReX.pinned_multifab(fb[3]),
            ) : fb

        AMReX.each_fab(targets[1]; tiling = false) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                xf = plo[1] + i * dx[1]
                y0 = plo[2] + j * dx[2]; y1 = y0 + dx[2]; yc = y0 + 0.5 * dx[2]
                z0 = plo[3] + k * dx[3]; z1 = z0 + dx[3]; zc = z0 + 0.5 * dx[3]
                dAz_dy = ax2 ? (A_fn(xf, y1, zc)[3] - A_fn(xf, y0, zc)[3]) * inv_dx[2] : 0.0
                dAy_dz = ax3 ? (A_fn(xf, yc, z1)[2] - A_fn(xf, yc, z0)[2]) * inv_dx[3] : 0.0
                arr[i, j, k, 1] = dAz_dy - dAy_dz
            end
        end
        AMReX.each_fab(targets[2]; tiling = false) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                x0 = plo[1] + i * dx[1]; x1 = x0 + dx[1]; xc = x0 + 0.5 * dx[1]
                yf = plo[2] + j * dx[2]
                z0 = plo[3] + k * dx[3]; z1 = z0 + dx[3]; zc = z0 + 0.5 * dx[3]
                dAx_dz = ax3 ? (A_fn(xc, yf, z1)[1] - A_fn(xc, yf, z0)[1]) * inv_dx[3] : 0.0
                dAz_dx = ax1 ? (A_fn(x1, yf, zc)[3] - A_fn(x0, yf, zc)[3]) * inv_dx[1] : 0.0
                arr[i, j, k, 1] = dAx_dz - dAz_dx
            end
        end
        AMReX.each_fab(targets[3]; tiling = false) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                x0 = plo[1] + i * dx[1]; x1 = x0 + dx[1]; xc = x0 + 0.5 * dx[1]
                y0 = plo[2] + j * dx[2]; y1 = y0 + dx[2]; yc = y0 + 0.5 * dx[2]
                zf = plo[3] + k * dx[3]
                dAy_dx = ax1 ? (A_fn(x1, yc, zf)[2] - A_fn(x0, yc, zf)[2]) * inv_dx[1] : 0.0
                dAx_dy = ax2 ? (A_fn(xc, y1, zf)[1] - A_fn(xc, y0, zf)[1]) * inv_dx[2] : 0.0
                arr[i, j, k, 1] = dAy_dx - dAx_dy
            end
        end
        if solver.grid.is_gpu
            for d in 1:3
                AMReX.copy_mf_to_device!(fb[d], targets[d]; nghost = 0)
            end
        end
    end

    finalize_ct_init!(solver)
    average_down!(solver)
    fill_ghost_cells!(solver, solver.time)
    solver.dt = compute_dt(solver)
    return solver
end

"""
    compute_ct_divb(solver::FluidSolver, lev::Int) -> Float64

Return global max `|∇_h · B|` from staggered `face_B` on AMR level `lev`.
"""
function compute_ct_divb(solver::FluidSolver, lev::Int)::Float64
    solver.solver_cfg.use_ct || throw(ArgumentError("compute_ct_divb requires SolverConfig(use_ct=true)"))
    if solver.grid.is_gpu
        return _gpu_compute_ct_divb(solver, lev)
    end
    dx = AMReX.cell_size(solver.grid, lev)
    ix = solver.grid.active_dirs[1] ? (1.0 / dx[1]) : 0.0
    iy = solver.grid.active_dirs[2] ? (1.0 / dx[2]) : 0.0
    iz = solver.grid.active_dirs[3] ? (1.0 / dx[3]) : 0.0
    bx_mf, by_mf, bz_mf = solver.face_B[lev + 1]

    max_ref = Ref(0.0)
    AMReX.each_fab(solver.state_new[lev + 1]; tiling = false) do mfi, vbx, _
        rx, ry, rz = AMReX.bounds(vbx)
        bx = AMReX.array4(bx_mf, mfi)
        by = AMReX.array4(by_mf, mfi)
        bz = AMReX.array4(bz_mf, mfi)
        mloc = 0.0
        @inbounds for k in rz, j in ry, i in rx
            db = abs(
                (bx[i + 1, j, k, 1] - bx[i, j, k, 1]) * ix +
                    (by[i, j + 1, k, 1] - by[i, j, k, 1]) * iy +
                    (bz[i, j, k + 1, 1] - bz[i, j, k, 1]) * iz
            )
            db > mloc && (mloc = db)
        end
        mloc > max_ref[] && (max_ref[] = mloc)
    end
    return AMReX.parallel_reduce_max_real(max_ref[])
end

"""
    compute_ct_divb_all(solver::FluidSolver) -> Float64

Return global max `|∇_h · B|` across all active AMR levels.
"""
function compute_ct_divb_all(solver::FluidSolver)::Float64
    max_all = 0.0
    for lev in 0:(n_levels(solver.grid) - 1)
        d = compute_ct_divb(solver, lev)
        d > max_all && (max_all = d)
    end
    return max_all
end

"""
    fill_flux_ghosts_ct!(solver::FluidSolver, lev::Int)

Exchange neighboring box/periodic face fluxes on level `lev` (`nghost = 1`) and
extrapolate any remaining coarse-fine or physical-boundary ghost faces (marked `NaN`)
from their nearest valid interior neighbor.
"""
function fill_flux_ghosts_ct!(solver::FluidSolver, lev::Int)
    if solver.grid.is_gpu
        return _gpu_fill_flux_ghosts_ct!(solver, lev)
    end
    geom = AMReX.geometry(solver.grid, lev)
    nfc = nface_comp(solver.phys)
    flxs = solver.fluxes[lev + 1]
    for d in 1:3
        solver.grid.active_dirs[d] || continue
        flx = flxs[d]
        AMReX.fill_boundary!(flx, geom)
        AMReX.each_fab(flx; tiling = false) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            r1a, r1b = first(rx), last(rx)
            r2a, r2b = first(ry), last(ry)
            r3a, r3b = first(rz), last(rz)
            @inbounds for k in (r3a - 1):(r3b + 1), j in (r2a - 1):(r2b + 1), i in (r1a - 1):(r1b + 1)
                (i in rx && j in ry && k in rz) && continue
                if isnan(arr[i, j, k, 1])
                    ic = clamp(i, r1a, r1b)
                    jc = clamp(j, r2a, r2b)
                    kc = clamp(k, r3a, r3b)
                    for c in 1:nfc
                        arr[i, j, k, c] = arr[ic, jc, kc, c]
                    end
                end
            end
        end
    end
    return nothing
end

"""
    compute_ct_edge_E_level!(solver::FluidSolver, lev::Int)

Compute edge-centered electric fields `E = -v × B` via Tóth (2000) / Balsara-Spicer
arithmetic flux-CT averaging from adjacent face fluxes on level `lev`.
"""
function compute_ct_edge_E_level!(solver::FluidSolver{Eq}, lev::Int) where {Eq}
    if solver.grid.is_gpu
        return _gpu_compute_ct_edge_E_level!(solver, lev)
    end
    fx_mf, fy_mf, fz_mf = solver.fluxes[lev + 1]
    ex_mf, ey_mf, ez_mf = solver.edge_E[lev + 1]
    ax1, ax2, ax3 = solver.grid.active_dirs
    ibx = iBx(Eq)
    iby = iBy(Eq)
    ibz = iBz(Eq)

    w_yz = (ax2 && ax3) ? 0.5 : 1.0
    AMReX.each_fab(ex_mf; tiling = false) do mfi, vbx, ex_arr
        rx, ry, rz = AMReX.bounds(vbx)
        fy_arr = AMReX.array4(fy_mf, mfi)
        fz_arr = AMReX.array4(fz_mf, mfi)
        @inbounds for k in rz, j in ry, i in rx
            c2 = ax2 ? -0.5 * (fy_arr[i, j, k - 1, ibz] + fy_arr[i, j, k, ibz]) : 0.0
            c3 = ax3 ? 0.5 * (fz_arr[i, j - 1, k, iby] + fz_arr[i, j, k, iby]) : 0.0
            ex_arr[i, j, k, 1] = w_yz * (c2 + c3)
        end
    end

    w_xz = (ax1 && ax3) ? 0.5 : 1.0
    AMReX.each_fab(ey_mf; tiling = false) do mfi, vbx, ey_arr
        rx, ry, rz = AMReX.bounds(vbx)
        fx_arr = AMReX.array4(fx_mf, mfi)
        fz_arr = AMReX.array4(fz_mf, mfi)
        @inbounds for k in rz, j in ry, i in rx
            c1 = ax1 ? 0.5 * (fx_arr[i, j, k - 1, ibz] + fx_arr[i, j, k, ibz]) : 0.0
            c3 = ax3 ? -0.5 * (fz_arr[i - 1, j, k, ibx] + fz_arr[i, j, k, ibx]) : 0.0
            ey_arr[i, j, k, 1] = w_xz * (c1 + c3)
        end
    end

    w_xy = (ax1 && ax2) ? 0.5 : 1.0
    AMReX.each_fab(ez_mf; tiling = false) do mfi, vbx, ez_arr
        rx, ry, rz = AMReX.bounds(vbx)
        fx_arr = AMReX.array4(fx_mf, mfi)
        fy_arr = AMReX.array4(fy_mf, mfi)
        @inbounds for k in rz, j in ry, i in rx
            c1 = ax1 ? -0.5 * (fx_arr[i, j - 1, k, iby] + fx_arr[i, j, k, iby]) : 0.0
            c2 = ax2 ? 0.5 * (fy_arr[i - 1, j, k, ibx] + fy_arr[i, j, k, ibx]) : 0.0
            ez_arr[i, j, k, 1] = w_xy * (c1 + c2)
        end
    end
    return nothing
end

"""
    update_ct_face_B_level!(solver::FluidSolver, lev::Int, dt_stage::Float64, stage::StageInfo)

Advance staggered `face_B` on level `lev` by Faraday's law `∂B/∂t = -∇ × E`,
matching the exact `StageInfo` RK stage combination weights of `update_cells_level!`.
"""
function update_ct_face_B_level!(
        solver::FluidSolver, lev::Int, dt_stage::Float64, stage::StageInfo,
    )
    if solver.grid.is_gpu
        return _gpu_update_ct_face_B_level!(solver, lev, dt_stage, stage)
    end
    dx = AMReX.cell_size(solver.grid, lev)
    ix = solver.grid.active_dirs[1] ? (1.0 / dx[1]) : 0.0
    iy = solver.grid.active_dirs[2] ? (1.0 / dx[2]) : 0.0
    iz = solver.grid.active_dirs[3] ? (1.0 / dx[3]) : 0.0

    add_old = add_to_old_state(stage)
    blend = !add_old && stage.i_stage > 1
    c1 = blend ? rk_old_weight(stage) : 0.0
    c2 = 1.0 - c1

    bx_mf, by_mf, bz_mf = solver.face_B[lev + 1]
    bx0_mf, by0_mf, bz0_mf = solver.face_B_old[lev + 1]
    ex_mf, ey_mf, ez_mf = solver.edge_E[lev + 1]

    AMReX.each_fab(bx_mf; tiling = false) do mfi, vbx, bx_arr
        rx, ry, rz = AMReX.bounds(vbx)
        bx0_arr = AMReX.array4(bx0_mf, mfi)
        ey_arr = AMReX.array4(ey_mf, mfi)
        ez_arr = AMReX.array4(ez_mf, mfi)
        @inbounds for k in rz, j in ry, i in rx
            curl_ex = (ez_arr[i, j + 1, k, 1] - ez_arr[i, j, k, 1]) * iy -
                (ey_arr[i, j, k + 1, 1] - ey_arr[i, j, k, 1]) * iz
            b0 = bx0_arr[i, j, k, 1]
            bbase = add_old ? b0 : bx_arr[i, j, k, 1]
            btmp = bbase - dt_stage * curl_ex
            bx_arr[i, j, k, 1] = blend ? (c1 * b0 + c2 * btmp) : btmp
        end
    end

    AMReX.each_fab(by_mf; tiling = false) do mfi, vbx, by_arr
        rx, ry, rz = AMReX.bounds(vbx)
        by0_arr = AMReX.array4(by0_mf, mfi)
        ex_arr = AMReX.array4(ex_mf, mfi)
        ez_arr = AMReX.array4(ez_mf, mfi)
        @inbounds for k in rz, j in ry, i in rx
            curl_ey = (ex_arr[i, j, k + 1, 1] - ex_arr[i, j, k, 1]) * iz -
                (ez_arr[i + 1, j, k, 1] - ez_arr[i, j, k, 1]) * ix
            b0 = by0_arr[i, j, k, 1]
            bbase = add_old ? b0 : by_arr[i, j, k, 1]
            btmp = bbase - dt_stage * curl_ey
            by_arr[i, j, k, 1] = blend ? (c1 * b0 + c2 * btmp) : btmp
        end
    end

    AMReX.each_fab(bz_mf; tiling = false) do mfi, vbx, bz_arr
        rx, ry, rz = AMReX.bounds(vbx)
        bz0_arr = AMReX.array4(bz0_mf, mfi)
        ex_arr = AMReX.array4(ex_mf, mfi)
        ey_arr = AMReX.array4(ey_mf, mfi)
        @inbounds for k in rz, j in ry, i in rx
            curl_ez = (ey_arr[i + 1, j, k, 1] - ey_arr[i, j, k, 1]) * ix -
                (ex_arr[i, j + 1, k, 1] - ex_arr[i, j, k, 1]) * iy
            b0 = bz0_arr[i, j, k, 1]
            bbase = add_old ? b0 : bz_arr[i, j, k, 1]
            btmp = bbase - dt_stage * curl_ez
            bz_arr[i, j, k, 1] = blend ? (c1 * b0 + c2 * btmp) : btmp
        end
    end
    return nothing
end

"""
    sync_cell_B_from_face_B_level!(solver::FluidSolver, lev::Int)

Reconstruct cell-centered `Bx, By, Bz` on level `lev` from face averages of `face_B`
without altering thermal pressure `P`.
"""
function sync_cell_B_from_face_B_level!(solver::FluidSolver{Eq}, lev::Int) where {Eq}
    if solver.grid.is_gpu
        return _gpu_sync_cell_B_from_face_B_level!(solver, lev)
    end
    ibx = iBx(Eq)
    iby = iBy(Eq)
    ibz = iBz(Eq)
    bx_mf, by_mf, bz_mf = solver.face_B[lev + 1]
    u_mf = solver.state_new[lev + 1]

    AMReX.each_fab(u_mf; tiling = false) do mfi, vbx, u_arr
        rx, ry, rz = AMReX.bounds(vbx)
        bx_arr = AMReX.array4(bx_mf, mfi)
        by_arr = AMReX.array4(by_mf, mfi)
        bz_arr = AMReX.array4(bz_mf, mfi)
        @inbounds for k in rz, j in ry, i in rx
            u_arr[i, j, k, ibx] = 0.5 * (bx_arr[i, j, k, 1] + bx_arr[i + 1, j, k, 1])
            u_arr[i, j, k, iby] = 0.5 * (by_arr[i, j, k, 1] + by_arr[i, j + 1, k, 1])
            u_arr[i, j, k, ibz] = 0.5 * (bz_arr[i, j, k, 1] + bz_arr[i, j, k + 1, 1])
        end
    end
    return nothing
end

@inline function prolongate_ct_face_B!(
        crse_B::NTuple{3, AMReX.JlMultiFab}, fine_B::NTuple{3, AMReX.JlMultiFab},
        rr::NTuple{3, Integer}, cgeom::AMReX.JlGeometry, fgeom::AMReX.JlGeometry,
    )
    AMReX.interp_from_coarse_to_fine!(
        crse_B, fine_B, 0, 1, rr, cgeom, fgeom, AMReX.FaceDivFree, 1,
    )
    return nothing
end

@inline function fill_patch_ct_face_B!(
        dst_B::NTuple{3, AMReX.JlMultiFab}, time::Real,
        crse_B::NTuple{3, AMReX.JlMultiFab}, fine_B::NTuple{3, AMReX.JlMultiFab},
        rr::NTuple{3, Integer}, cgeom::AMReX.JlGeometry, fgeom::AMReX.JlGeometry,
    )
    AMReX.fill_patch_two_levels!(
        dst_B, time, crse_B, fine_B, 0, 0, 1, cgeom, fgeom, rr, AMReX.FaceDivFree,
    )
    return nothing
end
