# Dynamic Adaptive Mesh Refinement (AMR) tagging and regridding for LingXiaoFluid.jl

"""
    snapshot_for_regrid(solver::FluidSolver) -> NamedTuple

Capture pre-regrid level states, geometries, refinement ratios, and (when `use_ct = true`)
ghost-filled face-centered magnetic fields on `solver`.
"""
function snapshot_for_regrid(solver::FluidSolver)
    old_nlev = n_levels(solver.grid)
    old_states = copy(solver.state_new)
    old_states_old = copy(solver.state_old)
    old_geoms = [AMReX.geometry(solver.grid, l) for l in 0:(old_nlev - 1)]
    old_rrs = [AMReX.ref_ratio_tuple(solver.grid, l) for l in 0:(max(0, old_nlev - 2))]
    use_ct = solver.solver_cfg.use_ct
    old_face_B = use_ct ? copy(solver.face_B) : NTuple{3, AMReX.JlMultiFabAllocated}[]
    old_face_B_old = use_ct ? copy(solver.face_B_old) : NTuple{3, AMReX.JlMultiFabAllocated}[]
    if use_ct
        for l in 0:(old_nlev - 1)
            fill_face_B_ghosts_ct!(old_face_B[l + 1], solver.grid, l)
        end
    end
    return (
        old_nlev = old_nlev,
        old_states = old_states,
        old_states_old = old_states_old,
        old_geoms = old_geoms,
        old_rrs = old_rrs,
        old_face_B = old_face_B,
        old_face_B_old = old_face_B_old,
        use_ct = use_ct,
    )
end

"""
    LingXiaoBase.reallocate_fields!(solver::FluidSolver{Eq}) -> solver

Invalidate cached GPU descriptors and scratch pools, rebuild `solver.grid` status masks,
and reallocate all per-level MultiFabs (state, fluxes, flux registers, CT face/edge arrays,
and BDF2 history) to match the current `AMReX.AmrCore` hierarchy.
"""
function LingXiaoBase.reallocate_fields!(solver::FluidSolver{Eq}) where {Eq}
    grid = solver.grid
    _gpu_invalidate_cache!(solver)
    invalidate_scratch_pool!(solver.scratch_pool)
    rebuild_status_masks!(grid)
    use_ct = solver.solver_cfg.use_ct
    new_state, new_old, new_fluxes, new_regs,
        new_face_B, new_face_B_old, new_edge_E, new_edge_regs =
        _allocate_level_hierarchy(grid, Eq, solver.phys, use_ct)
    solver.state_new = new_state
    solver.state_old = new_old
    solver.fluxes = new_fluxes
    solver.flux_regs = new_regs
    solver.face_B = new_face_B
    solver.face_B_old = new_face_B_old
    solver.edge_E = new_edge_E
    solver.edge_flux_regs = new_edge_regs
    if !isempty(solver.state_prev)
        empty!(solver.state_prev)
    end
    solver.dt_prev = 0.0
    if solver.ionosphere !== nothing && hasproperty(solver.ionosphere, :bc_cache_valid)
        fill!(solver.ionosphere.bc_cache_valid, false)
    end
    nlev = n_levels(grid)
    resize!(solver.time_new, nlev)
    resize!(solver.time_old, nlev)
    fill!(solver.time_new, solver.time)
    fill!(solver.time_old, solver.time)
    return solver
end

"""
    reallocate_and_restore_after_regrid!(solver::FluidSolver, snap, time::Float64; migrate_only = false)

Reallocate `solver` MultiFabs to match the new `AMReX.AmrCore` hierarchy and restore cell
state and CT `face_B` from `snap`. When `migrate_only = true`, uses `AMReX.parallel_copy!`
on every level (ideal for `set_dmap!` load-balance migrations preserving exact `state_old` and
`face_B_old` as well as `state_new` and `face_B`).
"""
function reallocate_and_restore_after_regrid!(
        solver::FluidSolver{Eq},
        snap,
        time::Float64;
        migrate_only::Bool = false,
    ) where {Eq}
    grid = solver.grid
    old_nlev = snap.old_nlev
    old_states = snap.old_states
    old_states_old = snap.old_states_old
    old_geoms = snap.old_geoms
    old_rrs = snap.old_rrs
    old_face_B = snap.old_face_B
    old_face_B_old = snap.old_face_B_old
    use_ct = snap.use_ct

    _gpu_invalidate_cache!(solver)
    invalidate_scratch_pool!(solver.scratch_pool)
    rebuild_status_masks!(grid)

    new_nlev = n_levels(grid)
    nv = nvar(Eq)
    new_state, new_old, new_fluxes, new_regs,
        new_face_B, new_face_B_old, new_edge_E, new_edge_regs =
        _allocate_level_hierarchy(grid, Eq, solver.phys, use_ct)

    if migrate_only
        for lev in 0:(new_nlev - 1)
            new_geom = AMReX.geometry(grid, lev)
            AMReX.parallel_copy!(new_state[lev + 1], old_states[lev + 1], new_geom; snghost = 0, dnghost = 0)
            AMReX.parallel_copy!(new_old[lev + 1], old_states_old[lev + 1], new_geom; snghost = 0, dnghost = 0)
            if use_ct
                for d in 1:3
                    AMReX.parallel_copy!(new_face_B[lev + 1][d], old_face_B[lev + 1][d], new_geom; snghost = 0, dnghost = 0)
                    AMReX.parallel_copy!(new_face_B_old[lev + 1][d], old_face_B_old[lev + 1][d], new_geom; snghost = 0, dnghost = 0)
                end
            end
        end
    else
        for lev in 0:(new_nlev - 1)
            new_geom = AMReX.geometry(grid, lev)
            if lev == 0
                AMReX.parallel_copy_from!(new_state[1], old_states[1], 0, 0, nv, 0, 0, new_geom)
                if use_ct
                    for d in 1:3
                        AMReX.parallel_copy_from!(new_face_B[1][d], old_face_B[1][d], 0, 0, 1, 0, 0, new_geom)
                    end
                end
            elseif lev < old_nlev
                AMReX.fill_patch_two_levels!(
                    new_state[lev + 1], time,
                    old_states[lev], old_states[lev + 1],
                    0, 0, nv,
                    old_geoms[lev], new_geom,
                    old_rrs[lev], solver.amr_cfg.interp_type,
                )
                if use_ct
                    fill_patch_ct_face_B!(
                        new_face_B[lev + 1], time,
                        old_face_B[lev], old_face_B[lev + 1],
                        old_rrs[lev], old_geoms[lev], new_geom,
                    )
                end
            else
                rr = AMReX.ref_ratio_tuple(grid, lev - 1)
                AMReX.interp_from_coarse_to_fine!(
                    new_state[lev], new_state[lev + 1],
                    0, nv, rr,
                    AMReX.geometry(grid, lev - 1), new_geom,
                    solver.amr_cfg.interp_type,
                )
                if use_ct
                    fill_face_B_ghosts_ct!(new_face_B[lev], grid, lev - 1)
                    prolongate_ct_face_B!(
                        new_face_B[lev], new_face_B[lev + 1],
                        rr, AMReX.geometry(grid, lev - 1), new_geom,
                    )
                end
            end
            AMReX.copy_from!(new_old[lev + 1], new_state[lev + 1], 0, 0, nv, 0)
        end
    end

    solver.state_new = new_state
    solver.state_old = new_old
    solver.fluxes = new_fluxes
    solver.flux_regs = new_regs
    solver.face_B = new_face_B
    solver.face_B_old = new_face_B_old
    solver.edge_E = new_edge_E
    solver.edge_flux_regs = new_edge_regs
    if !isempty(solver.state_prev)
        empty!(solver.state_prev)
    end
    solver.dt_prev = 0.0
    if solver.ionosphere !== nothing && hasproperty(solver.ionosphere, :bc_cache_valid)
        fill!(solver.ionosphere.bc_cache_valid, false)
    end
    resize!(solver.time_new, new_nlev)
    resize!(solver.time_old, new_nlev)
    fill!(solver.time_new, time)
    fill!(solver.time_old, time)

    if !migrate_only
        average_down!(solver)
        if use_ct
            for lev in (new_nlev - 1):-1:1
                rr = AMReX.ref_ratio_tuple(grid, lev - 1)
                cgeom = AMReX.geometry(grid, lev - 1)
                AMReX.average_down_faces!(solver.face_B[lev + 1], solver.face_B[lev], rr, cgeom)
            end
            for lev in 0:(new_nlev - 1)
                fill_face_B_ghosts_ct!(solver.face_B[lev + 1], grid, lev)
                for d in 1:3
                    AMReX.copy_from!(solver.face_B_old[lev + 1][d], solver.face_B[lev + 1][d], 0, 0, 1, 0)
                end
                sync_cell_B_from_face_B_level!(solver, lev)
                AMReX.copy_from!(solver.state_old[lev + 1], solver.state_new[lev + 1], 0, 0, nv, 0)
            end
        end
    elseif use_ct
        for lev in 0:(new_nlev - 1)
            fill_face_B_ghosts_ct!(solver.face_B[lev + 1], grid, lev)
            fill_face_B_ghosts_ct!(solver.face_B_old[lev + 1], grid, lev)
        end
    end
    fill_ghost_cells!(solver, time)
    return solver
end

function fill_regrid_tags_cpu!(
        solver::FluidSolver{Eq},
        old_states::Vector{AMReX.JlMultiFabAllocated},
        old_nlev::Int,
        lev::Int,
        tags,
    ) where {Eq}
    nv_eq = nvar(Eq)
    gvar = clamp(solver.amr_cfg.grad_var, 1, nv_eq)
    gvars_vec = isempty(solver.amr_cfg.grad_vars) ? Int[gvar] : Int[clamp(v, 1, nv_eq) for v in solver.amr_cfg.grad_vars]
    thresh = solver.amr_cfg.grad_threshold
    curl_b_thresh = solver.amr_cfg.curl_b_threshold
    has_curl_b_tag = use_b(Eq) && curl_b_thresh > 0.0
    lohner_vars_vec = Int[clamp(v, 1, nv_eq) for v in solver.amr_cfg.lohner_vars]
    lohner_thresh = solver.amr_cfg.lohner_threshold
    lohner_eps = solver.amr_cfg.lohner_eps
    has_lohner_tag = !isempty(lohner_vars_vec) && lohner_thresh > 0.0
    tag_fn = solver.amr_cfg.tag_fn
    shapes = solver.amr_cfg.refine_shapes
    grid = solver.grid
    plo = AMReX.prob_lo(grid, lev)
    dx = AMReX.cell_size(grid, lev)
    active = grid.active_dirs

    if !isempty(shapes)
        AMReX.each_fab(tags) do _, vbx, tarr
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                xc, yc, zc = cell_center(plo, dx, i, j, k)
                for s in shapes
                    if contains_point(s, xc, yc, zc)
                        tarr[i, j, k, 1] = Int8(AMReX.TagSet)
                        break
                    end
                end
            end
        end
    end

    do_grad = (thresh > 0.0)
    if lev < old_nlev && (do_grad || has_curl_b_tag || has_lohner_tag)
        umf = old_states[lev + 1]
        inv_dx = AMReX.inv_cell_size(grid, lev)
        bx_i = use_b(Eq) ? iBx(Eq) : 1
        by_i = use_b(Eq) ? iBy(Eq) : 1
        bz_i = use_b(Eq) ? iBz(Eq) : 1
        AMReX.each_fab(umf) do mfi, vbx, uarr
            rx, ry, rz = AMReX.bounds(vbx)
            tarr = AMReX.tag_array4(tags, mfi)
            @inbounds for k in rz, j in ry, i in rx
                tagged = false
                if do_grad
                    for gv in gvars_vec
                        v0 = uarr[i, j, k, gv]
                        denom = max(abs(v0), 1.0e-12)
                        gmax = 0.0
                        active[1] && (gmax = max(gmax, abs(uarr[i + 1, j, k, gv] - uarr[i - 1, j, k, gv]) / (2.0 * denom)))
                        active[2] && (gmax = max(gmax, abs(uarr[i, j + 1, k, gv] - uarr[i, j - 1, k, gv]) / (2.0 * denom)))
                        active[3] && (gmax = max(gmax, abs(uarr[i, j, k + 1, gv] - uarr[i, j, k - 1, gv]) / (2.0 * denom)))
                        if gmax >= thresh
                            tagged = true
                            break
                        end
                    end
                end
                if !tagged && has_curl_b_tag
                    jx, jy, jz = _centered_curl_b(uarr, i, j, k, bx_i, by_i, bz_i, inv_dx, active)
                    hypot(jx, jy, jz) >= curl_b_thresh && (tagged = true)
                end
                if !tagged && has_lohner_tag
                    for lv in lohner_vars_vec
                        uc = uarr[i, j, k, lv]
                        num2 = 0.0; den2 = 0.0
                        if active[1]
                            up = uarr[i + 1, j, k, lv]; um = uarr[i - 1, j, k, lv]
                            num2 += (up - 2.0 * uc + um)^2
                            den2 += (abs(up - uc) + abs(uc - um) + lohner_eps * (abs(up) + 2.0 * abs(uc) + abs(um)))^2
                        end
                        if active[2]
                            up = uarr[i, j + 1, k, lv]; um = uarr[i, j - 1, k, lv]
                            num2 += (up - 2.0 * uc + um)^2
                            den2 += (abs(up - uc) + abs(uc - um) + lohner_eps * (abs(up) + 2.0 * abs(uc) + abs(um)))^2
                        end
                        if active[3]
                            up = uarr[i, j, k + 1, lv]; um = uarr[i, j, k - 1, lv]
                            num2 += (up - 2.0 * uc + um)^2
                            den2 += (abs(up - uc) + abs(uc - um) + lohner_eps * (abs(up) + 2.0 * abs(uc) + abs(um)))^2
                        end
                        chi = den2 > 1.0e-30 ? sqrt(num2 / den2) : 0.0
                        if chi >= lohner_thresh
                            tagged = true
                            break
                        end
                    end
                end
                tagged && (tarr[i, j, k, 1] = Int8(AMReX.TagSet))
            end
        end
    end
    if lev < old_nlev && tag_fn !== nothing
        tag_fn(lev, tags, old_states[lev + 1], grid)
    end
    return nothing
end

"""
    regrid!(solver::FluidSolver{Eq}, time::Float64)

Perform dynamic AMR regridding using `AMReX.on_error_est!` + `AMReX.regrid_levels!`:
1. Captures pre-regrid snapshot via [`snapshot_for_regrid`](@ref).
2. Registers gradient-based & static-shape error tagging callback on `grid.amr`.
3. Regrids `AMReX.AmrCore` and restores state via [`reallocate_and_restore_after_regrid!`](@ref).
"""
function regrid!(solver::FluidSolver{Eq}, time::Float64) where {Eq}
    AMReX.max_level(solver.grid) <= 0 && return nothing
    @timeit solver.timer "regrid!" begin
        with_amrex_stream(solver.grid; sync_on_exit = false) do
            snap = snapshot_for_regrid(solver)
            grid = solver.grid
            used_gpu_masks = false
            if grid.is_gpu
                masks = _gpu_amr_build_tag_masks!(solver, snap.old_states, snap.old_nlev)
                AMReX.on_error_est!(nothing, grid.amr)
                AMReX.clear_tag_masks!(grid.amr)
                for l in 0:(min(snap.old_nlev, AMReX.max_level(grid)) - 1)
                    AMReX.set_tag_mask!(grid.amr, Int32(l), masks[l + 1])
                end
                used_gpu_masks = true
            else
                AMReX.on_error_est!(grid.amr) do lev_i32, tags, _t
                    fill_regrid_tags_cpu!(solver, snap.old_states, snap.old_nlev, Int(lev_i32), tags)
                end
            end

            try
                AMReX.regrid_levels!(grid.amr, 0, time)
            finally
                used_gpu_masks && AMReX.clear_tag_masks!(grid.amr)
                AMReX.on_error_est!(nothing, grid.amr)
            end
            reallocate_and_restore_after_regrid!(solver, snap, time; migrate_only = false)
        end
    end
    return nothing
end
