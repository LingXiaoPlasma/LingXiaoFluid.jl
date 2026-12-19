# Dynamic Adaptive Mesh Refinement (AMR) tagging and regridding for LingXiaoFluid.jl

"""
    regrid!(solver::FluidSolver{Eq}, time::Float64)

Perform dynamic AMR regridding using `AMReX.on_error_est!` + `AMReX.regrid_levels!`:
1. Registers gradient-based & static-shape error tagging callback on `grid.amr`.
2. Saves old per-level states and geometries.
3. Regrids `AMReX.AmrCore` and rebuilds `cell_status`, `state_new`, `state_old`, `fluxes`, `flux_regs`.
4. Interpolates/copies old state onto the new mesh hierarchy and refreshes ghost cells.
"""
function regrid!(solver::FluidSolver{Eq}, time::Float64) where {Eq}
    AMReX.max_level(solver.grid) <= 0 && return nothing
    @timeit solver.timer "regrid!" begin
        _with_gpu_stream(solver.grid; sync_on_exit = false) do
            old_nlev = n_levels(solver.grid)
            old_states = copy(solver.state_new)
            old_geoms = [AMReX.geometry(solver.grid, l) for l in 0:(old_nlev - 1)]
            old_rrs = [AMReX.ref_ratio_tuple(solver.grid, l) for l in 0:(max(0, old_nlev - 2))]
            use_ct = solver.solver_cfg.use_ct
            old_face_B = use_ct ? copy(solver.face_B) : NTuple{3, AMReX.JlMultiFabAllocated}[]
            if use_ct
                for l in 0:(old_nlev - 1)
                    fill_face_B_ghosts_ct!(old_face_B[l + 1], solver.grid, l)
                end
            end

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

            used_gpu_masks = false
            if grid.is_gpu
                masks = _gpu_amr_build_tag_masks!(solver, old_states, old_nlev)
                AMReX.on_error_est!(nothing, grid.amr)
                AMReX.clear_tag_masks!(grid.amr)
                for l in 0:(min(old_nlev, AMReX.max_level(grid)) - 1)
                    AMReX.set_tag_mask!(grid.amr, Int32(l), masks[l + 1])
                end
                used_gpu_masks = true
            else
                # Set error tagging callback via AMReX.on_error_est!
                AMReX.on_error_est!(grid.amr) do lev_i32, tags, _t
                    lev = Int(lev_i32)
                    plo = AMReX.prob_lo(grid, lev)
                    dx = AMReX.cell_size(grid, lev)
                    active = grid.active_dirs

                    # Tag static shapes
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

                    # Physics error taggers (multi-var relative gradient, |∇×B|, Löhner curvature)
                    do_grad = (thresh > 0.0)
                    if lev < old_nlev && (do_grad || has_curl_b_tag || has_lohner_tag)
                        umf = old_states[lev + 1]
                        inv_2dx = active[1] ? 0.5 / dx[1] : 0.0
                        inv_2dy = active[2] ? 0.5 / dx[2] : 0.0
                        inv_2dz = active[3] ? 0.5 / dx[3] : 0.0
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
                                    dBz_dy = active[2] ? (uarr[i, j + 1, k, bz_i] - uarr[i, j - 1, k, bz_i]) * inv_2dy : 0.0
                                    dBy_dz = active[3] ? (uarr[i, j, k + 1, by_i] - uarr[i, j, k - 1, by_i]) * inv_2dz : 0.0
                                    dBx_dz = active[3] ? (uarr[i, j, k + 1, bx_i] - uarr[i, j, k - 1, bx_i]) * inv_2dz : 0.0
                                    dBz_dx = active[1] ? (uarr[i + 1, j, k, bz_i] - uarr[i - 1, j, k, bz_i]) * inv_2dx : 0.0
                                    dBy_dx = active[1] ? (uarr[i + 1, j, k, by_i] - uarr[i - 1, j, k, by_i]) * inv_2dx : 0.0
                                    dBx_dy = active[2] ? (uarr[i, j + 1, k, bx_i] - uarr[i, j - 1, k, bx_i]) * inv_2dy : 0.0
                                    jmag = hypot(dBz_dy - dBy_dz, dBx_dz - dBz_dx, dBy_dx - dBx_dy)
                                    jmag >= curl_b_thresh && (tagged = true)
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
                end
            end

            AMReX.regrid_levels!(grid.amr, 0, time)
            used_gpu_masks && AMReX.clear_tag_masks!(grid.amr)
            _gpu_invalidate_cache!(solver)
            invalidate_scratch_pool!(solver.scratch_pool)
            rebuild_status_masks!(grid)

            new_nlev = n_levels(grid)
            nv = nvar(Eq)
            nfc = nface_comp(solver.phys)
            ng = grid.config.n_ghost

            new_state = Vector{AMReX.JlMultiFabAllocated}(undef, new_nlev)
            new_old = Vector{AMReX.JlMultiFabAllocated}(undef, new_nlev)
            new_fluxes = Vector{NTuple{3, AMReX.JlMultiFabAllocated}}(undef, new_nlev)
            new_regs = AMReX.JlYAFluxRegisterAllocated[]
            new_face_B = NTuple{3, AMReX.JlMultiFabAllocated}[]
            new_face_B_old = NTuple{3, AMReX.JlMultiFabAllocated}[]
            new_edge_E = NTuple{3, AMReX.JlMultiFabAllocated}[]
            new_edge_regs = AMReX.JlEdgeFluxRegisterAllocated[]
            ng_flux = use_ct ? 1 : 0

            for lev in 0:(new_nlev - 1)
                new_state[lev + 1] = allocate_cell_mf(grid, lev, nv, ng)
                new_old[lev + 1] = allocate_cell_mf(grid, lev, nv, ng)
                new_fluxes[lev + 1] = (
                    allocate_face_mf(grid, lev, 1, nfc, ng_flux),
                    allocate_face_mf(grid, lev, 2, nfc, ng_flux),
                    allocate_face_mf(grid, lev, 3, nfc, ng_flux),
                )
                if use_ct
                    push!(
                        new_face_B, (
                            allocate_face_mf(grid, lev, 1, 1, 1),
                            allocate_face_mf(grid, lev, 2, 1, 1),
                            allocate_face_mf(grid, lev, 3, 1, 1),
                        )
                    )
                    push!(
                        new_face_B_old, (
                            allocate_face_mf(grid, lev, 1, 1, 1),
                            allocate_face_mf(grid, lev, 2, 1, 1),
                            allocate_face_mf(grid, lev, 3, 1, 1),
                        )
                    )
                    push!(
                        new_edge_E, (
                            allocate_edge_mf(grid, lev, 1, 1, 0),
                            allocate_edge_mf(grid, lev, 2, 1, 0),
                            allocate_edge_mf(grid, lev, 3, 1, 0),
                        )
                    )
                end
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
                    # Newly created finer level: interpolate from coarse level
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

            for lev in 1:(new_nlev - 1)
                push!(new_regs, AMReX.YAFluxRegister(grid.amr, lev, nflux(Eq)))
                if use_ct
                    push!(new_edge_regs, AMReX.EdgeFluxRegister(grid.amr, lev, 1))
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
            fill_ghost_cells!(solver, time)
        end
    end
    return nothing
end
