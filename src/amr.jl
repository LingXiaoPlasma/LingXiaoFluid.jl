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
        old_nlev = n_levels(solver.grid)
        old_states = copy(solver.state_new)
        old_geoms = [AMReX.geometry(solver.grid, l) for l in 0:(old_nlev - 1)]
        old_rrs = [AMReX.ref_ratio_tuple(solver.grid, l) for l in 0:(max(0, old_nlev - 2))]

        gvar = clamp(solver.amr_cfg.grad_var, 1, nvar(Eq))
        thresh = solver.amr_cfg.grad_threshold
        shapes = solver.amr_cfg.refine_shapes
        grid = solver.grid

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

            # Tag relative undivided gradient on `gvar`
            if lev < old_nlev && thresh > 0.0
                umf = old_states[lev + 1]
                mfi = AMReX.JlMFIter(umf, false)
                try
                    while AMReX.is_valid(mfi)
                        vbx = AMReX.valid_box(mfi)
                        rx, ry, rz = AMReX.bounds(vbx)
                        uarr = AMReX.array4(umf, mfi)
                        tarr = AMReX.tag_array4(tags, mfi)
                        @inbounds for k in rz, j in ry, i in rx
                            v0 = uarr[i, j, k, gvar]
                            denom = max(abs(v0), 1.0e-12)
                            gmax = 0.0
                            if active[1]
                                gmax = max(gmax, abs(uarr[i + 1, j, k, gvar] - uarr[i - 1, j, k, gvar]) / (2.0 * denom))
                            end
                            if active[2]
                                gmax = max(gmax, abs(uarr[i, j + 1, k, gvar] - uarr[i, j - 1, k, gvar]) / (2.0 * denom))
                            end
                            if active[3]
                                gmax = max(gmax, abs(uarr[i, j, k + 1, gvar] - uarr[i, j, k - 1, gvar]) / (2.0 * denom))
                            end
                            if gmax >= thresh
                                tarr[i, j, k, 1] = Int8(AMReX.TagSet)
                            end
                        end
                        AMReX.next!(mfi)
                    end
                finally
                    AMReX.close!(mfi)
                end
            end
        end

        AMReX.regrid_levels!(grid.amr, 0, time)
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

        for lev in 0:(new_nlev - 1)
            new_state[lev + 1] = allocate_cell_mf(grid, lev, nv, ng)
            new_old[lev + 1] = allocate_cell_mf(grid, lev, nv, ng)
            new_fluxes[lev + 1] = (
                allocate_face_mf(grid, lev, 1, nfc, 0),
                allocate_face_mf(grid, lev, 2, nfc, 0),
                allocate_face_mf(grid, lev, 3, nfc, 0),
            )
            new_geom = AMReX.geometry(grid, lev)
            if lev == 0
                AMReX.parallel_copy_from!(new_state[1], old_states[1], 0, 0, nv, 0, 0, new_geom)
            elseif lev < old_nlev
                AMReX.fill_patch_two_levels!(
                    new_state[lev + 1], time,
                    old_states[lev], old_states[lev + 1],
                    0, 0, nv,
                    old_geoms[lev], new_geom,
                    old_rrs[lev], solver.amr_cfg.interp_type,
                )
            else
                # Newly created finer level: interpolate from coarse level
                rr = AMReX.ref_ratio_tuple(grid, lev - 1)
                AMReX.interp_from_coarse_to_fine!(
                    new_state[lev], new_state[lev + 1],
                    0, nv, rr,
                    AMReX.geometry(grid, lev - 1), new_geom,
                    solver.amr_cfg.interp_type,
                )
            end
            AMReX.copy_from!(new_old[lev + 1], new_state[lev + 1], 0, 0, nv, 0)
        end

        for lev in 1:(new_nlev - 1)
            push!(new_regs, AMReX.YAFluxRegister(grid.amr, lev, nflux(Eq)))
        end

        solver.state_new = new_state
        solver.state_old = new_old
        solver.fluxes = new_fluxes
        solver.flux_regs = new_regs
        resize!(solver.time_new, new_nlev)
        resize!(solver.time_old, new_nlev)
        fill!(solver.time_new, time)
        fill!(solver.time_old, time)

        average_down!(solver)
        fill_ghost_cells!(solver, time)
    end
    return nothing
end
