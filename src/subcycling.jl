# Berger-Oliger Level Subcycling with YAFluxRegister Refluxing (matching FLX Subcycling.cpp)

"""
    advance_subcycled!(solver::FluidSolver{Eq}, lev::Int, time::Float64, dt::Float64)

Recursively advance level `lev` from `time` to `time + dt` and subcycle finer levels
by their refinement ratio with conservative `YAFluxRegister` refluxing and averaging down.
"""
function advance_subcycled!(solver::FluidSolver{Eq}, lev::Int, time::Float64, dt::Float64) where {Eq}
    nlev = n_levels(solver.grid)
    nv = nvar(Eq)
    nf = nflux(Eq)
    dx = AMReX.cell_size(solver.grid, lev)

    # Save old state & timestamps on this level
    AMReX.copy_from!(solver.state_old[lev + 1], solver.state_new[lev + 1], 0, 0, nv, 0)
    solver.time_old[lev + 1] = time
    use_ct = solver.solver_cfg.use_ct
    if use_ct
        fb = solver.face_B[lev + 1]
        fbo = solver.face_B_old[lev + 1]
        for d in 1:3
            AMReX.copy_from!(fbo[d], fb[d], 0, 0, 1, 0)
        end
    end

    # Reset flux registers between lev and lev+1 (if finer level exists)
    if lev + 1 < nlev
        AMReX.reset!(solver.flux_regs[lev + 1])
        use_ct && AMReX.reset!(solver.edge_flux_regs[lev + 1])
    end

    n_stage = solver.solver_cfg.n_stage
    is_half = solver.solver_cfg.is_half_step
    is_ta = solver.solver_cfg.is_time_accurate

    # Stage weights for flux register accumulation
    for i_stage in 1:n_stage
        stage = StageInfo(i_stage, n_stage, is_half, is_ta)
        t_stage = time
        if is_half && n_stage == 2 && i_stage == 2
            t_stage = time + 0.5 * dt
        elseif !is_half && i_stage == 2
            t_stage = time + dt
        elseif !is_half && n_stage == 3 && i_stage == 3
            t_stage = time + 0.5 * dt
        end
        dt_stage = (is_half && n_stage == 2 && i_stage == 1) ? (0.5 * dt) : dt

        fill_ghost_cells_subcycled!(solver, lev, t_stage)
        compute_fluxes_level!(solver, lev)
        if use_ct
            fill_flux_ghosts_ct!(solver, lev)
            compute_ct_edge_E_level!(solver, lev)
        end
        update_cells_level!(solver, lev, dt_stage, stage)
        if use_ct
            update_ct_face_B_level!(solver, lev, dt_stage, stage)
            sync_cell_B_from_face_B_level!(solver, lev)
        end

        # Accumulate fluxes (and CT edge electric fields) into registers with stage time weights
        w_flx = _flux_stage_weight(stage, dt)
        if w_flx > 0.0
            flx_tuple = solver.fluxes[lev + 1]
            if lev + 1 < nlev
                fr_fine = solver.flux_regs[lev + 1]
                AMReX.each_fab(solver.state_new[lev + 1]) do mfi, _, _
                    AMReX.crse_add!(fr_fine, mfi, flx_tuple, dx, w_flx; srccomp = 0, destcomp = 0, numcomp = nf)
                end
                if use_ct
                    efr_fine = solver.edge_flux_regs[lev + 1]
                    edge_tuple = solver.edge_E[lev + 1]
                    AMReX.each_fab(solver.state_new[lev + 1]; tiling = false) do mfi, _, _
                        AMReX.crse_add!(efr_fine, mfi, edge_tuple, w_flx)
                    end
                end
            end
            if lev > 0
                fr_crse = solver.flux_regs[lev]
                AMReX.each_fab(solver.state_new[lev + 1]) do mfi, _, _
                    AMReX.fine_add!(fr_crse, mfi, flx_tuple, dx, w_flx; srccomp = 0, destcomp = 0, numcomp = nf)
                end
                if use_ct
                    efr_crse = solver.edge_flux_regs[lev]
                    edge_tuple = solver.edge_E[lev + 1]
                    AMReX.each_fab(solver.state_new[lev + 1]; tiling = false) do mfi, _, _
                        AMReX.fine_add!(efr_crse, mfi, edge_tuple, w_flx)
                    end
                end
            end
        end
    end

    solver.time_new[lev + 1] = time + dt

    # Recursively advance finer level lev+1
    if lev + 1 < nlev
        rr = AMReX.ref_ratio_tuple(solver.grid, lev)
        n_sub = max(Int(rr[1]), Int(rr[2]), Int(rr[3]))
        dt_fine = dt / n_sub
        for s in 0:(n_sub - 1)
            advance_subcycled!(solver, lev + 1, time + s * dt_fine, dt_fine)
        end

        # Conservative refluxing onto level `lev`
        _reflux_level!(solver, lev)

        if use_ct
            AMReX.reflux!(solver.edge_flux_regs[lev + 1], solver.face_B[lev + 1])
            AMReX.average_down_faces!(
                solver.face_B[lev + 2], solver.face_B[lev + 1],
                rr, AMReX.geometry(solver.grid, lev),
            )
        end

        # Average down fine level onto covered coarse cells
        AMReX.average_down!(
            solver.state_new[lev + 2], solver.state_new[lev + 1],
            AMReX.geometry(solver.grid, lev + 1), AMReX.geometry(solver.grid, lev),
            Int32(0), Int32(nv), Int32(rr[1]), Int32(rr[2]), Int32(rr[3]),
        )
        if use_ct
            sync_cell_B_from_face_B_level!(solver, lev)
        end
    end
    return nothing
end

@inline function _flux_stage_weight(stage::StageInfo, dt::Float64)::Float64
    if stage.is_half_step
        return stage.i_stage == stage.n_stage ? dt : 0.0
    elseif stage.n_stage == 2
        return 0.5 * dt
    elseif stage.n_stage == 3
        stage.i_stage == 1 && return (1.0 / 6.0) * dt
        stage.i_stage == 2 && return (1.0 / 6.0) * dt
        return (2.0 / 3.0) * dt
    end
    return dt
end

function fill_ghost_cells_subcycled!(solver::FluidSolver{Eq}, lev::Int, time::Float64) where {Eq}
    mf = solver.state_new[lev + 1]
    geom = AMReX.geometry(solver.grid, lev)
    if lev == 0
        AMReX.fill_boundary!(mf, geom)
    else
        # Time-interpolated coarse state when coarse level has already advanced to time_new > time_old
        t_old = solver.time_old[lev]
        t_new = solver.time_new[lev]
        c_geom = AMReX.geometry(solver.grid, lev - 1)
        rr = AMReX.ref_ratio_tuple(solver.grid, lev - 1)
        nv = nvar(Eq)
        if t_new > t_old + 1.0e-15 && abs(time - t_new) > 1.0e-14
            alpha = clamp((time - t_old) / (t_new - t_old), 0.0, 1.0)
            with_scratch_mf!(
                solver.scratch_pool, solver.grid, lev - 1, nv, solver.grid.config.n_ghost;
                init_val = 0.0,
            ) do c_tmp
                AMReX.lincomb!(c_tmp, 1.0 - alpha, solver.state_old[lev], 0, alpha, solver.state_new[lev], 0, 0, nv, solver.grid.config.n_ghost)
                AMReX.fill_patch_two_levels!(
                    mf, time, c_tmp, mf,
                    0, 0, nv,
                    c_geom, geom, rr,
                    solver.amr_cfg.interp_type,
                )
            end
        else
            AMReX.fill_patch_two_levels!(
                mf, time, solver.state_new[lev], mf,
                0, 0, nv,
                c_geom, geom, rr,
                solver.amr_cfg.interp_type,
            )
        end
        AMReX.fill_boundary!(mf, geom)
    end
    if solver.vary_bc_fn === nothing
        apply_outer_bc!(mf, solver.grid, lev, solver.bc_cfg, solver.phys; time = time, vary_fn = nothing)
    else
        _apply_outer_bc_vary!(
            mf, solver.grid, lev, solver.bc_cfg, solver.phys, time,
            solver.vary_bc_fn, false, nothing,
        )
    end
    apply_body_bc!(mf, solver.grid, lev, solver.phys)
    return nothing
end

function _reflux_level!(solver::FluidSolver{ScalarEq}, lev::Int)
    AMReX.reflux!(solver.flux_regs[lev + 1], solver.state_new[lev + 1]; srccomp = 0, destcomp = 0, numcomp = 1)
    return nothing
end

function _reflux_level!(solver::FluidSolver{Eq}, lev::Int) where {Eq <: AbstractSingleFluidMhd}
    if solver.grid.is_gpu
        return _gpu_reflux_level!(solver, lev)
    end
    # Convert P -> E in a pooled conservative MultiFab, reflux all conservative variables + E,
    # then convert E -> P back into state_new[lev+1].
    nv = nvar(Eq)
    nf = nflux(Eq)
    phys = solver.phys
    st_mf = solver.state_new[lev + 1]
    use_boris = phys.use_boris_simple
    use_b0_flag = use_boris && has_b0(phys)
    plo = use_b0_flag ? AMReX.prob_lo(solver.grid, lev) : (0.0, 0.0, 0.0)
    dx = use_b0_flag ? AMReX.cell_size(solver.grid, lev) : (1.0, 1.0, 1.0)
    with_scratch_mf!(solver.scratch_pool, solver.grid, lev, nf, 0; init_val = 0.0) do cons_mf
        # Pack conservative state (with Energy at slot `iEnergy(Eq)`)
        AMReX.each_fab(st_mf) do mfi, vbx, u_arr
            rx, ry, rz = AMReX.bounds(vbx)
            c_arr = AMReX.array4(cons_mf, mfi)
            @inbounds for k in rz, j in ry, i in rx
                for n in 1:nv
                    c_arr[i, j, k, n] = u_arr[i, j, k, n]
                end
                rho = max(1.0e-30, u_arr[i, j, k, iRho(Eq)])
                mx = u_arr[i, j, k, iRhoUx(Eq)]; my = u_arr[i, j, k, iRhoUy(Eq)]; mz = u_arr[i, j, k, iRhoUz(Eq)]
                bx = u_arr[i, j, k, iBx(Eq)]; by = u_arr[i, j, k, iBy(Eq)]; bz = u_arr[i, j, k, iBz(Eq)]
                e = phys.inv_gamma_m1 * u_arr[i, j, k, iP(Eq)] +
                    0.5 * (mx * mx + my * my + mz * mz) / rho +
                    0.5 * (bx * bx + by * by + bz * bz)
                if use_pe(Eq) && phys.use_electron_energy
                    e += phys.inv_gamma_e_m1 * u_arr[i, j, k, iPe(Eq)]
                end
                c_arr[i, j, k, iEnergy(Eq)] = e
                if use_boris
                    b0 = use_b0_flag ? eval_b0(phys, cell_center(plo, dx, i, j, k)...) : (0.0, 0.0, 0.0)
                    fbx = bx + b0[1]; fby = by + b0[2]; fbz = bz + b0[3]
                    g2 = 1.0 + ((fbx * fbx + fby * fby + fbz * fbz) / rho) * phys.inv_clight2
                    c_arr[i, j, k, iRhoUx(Eq)] = mx * g2
                    c_arr[i, j, k, iRhoUy(Eq)] = my * g2
                    c_arr[i, j, k, iRhoUz(Eq)] = mz * g2
                end
            end
        end

        AMReX.reflux!(solver.flux_regs[lev + 1], cons_mf; srccomp = 0, destcomp = 0, numcomp = nf)

        # Unpack conservative state back to pressure representation
        AMReX.each_fab(st_mf) do mfi2, vbx, u_arr
            rx, ry, rz = AMReX.bounds(vbx)
            c_arr = AMReX.array4(cons_mf, mfi2)
            @inbounds for k in rz, j in ry, i in rx
                for n in 1:nv
                    n == iP(Eq) && continue
                    u_arr[i, j, k, n] = c_arr[i, j, k, n]
                end
                rho = max(1.0e-30, c_arr[i, j, k, iRho(Eq)])
                bx = c_arr[i, j, k, iBx(Eq)]; by = c_arr[i, j, k, iBy(Eq)]; bz = c_arr[i, j, k, iBz(Eq)]
                mx = c_arr[i, j, k, iRhoUx(Eq)]; my = c_arr[i, j, k, iRhoUy(Eq)]; mz = c_arr[i, j, k, iRhoUz(Eq)]
                if use_boris
                    b0 = use_b0_flag ? eval_b0(phys, cell_center(plo, dx, i, j, k)...) : (0.0, 0.0, 0.0)
                    fbx = bx + b0[1]; fby = by + b0[2]; fbz = bz + b0[3]
                    inv_g2 = 1.0 / (1.0 + ((fbx * fbx + fby * fby + fbz * fbz) / rho) * phys.inv_clight2)
                    mx *= inv_g2; my *= inv_g2; mz *= inv_g2
                    u_arr[i, j, k, iRhoUx(Eq)] = mx
                    u_arr[i, j, k, iRhoUy(Eq)] = my
                    u_arr[i, j, k, iRhoUz(Eq)] = mz
                end
                if phys.use_non_conservative
                    u_arr[i, j, k, iP(Eq)] = c_arr[i, j, k, iP(Eq)]
                else
                    e_int = c_arr[i, j, k, iEnergy(Eq)] -
                        0.5 * (mx * mx + my * my + mz * mz) / rho -
                        0.5 * (bx * bx + by * by + bz * bz)
                    if use_pe(Eq) && phys.use_electron_energy
                        e_int -= phys.inv_gamma_e_m1 * c_arr[i, j, k, iPe(Eq)]
                    end
                    p_new = phys.gamma_m1 * e_int
                    if phys.p_min >= 0.0
                        p_new = max(phys.p_min, p_new)
                    end
                    u_arr[i, j, k, iP(Eq)] = p_new
                end
            end
        end
    end
    return nothing
end

function _reflux_level!(solver::FluidSolver{Eq}, lev::Int) where {Eq <: Union{FiveMomentEq, SixMomentEq}}
    if solver.grid.is_gpu
        return _gpu_reflux_level!(solver, lev)
    end
    nv = nvar(Eq)
    nf = nflux(Eq)
    n_fl = nfluid(Eq)
    phys = solver.phys
    st_mf = solver.state_new[lev + 1]
    use_noncons = hasproperty(phys, :use_non_conservative) && phys.use_non_conservative
    with_scratch_mf!(solver.scratch_pool, solver.grid, lev, nf, 0; init_val = 0.0) do cons_mf
        AMReX.each_fab(st_mf) do mfi, vbx, u_arr
            rx, ry, rz = AMReX.bounds(vbx)
            c_arr = AMReX.array4(cons_mf, mfi)
            @inbounds for k in rz, j in ry, i in rx
                for n in 1:nv
                    c_arr[i, j, k, n] = u_arr[i, j, k, n]
                end
                for f in 1:n_fl
                    rho = max(1.0e-30, u_arr[i, j, k, iFluidRho(Eq, f)])
                    mx = u_arr[i, j, k, iFluidMx(Eq, f)]
                    my = u_arr[i, j, k, iFluidMy(Eq, f)]
                    mz = u_arr[i, j, k, iFluidMz(Eq, f)]
                    p = u_arr[i, j, k, iFluidP(Eq, f)]
                    c_arr[i, j, k, nv + f] = phys.inv_gamma_m1[f] * p + 0.5 * (mx * mx + my * my + mz * mz) / rho
                end
            end
        end

        AMReX.reflux!(solver.flux_regs[lev + 1], cons_mf; srccomp = 0, destcomp = 0, numcomp = nf)

        AMReX.each_fab(st_mf) do mfi2, vbx, u_arr
            rx, ry, rz = AMReX.bounds(vbx)
            c_arr = AMReX.array4(cons_mf, mfi2)
            @inbounds for k in rz, j in ry, i in rx
                for n in 1:nv
                    u_arr[i, j, k, n] = c_arr[i, j, k, n]
                end
                rho_floor = phys.rho_min > 0.0 ? phys.rho_min : 1.0e-30
                p_floor = phys.p_min > 0.0 ? phys.p_min : 1.0e-30
                for f in 1:n_fl
                    rho = max(rho_floor, c_arr[i, j, k, iFluidRho(Eq, f)])
                    u_arr[i, j, k, iFluidRho(Eq, f)] = rho
                    if !use_noncons
                        mx = c_arr[i, j, k, iFluidMx(Eq, f)]
                        my = c_arr[i, j, k, iFluidMy(Eq, f)]
                        mz = c_arr[i, j, k, iFluidMz(Eq, f)]
                        e_int = c_arr[i, j, k, nv + f] - 0.5 * (mx * mx + my * my + mz * mz) / rho
                        p_new = max(p_floor, phys.gamma_m1[f] * e_int)
                        u_arr[i, j, k, iFluidP(Eq, f)] = p_new
                    else
                        p_new = max(p_floor, c_arr[i, j, k, iFluidP(Eq, f)])
                        u_arr[i, j, k, iFluidP(Eq, f)] = p_new
                    end
                    if Eq <: SixMomentEq
                        pp = c_arr[i, j, k, iFluidPpar(Eq, f)]
                        u_arr[i, j, k, iFluidPpar(Eq, f)] = clamp(pp, p_floor, 3.0 * p_new - 2.0 * p_floor)
                    end
                end
            end
        end
    end
    return nothing
end

function _reflux_level!(solver::FluidSolver{Eq}, lev::Int) where {Eq <: MultiIonEq}
    if solver.grid.is_gpu
        return _gpu_reflux_level!(solver, lev)
    end
    nv = nvar(Eq)
    n_fl = nfluid(Eq)
    nf = nflux(Eq)
    phys = solver.phys
    st_mf = solver.state_new[lev + 1]
    with_scratch_mf!(solver.scratch_pool, solver.grid, lev, nf, 0; init_val = 0.0) do cons_mf
        AMReX.each_fab(st_mf) do mfi, vbx, u_arr
            rx, ry, rz = AMReX.bounds(vbx)
            c_arr = AMReX.array4(cons_mf, mfi)
            @inbounds for k in rz, j in ry, i in rx
                for n in 1:nv
                    c_arr[i, j, k, n] = u_arr[i, j, k, n]
                end
                for f in 1:n_fl
                    rho = max(1.0e-30, u_arr[i, j, k, iFluidRho(Eq, f)])
                    mx = u_arr[i, j, k, iFluidMx(Eq, f)]
                    my = u_arr[i, j, k, iFluidMy(Eq, f)]
                    mz = u_arr[i, j, k, iFluidMz(Eq, f)]
                    p = u_arr[i, j, k, iFluidP(Eq, f)]
                    c_arr[i, j, k, nv + f] = phys.inv_gamma_m1[f] * p + 0.5 * (mx * mx + my * my + mz * mz) / rho
                end
            end
        end

        AMReX.reflux!(solver.flux_regs[lev + 1], cons_mf; srccomp = 0, destcomp = 0, numcomp = nf)

        AMReX.each_fab(st_mf) do mfi2, vbx, u_arr
            rx, ry, rz = AMReX.bounds(vbx)
            c_arr = AMReX.array4(cons_mf, mfi2)
            rho_floor = phys.rho_min > 0.0 ? phys.rho_min : 1.0e-30
            p_floor = phys.p_min > 0.0 ? phys.p_min : 1.0e-30
            @inbounds for k in rz, j in ry, i in rx
                for n in 1:nv
                    u_arr[i, j, k, n] = c_arr[i, j, k, n]
                end
                for f in 1:n_fl
                    rho = max(rho_floor, c_arr[i, j, k, iFluidRho(Eq, f)])
                    u_arr[i, j, k, iFluidRho(Eq, f)] = rho
                    mx = c_arr[i, j, k, iFluidMx(Eq, f)]
                    my = c_arr[i, j, k, iFluidMy(Eq, f)]
                    mz = c_arr[i, j, k, iFluidMz(Eq, f)]
                    e_int = c_arr[i, j, k, nv + f] - 0.5 * (mx * mx + my * my + mz * mz) / rho
                    u_arr[i, j, k, iFluidP(Eq, f)] = max(p_floor, phys.gamma_m1[f] * e_int)
                end
                if use_pe(Eq)
                    u_arr[i, j, k, iPe(Eq)] = max(phys.pe_min >= 0.0 ? phys.pe_min : 1.0e-30, c_arr[i, j, k, iPe(Eq)])
                end
            end
        end
    end
    return nothing
end

function _reflux_level!(solver::FluidSolver{TenMomentEq{NF}}, lev::Int) where {NF}
    if solver.grid.is_gpu
        return _gpu_reflux_level!(solver, lev)
    end
    Eq = TenMomentEq{NF}
    nv = nvar(Eq)
    phys = solver.phys
    st_mf = solver.state_new[lev + 1]
    with_scratch_mf!(solver.scratch_pool, solver.grid, lev, nv, 0; init_val = 0.0) do cons_mf
        # Pack conservative second-moment tensor P_ij + M_i M_j / rho
        AMReX.each_fab(st_mf) do mfi, vbx, u_arr
            rx, ry, rz = AMReX.bounds(vbx)
            c_arr = AMReX.array4(cons_mf, mfi)
            @inbounds for k in rz, j in ry, i in rx
                for n in 1:nv
                    c_arr[i, j, k, n] = u_arr[i, j, k, n]
                end
                for f in 1:NF
                    inv_r = 1.0 / max(1.0e-30, u_arr[i, j, k, iFluidRho(Eq, f)])
                    mx = u_arr[i, j, k, iFluidMx(Eq, f)]
                    my = u_arr[i, j, k, iFluidMy(Eq, f)]
                    mz = u_arr[i, j, k, iFluidMz(Eq, f)]
                    c_arr[i, j, k, iFluidPxx(Eq, f)] += mx * mx * inv_r
                    c_arr[i, j, k, iFluidPxy(Eq, f)] += mx * my * inv_r
                    c_arr[i, j, k, iFluidPxz(Eq, f)] += mx * mz * inv_r
                    c_arr[i, j, k, iFluidPyy(Eq, f)] += my * my * inv_r
                    c_arr[i, j, k, iFluidPyz(Eq, f)] += my * mz * inv_r
                    c_arr[i, j, k, iFluidPzz(Eq, f)] += mz * mz * inv_r
                end
            end
        end

        AMReX.reflux!(solver.flux_regs[lev + 1], cons_mf; srccomp = 0, destcomp = 0, numcomp = nv)

        # Unpack back to thermal pressure tensor P_ij = E_ij - M_i M_j / rho with SPD enforcement
        AMReX.each_fab(st_mf) do mfi2, vbx, u_arr
            rx, ry, rz = AMReX.bounds(vbx)
            c_arr = AMReX.array4(cons_mf, mfi2)
            @inbounds for k in rz, j in ry, i in rx
                for n in 1:nv
                    u_arr[i, j, k, n] = c_arr[i, j, k, n]
                end
                rho_floor = phys.rho_min > 0.0 ? phys.rho_min : 1.0e-30
                for f in 1:NF
                    rho = max(rho_floor, c_arr[i, j, k, iFluidRho(Eq, f)])
                    u_arr[i, j, k, iFluidRho(Eq, f)] = rho
                    inv_r = 1.0 / rho
                    mx = c_arr[i, j, k, iFluidMx(Eq, f)]
                    my = c_arr[i, j, k, iFluidMy(Eq, f)]
                    mz = c_arr[i, j, k, iFluidMz(Eq, f)]
                    pxx = c_arr[i, j, k, iFluidPxx(Eq, f)] - mx * mx * inv_r
                    pxy = c_arr[i, j, k, iFluidPxy(Eq, f)] - mx * my * inv_r
                    pxz = c_arr[i, j, k, iFluidPxz(Eq, f)] - mx * mz * inv_r
                    pyy = c_arr[i, j, k, iFluidPyy(Eq, f)] - my * my * inv_r
                    pyz = c_arr[i, j, k, iFluidPyz(Eq, f)] - my * mz * inv_r
                    pzz = c_arr[i, j, k, iFluidPzz(Eq, f)] - mz * mz * inv_r
                    pxx, pxy, pxz, pyy, pyz, pzz, _ = _enforce_spd_pressure(pxx, pxy, pxz, pyy, pyz, pzz, phys.p_min)
                    u_arr[i, j, k, iFluidPxx(Eq, f)] = pxx
                    u_arr[i, j, k, iFluidPxy(Eq, f)] = pxy
                    u_arr[i, j, k, iFluidPxz(Eq, f)] = pxz
                    u_arr[i, j, k, iFluidPyy(Eq, f)] = pyy
                    u_arr[i, j, k, iFluidPyz(Eq, f)] = pyz
                    u_arr[i, j, k, iFluidPzz(Eq, f)] = pzz
                end
            end
        end
    end
    return nothing
end
