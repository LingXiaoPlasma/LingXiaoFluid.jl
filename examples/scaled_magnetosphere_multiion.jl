# Scaled 2D Global Magnetosphere Benchmark (Multi-Ion MHD: Solar-Wind H+ & Planetary O+)
#
# Demonstrates `MultiIonPeEq` (`MultiIonPhysics`) with split `LineDipole2D`, shielded δB,
# solar wind H+ + trace O+, and an O+-enriched planetary inner body / plasmasphere shell.
# Produces CSV diagnostics and binary snapshots compatible with `LingXiaoPIC.jl`.
#
# Run standalone:
#   julia --project=LingXiaoFluid.jl LingXiaoFluid.jl/examples/scaled_magnetosphere_multiion.jl

include(joinpath(@__DIR__, "_magnetosphere_common.jl"))

function _compute_multiion_diagnostics(solver::FluidSolver{MultiIonPeEq}, p::_MagnetosphereParams)
    Eq = MultiIonPeEq
    xr, yr, rho_h = _extract_level0_2d(solver, iFluidRho(Eq, 1))
    (_, _, mx_h) = _extract_level0_2d(solver, iFluidMx(Eq, 1))
    (_, _, my_h) = _extract_level0_2d(solver, iFluidMy(Eq, 1))
    (_, _, mz_h) = _extract_level0_2d(solver, iFluidMz(Eq, 1))
    (_, _, rho_o) = _extract_level0_2d(solver, iFluidRho(Eq, 2))
    (_, _, mx_o) = _extract_level0_2d(solver, iFluidMx(Eq, 2))
    (_, _, my_o) = _extract_level0_2d(solver, iFluidMy(Eq, 2))
    (_, _, mz_o) = _extract_level0_2d(solver, iFluidMz(Eq, 2))
    (_, _, bx1) = _extract_level0_2d(solver, iBx(Eq))
    (_, _, by1) = _extract_level0_2d(solver, iBy(Eq))
    (_, _, bz1) = _extract_level0_2d(solver, iBz(Eq))
    (_, _, pe) = _extract_level0_2d(solver, iPe(Eq))

    b0x, b0y = _compute_b0_grid(p, xr, yr)
    bx = bx1 .+ b0x
    by = by1 .+ b0y
    bz = bz1

    m_h = solver.phys.mass_ion[1]
    m_o = solver.phys.mass_ion[2]
    n_h = rho_h ./ m_h
    n_o = rho_o ./ m_o
    ni_norm = n_h .+ n_o
    ne_norm = copy(ni_norm)
    rhoq_norm = zeros(Float64, size(ni_norm))

    inv_ne = 1.0 ./ max.(1.0e-12, ni_norm)
    up_x = ((mx_h ./ m_h) .+ (mx_o ./ m_o)) .* inv_ne
    up_y = ((my_h ./ m_h) .+ (my_o ./ m_o)) .* inv_ne
    up_z = ((mz_h ./ m_h) .+ (mz_o ./ m_o)) .* inv_ne

    gpx, gpy = _compute_grad_2d(pe, p.dx)
    ex = -(up_y .* bz .- up_z .* by) .- gpx .* inv_ne
    ey = -(up_z .* bx .- up_x .* bz) .- gpy .* inv_ne
    ez = -(up_x .* by .- up_y .* bx)

    epar_norm, max_ni_norm, rms_Epar_shell, max_Epar_shell = _compute_shell_and_epar(
        xr, yr, ni_norm, bx, by, bz, ex, ey, ez, p.R_body, p.dx, p.E_sw_z,
    )
    max_nH = 0.0
    max_nO = 0.0
    @inbounds for j in eachindex(yr), i in eachindex(xr)
        if hypot(xr[i], yr[j]) > p.R_body
            n_h[i, j] > max_nH && (max_nH = n_h[i, j])
            n_o[i, j] > max_nO && (max_nO = n_o[i, j])
        end
    end
    x_bs, x_mp = _compute_subsolar_metrics(
        xr, yr, ni_norm, up_x, by, p.R_body, p.imf_sign, p.u_sw,
    )

    return (
        xr = xr, yr = yr,
        ni_norm = ni_norm, ne_norm = ne_norm, rhoq_norm = rhoq_norm,
        epar_norm = epar_norm,
        bx = bx, by = by, bz = bz, ex = ex, ey = ey, ez = ez,
        max_ni_norm = max_ni_norm,
        max_nH = max_nH,
        max_nO = max_nO,
        rms_Epar_shell = rms_Epar_shell,
        max_Epar_shell = max_Epar_shell,
        x_bs = x_bs, x_mp = x_mp,
    )
end

function run_multiion_case(case_name::String, p::_MagnetosphereParams)
    Eq = MultiIonPeEq
    o_sw_frac = parse(Float64, get(ENV, "O_SW_FRAC", "1.0e-3"))
    rho_h_body = parse(Float64, get(ENV, "RHO_H_BODY", string(p.rho_body_frac)))
    rho_o_body = parse(Float64, get(ENV, "RHO_O_BODY", "0.8"))
    coll_default = case_name == "multiion_coll" ? "0.05" : "0.0"
    collision_rate = parse(Float64, get(ENV, "COLLISION_RATE", coll_default))
    cfl = parse(Float64, get(ENV, "CFL", "0.35"))

    grid = _build_magnetosphere_grid(p; n_ghost = 2)
    bc_cfg = _build_magnetosphere_bc(p)

    bx_imf, by_imf, bz_imf = p.B_imf_vec
    p_h_sw = p.p_i_sw * (1.0 - 1.0e-3)
    p_o_sw = p.p_i_sw * 1.0e-3
    sw_prim = SVector{14, Float64}(
        1.0, p.u_sw, 0.0, 0.0, p_h_sw,
        o_sw_frac, p.u_sw, 0.0, 0.0, p_o_sw,
        bx_imf, by_imf, bz_imf,
        p.p_e_sw,
    )
    p_h_body = max(1.0e-5, rho_h_body * p.t_body_frac * p.p_i_sw)
    p_o_body = max(1.0e-5, (rho_o_body / 16.0) * p.t_body_frac * p.p_i_sw)
    pe_body = max(1.0e-5, (rho_h_body + rho_o_body / 16.0) * p.t_body_frac * p.p_e_sw)
    body_prim = SVector{14, Float64}(
        rho_h_body, 0.0, 0.0, 0.0, p_h_body,
        rho_o_body, 0.0, 0.0, 0.0, p_o_body,
        0.0, 0.0, 0.0,
        pe_body,
    )

    phys = MultiIonPhysics(
        Eq;
        mass_ion = (1.0, 16.0),
        charge_ion = (1.0, 1.0),
        collision_rate = collision_rate,
        rho_min = 1.0e-5,
        p_min = 1.0e-6,
        pe_min = 1.0e-6,
        use_b0 = true,
        b0_field = p.b0_model,
        body_state = body_prim,
        solar_wind = sw_prim,
    )
    sw_cons = prim_to_cons_state(phys, sw_prim)
    vary_bc = _ShieldedInflowBC(sw_cons, iBx(Eq), p.b0_model)

    scfg = SolverConfig(
        n_order = 2,
        flux = FLUX_RUSANOV,
        limiter = LIMITER_MC3,
        n_stage = 2,
        is_half_step = true,
        cfl = cfl,
        use_fofc = true,
    )
    solver = FluidSolver(grid, phys; solver_cfg = scfg, bc_cfg = bc_cfg, vary_bc_fn = vary_bc)

    init_state!(
        solver, (x, y, z) -> begin
            f = _sw_taper(p, x, y)
            rho_h = rho_h_body + (1.0 - rho_h_body) * f
            rho_o = rho_o_body + (o_sw_frac - rho_o_body) * f
            ux = p.u_sw * f
            p_h = p_h_body + (p_h_sw - p_h_body) * f
            p_o = p_o_body + (p_o_sw - p_o_body) * f
            pe = pe_body + (p.p_e_sw - pe_body) * f
            dbx, dby, dbz = _shielded_delta_B(
                x, y, z, p.m_dip, p.B_imf_vec, p.r_shield_1, p.r_shield_2,
            )
            return SVector{14, Float64}(
                rho_h, ux, 0.0, 0.0, p_h,
                rho_o, ux, 0.0, 0.0, p_o,
                dbx, dby, dbz, pe,
            )
        end,
    )

    tag = case_name
    csv_path = joinpath(p.out_dir, "timeseries_$(tag).csv")
    snap_path = joinpath(p.out_dir, "snapshot_$(tag).bin")
    frame_dir = p.snap_every_t > 0.0 ? joinpath(p.out_dir, "frames_$(tag)") : ""
    !isempty(frame_dir) && mkpath(frame_dir)

    io_csv = open(csv_path, "w")
    println(
        io_csv,
        "step,t,dt,max_ni_norm,max_nH,max_nO,rms_Epar_shell,x_bs,x_mp,mass_tot,wall_s",
    )

    step_times = Float64[]
    rows = NamedTuple[]
    last_diag = nothing
    failed_step = 0
    next_diag_t = p.diag_every_t
    next_snap_t = p.snap_every_t > 0.0 ? p.snap_every_t : Inf
    snap_idx = 0

    function _record!(wall_s::Float64)
        diag = _compute_multiion_diagnostics(solver, p)
        last_diag = diag
        tots = compute_totals(solver)
        row = (
            step = solver.step,
            t = solver.time,
            dt = solver.dt,
            max_ni_norm = diag.max_ni_norm,
            max_nH = diag.max_nH,
            max_nO = diag.max_nO,
            rms_Epar_shell = diag.rms_Epar_shell,
            x_bs = diag.x_bs,
            x_mp = diag.x_mp,
            mass_tot = tots.mass,
            wall_s = wall_s,
        )
        push!(rows, row)
        @printf(
            io_csv,
            "%d,%.6f,%.6e,%.8e,%.8e,%.8e,%.8e,%.4f,%.4f,%.8e,%.4f\n",
            row.step, row.t, row.dt, row.max_ni_norm, row.max_nH, row.max_nO,
            row.rms_Epar_shell, row.x_bs, row.x_mp, row.mass_tot, row.wall_s,
        )
        flush(io_csv)
        return row
    end

    r0 = _record!(0.0)
    @printf(
        "[%s] step %4d (t=%.3f): max_nH=%.2f max_nO=%.3f x_bs=%.2f x_mp=%.2f\n",
        tag, r0.step, r0.t, r0.max_nH, r0.max_nO, r0.x_bs, r0.x_mp,
    )
    flush(stdout)

    while solver.time < p.t_end - 1.0e-12 && (p.max_steps <= 0 || solver.step < p.max_steps)
        t0 = time()
        dt_step = min(solver.dt, p.t_end - solver.time)
        step!(solver; dt = dt_step)
        dt_wall = time() - t0
        push!(step_times, dt_wall)

        tots_chk = compute_totals(solver)
        if !isfinite(tots_chk.mass)
            failed_step = solver.step
            @printf("[%s] ABORTED at step %d: non-finite state\n", tag, solver.step)
            break
        end

        at_end = solver.time >= p.t_end - 1.0e-12 || (p.max_steps > 0 && solver.step >= p.max_steps)
        do_diag = at_end || (solver.time >= next_diag_t - 1.0e-12)
        do_snap = !isempty(frame_dir) && (at_end || solver.time >= next_snap_t - 1.0e-12)

        if do_diag
            rk = _record!(dt_wall)
            while next_diag_t <= solver.time + 1.0e-12
                next_diag_t += p.diag_every_t
            end
            @printf(
                "[%s] step %4d (t=%.3f, dt=%.3e): max_nH=%.2f max_nO=%.3f x_bs=%.2f x_mp=%.2f (%.3fs)\n",
                tag, rk.step, rk.t, rk.dt, rk.max_nH, rk.max_nO, rk.x_bs, rk.x_mp, dt_wall,
            )
            flush(stdout)
        elseif do_snap
            last_diag = _compute_multiion_diagnostics(solver, p)
        end

        if do_snap
            _write_magnetosphere_snapshot_bin(
                joinpath(frame_dir, @sprintf("snap_%04d.bin", snap_idx)),
                last_diag.xr, last_diag.yr, last_diag.ni_norm, last_diag.ne_norm,
                last_diag.rhoq_norm, last_diag.epar_norm, last_diag.bx, last_diag.by,
                last_diag.bz, last_diag.ex, last_diag.ey, last_diag.ez,
                p.R_body, p.R_collar,
            )
            snap_idx += 1
            while next_snap_t <= solver.time + 1.0e-12
                next_snap_t += p.snap_every_t
            end
        end
    end

    close(io_csv)
    if last_diag !== nothing
        _write_magnetosphere_snapshot_bin(
            snap_path, last_diag.xr, last_diag.yr, last_diag.ni_norm, last_diag.ne_norm,
            last_diag.rhoq_norm, last_diag.epar_norm, last_diag.bx, last_diag.by,
            last_diag.bz, last_diag.ex, last_diag.ey, last_diag.ez,
            p.R_body, p.R_collar,
        )
    end
    if p.write_idl
        write_idl_out(solver, joinpath(p.out_dir, "final_$(tag).out"); lev = 0)
    end

    steady_s = length(step_times) > 1 ? mean(@view step_times[2:end]) : (isempty(step_times) ? 0.0 : step_times[1])
    return (
        case = tag,
        steps = length(step_times),
        failed_step = failed_step,
        t_final = solver.time,
        steady_s = steady_s,
        max_nH = rows[end].max_nH,
        max_nO = rows[end].max_nO,
        x_bs = rows[end].x_bs,
        x_mp = rows[end].x_mp,
    )
end

function main()
    !AMReX.amrex_initialized() && AMReX.amrex_init(false)
    try
        p = _load_magnetosphere_params()
        cases_str = get(ENV, "CASES", "multiion_pe")
        cases = filter(!isempty, strip.(split(cases_str, ",")))

        @printf("=== Scaled 2D Global Magnetosphere (Multi-Ion MHD: H+ & O+) ===\n")
        @printf(
            "Grid %dx%d (dx=%.2f), R_mp=%.1f, R_body=%.1f, t_end=%.2f, y_bc=%s\n",
            p.nx, p.ny, p.dx, p.R_mp_init, p.R_body, p.t_end, p.y_bc,
        )
        @printf("Output directory: %s\n\n", p.out_dir)

        for c in cases
            s = run_multiion_case(String(c), p)
            @printf(
                "\nSummary [%s]: steps=%d t=%.2f ms/step=%.2f max_nH=%.2f max_nO=%.3f x_bs=%.2f x_mp=%.2f\n",
                s.case, s.steps, s.t_final, 1.0e3 * s.steady_s, s.max_nH, s.max_nO, s.x_bs, s.x_mp,
            )
            GC.gc()
        end
    finally
        GC.gc()
        AMReX.amrex_finalize()
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
