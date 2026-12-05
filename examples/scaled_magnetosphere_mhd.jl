# Scaled 2D Global Magnetosphere Benchmark (Single-Fluid Ideal / Anisotropic / Hall MHD)
#
# Matches the dimensionless geometry, plasma beta, Mach numbers, shielded 2D line dipole,
# and binary snapshot schema of `LingXiaoPIC.jl/examples/scaled_magnetosphere_hybrid.jl`
# using `MhdPhysics` (`MhdHypEq`, `MhdHypPeEq`, `MhdAnisoPEq`) with `LineDipole2D`.
#
# Supported cases (`CASES` env var, comma-separated):
#   - `ideal`:       MhdHypEq + Linde (HLLE) + MC3 + Boris cap
#   - `ideal_pe`:    MhdHypPeEq (separate Pe) + Linde + MC3
#   - `ideal_aniso`: MhdAnisoPEq (gyrotropic Ppar, P) + Linde + MC3
#   - `hall`:        MhdHypEq + Hall MHD (d_i = 1) + Linde + MC3
#   - `hall_pe`:     MhdHypPeEq + Hall MHD + electron pressure gradient (Hybrid-PIC counterpart)
#   - `ideal_amr`:   MhdHypEq with 2-level static AMR + Berger-Oliger subcycling
#
# Run standalone:
#   julia --project=LingXiaoFluid.jl LingXiaoFluid.jl/examples/scaled_magnetosphere_mhd.jl

include(joinpath(@__DIR__, "_magnetosphere_common.jl"))

function _mhd_case_spec(case_name::String)
    if case_name == "ideal"
        return (Eq = MhdHypEq, flux = FLUX_LINDE, use_hall = false, max_level = 0)
    elseif case_name == "ideal_pe"
        return (Eq = MhdHypPeEq, flux = FLUX_LINDE, use_hall = false, max_level = 0)
    elseif case_name == "ideal_aniso"
        return (Eq = MhdAnisoPEq, flux = FLUX_LINDE, use_hall = false, max_level = 0)
    elseif case_name == "hall"
        return (Eq = MhdHypEq, flux = FLUX_LINDE, use_hall = true, max_level = 0)
    elseif case_name == "hall_pe"
        return (Eq = MhdHypPeEq, flux = FLUX_LINDE, use_hall = true, max_level = 0)
    elseif case_name == "ideal_amr"
        return (Eq = MhdHypEq, flux = FLUX_LINDE, use_hall = false, max_level = 1)
    else
        throw(ArgumentError("Unknown MHD magnetosphere case: $case_name"))
    end
end

function _mhd_sw_prim(::Type{Eq}, p::_MagnetosphereParams) where {Eq}
    bx, by, bz = p.B_imf_vec
    if Eq === MhdHypEq
        return SVector{9, Float64}(1.0, p.u_sw, 0.0, 0.0, bx, by, bz, 0.0, p.p_tot_sw)
    elseif Eq === MhdHypPeEq
        return SVector{10, Float64}(
            1.0, p.u_sw, 0.0, 0.0, bx, by, bz, 0.0, p.p_e_sw, p.p_i_sw,
        )
    elseif Eq === MhdAnisoPEq
        return SVector{9, Float64}(
            1.0, p.u_sw, 0.0, 0.0, bx, by, bz, p.p_tot_sw, p.p_tot_sw,
        )
    else
        throw(ArgumentError("Unsupported MHD equation type $Eq"))
    end
end

function _mhd_body_prim(::Type{Eq}, p::_MagnetosphereParams) where {Eq}
    rho_b = p.rho_body_frac
    p_b = rho_b * p.t_body_frac * p.p_tot_sw
    if Eq === MhdHypEq
        return SVector{9, Float64}(rho_b, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, p_b)
    elseif Eq === MhdHypPeEq
        pe_b = rho_b * p.t_body_frac * p.p_e_sw
        pi_b = rho_b * p.t_body_frac * p.p_i_sw
        return SVector{10, Float64}(rho_b, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, pe_b, pi_b)
    elseif Eq === MhdAnisoPEq
        return SVector{9, Float64}(rho_b, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, p_b, p_b)
    else
        throw(ArgumentError("Unsupported MHD equation type $Eq"))
    end
end

function _compute_mhd_diagnostics(
        solver::FluidSolver{Eq}, p::_MagnetosphereParams, hall_factor::Float64, eta_res::Float64,
    ) where {Eq}
    xr, yr, rho = _extract_level0_2d(solver, iRho(Eq))
    (_, _, mx) = _extract_level0_2d(solver, iRhoUx(Eq))
    (_, _, my) = _extract_level0_2d(solver, iRhoUy(Eq))
    (_, _, mz) = _extract_level0_2d(solver, iRhoUz(Eq))
    (_, _, bx1) = _extract_level0_2d(solver, iBx(Eq))
    (_, _, by1) = _extract_level0_2d(solver, iBy(Eq))
    (_, _, bz1) = _extract_level0_2d(solver, iBz(Eq))

    b0x, b0y = _compute_b0_grid(p, xr, yr)
    bx = bx1 .+ b0x
    by = by1 .+ b0y
    bz = bz1

    inv_rho = 1.0 ./ max.(1.0e-12, rho)
    ux = mx .* inv_rho
    uy = my .* inv_rho
    uz = mz .* inv_rho

    ex = -(uy .* bz .- uz .* by)
    ey = -(uz .* bx .- ux .* bz)
    ez = -(ux .* by .- uy .* bx)

    if (solver.phys.use_hall && hall_factor != 0.0) || eta_res > 0.0 || use_pe(Eq)
        jx, jy, jz = _compute_curl_2d(bx1, by1, bz1, p.dx)
        if solver.phys.use_hall && hall_factor != 0.0
            coeff_h = hall_factor .* inv_rho
            ex .+= coeff_h .* (jy .* bz .- jz .* by)
            ey .+= coeff_h .* (jz .* bx .- jx .* bz)
            ez .+= coeff_h .* (jx .* by .- jy .* bx)
        end
        if use_pe(Eq) && solver.phys.use_hall && hall_factor != 0.0
            (_, _, pe) = _extract_level0_2d(solver, iPe(Eq))
            gpx, gpy = _compute_grad_2d(pe, p.dx)
            ex .-= hall_factor .* inv_rho .* gpx
            ey .-= hall_factor .* inv_rho .* gpy
        end
        if eta_res > 0.0
            ex .+= eta_res .* jx
            ey .+= eta_res .* jy
            ez .+= eta_res .* jz
        end
    end

    ni_norm = rho
    ne_norm = copy(ni_norm)
    rhoq_norm = zeros(Float64, size(ni_norm))
    epar_norm, max_ni_norm, rms_Epar_shell, max_Epar_shell = _compute_shell_and_epar(
        xr, yr, ni_norm, bx, by, bz, ex, ey, ez, p.R_body, p.dx, p.E_sw_z,
    )
    x_bs, x_mp = _compute_subsolar_metrics(
        xr, yr, ni_norm, ux, by, p.R_body, p.imf_sign, p.u_sw,
    )

    return (
        xr = xr, yr = yr,
        ni_norm = ni_norm, ne_norm = ne_norm, rhoq_norm = rhoq_norm,
        epar_norm = epar_norm,
        bx = bx, by = by, bz = bz, ex = ex, ey = ey, ez = ez,
        max_ni_norm = max_ni_norm,
        rms_Epar_shell = rms_Epar_shell,
        max_Epar_shell = max_Epar_shell,
        x_bs = x_bs, x_mp = x_mp,
    )
end

function run_mhd_case(case_name::String, p::_MagnetosphereParams)
    spec = _mhd_case_spec(case_name)
    Eq = spec.Eq
    use_boris = _parse_bool_env("USE_BORIS", true)
    hall_factor = parse(Float64, get(ENV, "HALL_FACTOR", "1.0"))
    eta_res = parse(Float64, get(ENV, "ETA_RES", "0.0"))
    anom_eta = parse(Float64, get(ENV, "ANOM_ETA", "0.0"))
    j_crit = parse(Float64, get(ENV, "J_CRIT", "2.0"))
    tau_aniso = parse(Float64, get(ENV, "TAU_ANISO", "5.0"))
    cfl_default = spec.use_hall ? "0.3" : "0.4"
    cfl = parse(Float64, get(ENV, "CFL", cfl_default))
    speed_hyp = parse(Float64, get(ENV, "SPEED_HYP", "6.0"))

    rmodel = anom_eta > 0.0 ?
        AnomalousResistivity(; eta0 = eta_res, eta_anom = anom_eta, j_crit = j_crit) :
        UniformResistivity(; eta0 = eta_res)

    refine_shapes = spec.max_level > 0 ?
        AbstractGeoShape[SphereShape((0.0, 0.0, 0.0), 1.6 * p.R_mp_init)] :
        AbstractGeoShape[]
    grid = _build_magnetosphere_grid(
        p; max_level = spec.max_level, refine_shapes = refine_shapes, n_ghost = 2,
    )
    bc_cfg = _build_magnetosphere_bc(p)

    sw_prim = _mhd_sw_prim(Eq, p)
    body_prim = _mhd_body_prim(Eq, p)

    phys = MhdPhysics(
        Eq;
        gamma = 5.0 / 3.0,
        speed_hyp = speed_hyp,
        hyp_decay = 0.2,
        use_boris_simple = use_boris,
        c_light = p.c_light,
        tau_aniso = Eq === MhdAnisoPEq ? tau_aniso : -1.0,
        resistivity_model = rmodel,
        use_hall = spec.use_hall,
        hall_factor = hall_factor,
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
        flux = spec.flux,
        limiter = LIMITER_MC3,
        n_stage = 2,
        is_half_step = true,
        cfl = cfl,
        use_subcycling = (spec.max_level > 0),
        use_fofc = true,
    )
    solver = FluidSolver(grid, phys; solver_cfg = scfg, bc_cfg = bc_cfg, vary_bc_fn = vary_bc)

    init_state!(
        solver, (x, y, z) -> begin
            f = _sw_taper(p, x, y)
            rho = p.rho_body_frac + (1.0 - p.rho_body_frac) * f
            ux = p.u_sw * f
            dbx, dby, dbz = _shielded_delta_B(
                x, y, z, p.m_dip, p.B_imf_vec, p.r_shield_1, p.r_shield_2,
            )
            if Eq === MhdHypEq
                pr = p.p_tot_sw * (p.rho_body_frac * p.t_body_frac + (1.0 - p.rho_body_frac * p.t_body_frac) * f)
                return SVector{9, Float64}(rho, ux, 0.0, 0.0, dbx, dby, dbz, 0.0, pr)
            elseif Eq === MhdHypPeEq
                scale_p = p.rho_body_frac * p.t_body_frac + (1.0 - p.rho_body_frac * p.t_body_frac) * f
                return SVector{10, Float64}(
                    rho, ux, 0.0, 0.0, dbx, dby, dbz, 0.0, p.p_e_sw * scale_p, p.p_i_sw * scale_p,
                )
            else
                pr = p.p_tot_sw * (p.rho_body_frac * p.t_body_frac + (1.0 - p.rho_body_frac * p.t_body_frac) * f)
                return SVector{9, Float64}(rho, ux, 0.0, 0.0, dbx, dby, dbz, pr, pr)
            end
        end,
    )

    tag = "mhd_$(case_name)"
    csv_path = joinpath(p.out_dir, "timeseries_$(tag).csv")
    snap_path = joinpath(p.out_dir, "snapshot_$(tag).bin")
    frame_dir = p.snap_every_t > 0.0 ? joinpath(p.out_dir, "frames_$(tag)") : ""
    !isempty(frame_dir) && mkpath(frame_dir)

    io_csv = open(csv_path, "w")
    println(
        io_csv,
        "step,t,dt,max_ni_norm,rms_Epar_shell,max_Epar_shell,max_div_b,x_bs,x_mp,E_B,E_tot,wall_s",
    )

    step_times = Float64[]
    rows = NamedTuple[]
    last_diag = nothing
    failed_step = 0
    next_diag_t = p.diag_every_t
    next_snap_t = p.snap_every_t > 0.0 ? p.snap_every_t : Inf
    snap_idx = 0

    function _record!(wall_s::Float64)
        diag = _compute_mhd_diagnostics(solver, p, hall_factor, eta_res)
        last_diag = diag
        tots = compute_totals(solver)
        row = (
            step = solver.step,
            t = solver.time,
            dt = solver.dt,
            max_ni_norm = diag.max_ni_norm,
            rms_Epar_shell = diag.rms_Epar_shell,
            max_Epar_shell = diag.max_Epar_shell,
            max_div_b = tots.max_div_b,
            x_bs = diag.x_bs,
            x_mp = diag.x_mp,
            E_B = tots.b_energy,
            E_tot = tots.total_energy,
            wall_s = wall_s,
        )
        push!(rows, row)
        @printf(
            io_csv,
            "%d,%.6f,%.6e,%.8e,%.8e,%.8e,%.8e,%.4f,%.4f,%.8e,%.8e,%.4f\n",
            row.step, row.t, row.dt, row.max_ni_norm, row.rms_Epar_shell,
            row.max_Epar_shell, row.max_div_b, row.x_bs, row.x_mp,
            row.E_B, row.E_tot, row.wall_s,
        )
        flush(io_csv)
        return row
    end

    r0 = _record!(0.0)
    if !isempty(frame_dir)
        _write_magnetosphere_snapshot_bin(
            joinpath(frame_dir, @sprintf("snap_%04d.bin", snap_idx)),
            last_diag.xr, last_diag.yr, last_diag.ni_norm, last_diag.ne_norm,
            last_diag.rhoq_norm, last_diag.epar_norm, last_diag.bx, last_diag.by,
            last_diag.bz, last_diag.ex, last_diag.ey, last_diag.ez,
            p.R_body, p.R_collar,
        )
        snap_idx += 1
    end
    @printf(
        "[%s] step %4d (t=%.3f): max_ni=%.2f rms_Ep=%.3e x_bs=%.2f x_mp=%.2f\n",
        tag, r0.step, r0.t, r0.max_ni_norm, r0.rms_Epar_shell, r0.x_bs, r0.x_mp,
    )
    flush(stdout)

    while solver.time < p.t_end - 1.0e-12 && (p.max_steps <= 0 || solver.step < p.max_steps)
        t0 = time()
        dt_rem = p.t_end - solver.time
        dt_step = min(solver.dt, dt_rem)
        step!(solver; dt = dt_step)
        dt_wall = time() - t0
        push!(step_times, dt_wall)

        tots_chk = compute_totals(solver)
        if !isfinite(tots_chk.mass) || !isfinite(tots_chk.total_energy)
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
                "[%s] step %4d (t=%.3f, dt=%.3e): max_ni=%.2f rms_Ep=%.3e x_bs=%.2f x_mp=%.2f (%.3fs)\n",
                tag, rk.step, rk.t, rk.dt, rk.max_ni_norm, rk.rms_Epar_shell, rk.x_bs, rk.x_mp, dt_wall,
            )
            flush(stdout)
        elseif do_snap
            last_diag = _compute_mhd_diagnostics(solver, p, hall_factor, eta_res)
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
        total_s = sum(step_times),
        max_ni = rows[end].max_ni_norm,
        rms_Ep = rows[end].rms_Epar_shell,
        x_bs = rows[end].x_bs,
        x_mp = rows[end].x_mp,
    )
end

function main()
    !AMReX.amrex_initialized() && AMReX.amrex_init(false)
    try
        p = _load_magnetosphere_params()
        cases_str = get(ENV, "CASES", "ideal,hall_pe")
        cases = filter(!isempty, strip.(split(cases_str, ",")))

        @printf("=== Scaled 2D Global Magnetosphere (Single-Fluid MHD) ===\n")
        @printf(
            "Grid %dx%d (dx=%.2f), R_mp=%.1f, R_body=%.1f, M_A=%.2f, beta_i=%.2f, beta_e=%.2f, t_end=%.2f, y_bc=%s\n",
            p.nx, p.ny, p.dx, p.R_mp_init, p.R_body, p.u_sw, p.beta_i, p.beta_e, p.t_end, p.y_bc,
        )
        @printf("Output directory: %s\n\n", p.out_dir)

        summaries = NamedTuple[]
        for c in cases
            push!(summaries, run_mhd_case(String(c), p))
            GC.gc()
        end

        println("\n=== Single-Fluid MHD Summary ===")
        @printf(
            "%-16s | %5s | %6s | %7s | %6s | %9s | %7s | %7s\n",
            "case", "steps", "t_end", "ms/step", "max_ni", "rms_Ep", "x_bs", "x_mp",
        )
        for s in summaries
            @printf(
                "%-16s | %5d | %6.2f | %7.2f | %6.2f | %9.3e | %7.2f | %7.2f\n",
                s.case, s.steps, s.t_final, 1.0e3 * s.steady_s, s.max_ni, s.rms_Ep, s.x_bs, s.x_mp,
            )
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
