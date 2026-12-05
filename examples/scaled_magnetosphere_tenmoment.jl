# Scaled 2D Global Magnetosphere Benchmark (Two-Fluid 10-Moment Full Pressure-Tensor Maxwell)
#
# Full-pressure-tensor multi-fluid electromagnetic counterpart to
# `LingXiaoPIC.jl/examples/scaled_magnetosphere_implicit.jl` using `TenMomentEq{2}` (Gkeyll
# formulation with exact 3D Rodrigues cyclotron pressure-tensor rotation, SPD-preserving
# HLL/Rusanov fluxes, and local `k0` Hammett-Perkins heat-flux relaxation) with split
# `LineDipole2D` and shielded δB.
#
# Supported cases (`CASES` env var, comma-separated):
#   - `ten_moment`:        k0 = (1.0, 5.0) (~ 1/d_i, 1/d_e)
#   - `ten_moment_k0_low`: k0 = (0.2, 1.0) (weaker collisionless Landau damping)
#
# Run standalone:
#   julia --project=LingXiaoFluid.jl LingXiaoFluid.jl/examples/scaled_magnetosphere_tenmoment.jl

include(joinpath(@__DIR__, "_magnetosphere_common.jl"))

function _compute_tenmoment_diagnostics(
        solver::FluidSolver{TenMomentEq{2}}, p::_MagnetosphereParams, mi_over_me::Float64,
    )
    Eq = TenMomentEq{2}
    xr, yr, rho_i = _extract_level0_2d(solver, iFluidRho(Eq, 1))
    (_, _, mx_i) = _extract_level0_2d(solver, iFluidMx(Eq, 1))
    (_, _, pxx_i) = _extract_level0_2d(solver, iFluidPxx(Eq, 1))
    (_, _, pxy_i) = _extract_level0_2d(solver, iFluidPxy(Eq, 1))
    (_, _, pxz_i) = _extract_level0_2d(solver, iFluidPxz(Eq, 1))
    (_, _, pyy_i) = _extract_level0_2d(solver, iFluidPyy(Eq, 1))
    (_, _, pyz_i) = _extract_level0_2d(solver, iFluidPyz(Eq, 1))
    (_, _, pzz_i) = _extract_level0_2d(solver, iFluidPzz(Eq, 1))

    (_, _, rho_e) = _extract_level0_2d(solver, iFluidRho(Eq, 2))
    (_, _, pxx_e) = _extract_level0_2d(solver, iFluidPxx(Eq, 2))
    (_, _, pxy_e) = _extract_level0_2d(solver, iFluidPxy(Eq, 2))
    (_, _, pxz_e) = _extract_level0_2d(solver, iFluidPxz(Eq, 2))
    (_, _, pyy_e) = _extract_level0_2d(solver, iFluidPyy(Eq, 2))
    (_, _, pyz_e) = _extract_level0_2d(solver, iFluidPyz(Eq, 2))
    (_, _, pzz_e) = _extract_level0_2d(solver, iFluidPzz(Eq, 2))

    (_, _, bx1) = _extract_level0_2d(solver, iBx(Eq))
    (_, _, by1) = _extract_level0_2d(solver, iBy(Eq))
    (_, _, bz1) = _extract_level0_2d(solver, iBz(Eq))
    (_, _, ex) = _extract_level0_2d(solver, iEx(Eq))
    (_, _, ey) = _extract_level0_2d(solver, iEy(Eq))
    (_, _, ez) = _extract_level0_2d(solver, iEz(Eq))

    b0x, b0y = _compute_b0_grid(p, xr, yr)
    bx = bx1 .+ b0x
    by = by1 .+ b0y
    bz = bz1

    ni_norm = rho_i
    ne_norm = mi_over_me .* rho_e
    rhoq_norm = ni_norm .- ne_norm
    ux_i = mx_i ./ max.(1.0e-12, rho_i)

    epar_norm, max_ni_norm, rms_Epar_shell, max_Epar_shell = _compute_shell_and_epar(
        xr, yr, ni_norm, bx, by, bz, ex, ey, ez, p.R_body, p.dx, p.E_sw_z,
    )

    r_shell_hi = p.R_body + 3.0 * p.dx
    rq_shell_sq = 0.0
    n_shell = 0
    max_ne_norm = 0.0
    max_agyro_i = 0.0
    max_agyro_e = 0.0
    n_non_spd = 0

    @inbounds for j in eachindex(yr), i in eachindex(xr)
        r = hypot(xr[i], yr[j])
        if r > p.R_body
            ne_norm[i, j] > max_ne_norm && (max_ne_norm = ne_norm[i, j])
            is_spd_pressure(
                pxx_i[i, j], pxy_i[i, j], pxz_i[i, j], pyy_i[i, j], pyz_i[i, j], pzz_i[i, j],
            ) || (n_non_spd += 1)
            is_spd_pressure(
                pxx_e[i, j], pxy_e[i, j], pxz_e[i, j], pyy_e[i, j], pyz_e[i, j], pzz_e[i, j],
            ) || (n_non_spd += 1)

            pi_iso = (pxx_i[i, j] + pyy_i[i, j] + pzz_i[i, j]) / 3.0
            pe_iso = (pxx_e[i, j] + pyy_e[i, j] + pzz_e[i, j]) / 3.0
            dev_i = sqrt(
                (pxx_i[i, j] - pi_iso)^2 + (pyy_i[i, j] - pi_iso)^2 + (pzz_i[i, j] - pi_iso)^2 +
                    2.0 * (pxy_i[i, j]^2 + pxz_i[i, j]^2 + pyz_i[i, j]^2),
            ) / max(1.0e-12, 3.0 * pi_iso)
            dev_e = sqrt(
                (pxx_e[i, j] - pe_iso)^2 + (pyy_e[i, j] - pe_iso)^2 + (pzz_e[i, j] - pe_iso)^2 +
                    2.0 * (pxy_e[i, j]^2 + pxz_e[i, j]^2 + pyz_e[i, j]^2),
            ) / max(1.0e-12, 3.0 * pe_iso)
            dev_i > max_agyro_i && (max_agyro_i = dev_i)
            dev_e > max_agyro_e && (max_agyro_e = dev_e)
        end
        if p.R_body < r <= r_shell_hi
            n_shell += 1
            rq_shell_sq += rhoq_norm[i, j]^2
        end
    end
    rms_rho_q_shell = n_shell > 0 ? sqrt(rq_shell_sq / n_shell) : 0.0
    x_bs, x_mp = _compute_subsolar_metrics(
        xr, yr, ni_norm, ux_i, by, p.R_body, p.imf_sign, p.u_sw,
    )

    return (
        xr = xr, yr = yr,
        ni_norm = ni_norm, ne_norm = ne_norm, rhoq_norm = rhoq_norm,
        epar_norm = epar_norm,
        bx = bx, by = by, bz = bz, ex = ex, ey = ey, ez = ez,
        max_ni_norm = max_ni_norm,
        max_ne_norm = max_ne_norm,
        rms_rho_q_shell = rms_rho_q_shell,
        rms_Epar_shell = rms_Epar_shell,
        max_Epar_shell = max_Epar_shell,
        max_agyro_i = max_agyro_i,
        max_agyro_e = max_agyro_e,
        n_non_spd = n_non_spd,
        x_bs = x_bs, x_mp = x_mp,
    )
end

function run_tenmoment_case(case_name::String, p::_MagnetosphereParams)
    Eq = TenMomentEq{2}
    mi_over_me = parse(Float64, get(ENV, "MI_OVER_ME", "25.0"))
    cfl = parse(Float64, get(ENV, "CFL", "0.35"))
    hyp_decay = parse(Float64, get(ENV, "HYP_DECAY", "0.2"))
    hyp_e_decay = haskey(ENV, "HYP_E_DECAY") ? parse(Float64, ENV["HYP_E_DECAY"]) : hyp_decay
    beta_pi = parse(Float64, get(ENV, "BETA_POINT_IMPL", "0.5"))
    k0_i_def = case_name == "ten_moment_k0_low" ? "0.2" : "1.0"
    k0_e_def = case_name == "ten_moment_k0_low" ? "1.0" : "5.0"
    k0_i = parse(Float64, get(ENV, "K0_I", k0_i_def))
    k0_e = parse(Float64, get(ENV, "K0_E", k0_e_def))
    nu_i = parse(Float64, get(ENV, "NU_ISO_I", "0.0"))
    nu_e = parse(Float64, get(ENV, "NU_ISO_E", "0.0"))

    rho_e_sw = 1.0 / mi_over_me
    bx, by, bz = p.B_imf_vec
    ex, ey, ez = p.E_sw_vec
    rho_b = p.rho_body_frac
    rho_e_b = rho_b * rho_e_sw
    pi_b = rho_b * p.t_body_frac * p.p_i_sw
    pe_b = rho_b * p.t_body_frac * p.p_e_sw

    sw_prim = SVector{28, Float64}(
        1.0, p.u_sw, 0.0, 0.0, p.p_i_sw, 0.0, 0.0, p.p_i_sw, 0.0, p.p_i_sw,
        rho_e_sw, p.u_sw, 0.0, 0.0, p.p_e_sw, 0.0, 0.0, p.p_e_sw, 0.0, p.p_e_sw,
        bx, by, bz, ex, ey, ez, 0.0, 0.0,
    )
    body_prim = SVector{28, Float64}(
        rho_b, 0.0, 0.0, 0.0, pi_b, 0.0, 0.0, pi_b, 0.0, pi_b,
        rho_e_b, 0.0, 0.0, 0.0, pe_b, 0.0, 0.0, pe_b, 0.0, pe_b,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    )

    grid = _build_magnetosphere_grid(p; n_ghost = 2, body_fix_b = false)
    bc_cfg = _build_magnetosphere_bc(p)
    phys = TenMomentPhysics(
        Eq;
        q_over_m = (1.0, -mi_over_me),
        c_light = p.c_light,
        hyp_decay = hyp_decay,
        hyp_e_decay = hyp_e_decay,
        beta_point_impl = beta_pi,
        k0 = (k0_i, k0_e),
        nu_iso = (nu_i, nu_e),
        rho_min = 1.0e-4,
        p_min = 1.0e-5,
        fixed_state = sw_prim,
        body_state = body_prim,
        b0_field = p.b0_model,
    )
    sw_cons = prim_to_cons_state(phys, sw_prim)
    vary_bc = _ShieldedInflowBC(sw_cons, iBx(Eq), p.b0_model)

    scfg = SolverConfig(
        n_order = 2,
        flux = FLUX_LINDE,
        limiter = LIMITER_MC,
        n_stage = 2,
        is_half_step = true,
        cfl = cfl,
        use_fofc = true,
    )
    solver = FluidSolver(grid, phys; solver_cfg = scfg, bc_cfg = bc_cfg, vary_bc_fn = vary_bc)

    init_state!(
        solver, (x, y, z) -> begin
            f = _sw_taper(p, x, y)
            rho_i = p.rho_body_frac + (1.0 - p.rho_body_frac) * f
            rho_e = rho_i * rho_e_sw
            ux = p.u_sw * f
            scale_p = p.rho_body_frac * p.t_body_frac + (1.0 - p.rho_body_frac * p.t_body_frac) * f
            pi_loc = p.p_i_sw * scale_p
            pe_loc = p.p_e_sw * scale_p
            dbx, dby, dbz = _shielded_delta_B(
                x, y, z, p.m_dip, p.B_imf_vec, p.r_shield_1, p.r_shield_2,
            )
            return SVector{28, Float64}(
                rho_i, ux, 0.0, 0.0, pi_loc, 0.0, 0.0, pi_loc, 0.0, pi_loc,
                rho_e, ux, 0.0, 0.0, pe_loc, 0.0, 0.0, pe_loc, 0.0, pe_loc,
                dbx, dby, dbz, 0.0, 0.0, p.E_sw_z * f, 0.0, 0.0,
            )
        end,
    )
    correct_electron_fluid!(solver; correct_efield = true)

    tag = case_name
    csv_path = joinpath(p.out_dir, "timeseries_$(tag).csv")
    snap_path = joinpath(p.out_dir, "snapshot_$(tag).bin")
    frame_dir = p.snap_every_t > 0.0 ? joinpath(p.out_dir, "frames_$(tag)") : ""
    !isempty(frame_dir) && mkpath(frame_dir)

    io_csv = open(csv_path, "w")
    println(
        io_csv,
        "step,t,dt,max_ni_norm,max_ne_norm,rms_rho_q_shell,rms_Epar_shell,max_agyro_i,max_agyro_e,n_non_spd,max_div_b,x_bs,x_mp,E_fluid,E_em,wall_s",
    )

    step_times = Float64[]
    rows = NamedTuple[]
    last_diag = nothing
    failed_step = 0
    next_diag_t = p.diag_every_t
    next_snap_t = p.snap_every_t > 0.0 ? p.snap_every_t : Inf
    snap_idx = 0

    function _record!(wall_s::Float64)
        diag = _compute_tenmoment_diagnostics(solver, p, mi_over_me)
        last_diag = diag
        tots = compute_totals(solver)
        row = (
            step = solver.step,
            t = solver.time,
            dt = solver.dt,
            max_ni_norm = diag.max_ni_norm,
            max_ne_norm = diag.max_ne_norm,
            rms_rho_q_shell = diag.rms_rho_q_shell,
            rms_Epar_shell = diag.rms_Epar_shell,
            max_agyro_i = diag.max_agyro_i,
            max_agyro_e = diag.max_agyro_e,
            n_non_spd = diag.n_non_spd,
            max_div_b = tots.max_div_b,
            x_bs = diag.x_bs,
            x_mp = diag.x_mp,
            E_fluid = tots.fluid_energy,
            E_em = tots.em_energy,
            wall_s = wall_s,
        )
        push!(rows, row)
        @printf(
            io_csv,
            "%d,%.6f,%.6e,%.8e,%.8e,%.8e,%.8e,%.6f,%.6f,%d,%.8e,%.4f,%.4f,%.8e,%.8e,%.4f\n",
            row.step, row.t, row.dt, row.max_ni_norm, row.max_ne_norm,
            row.rms_rho_q_shell, row.rms_Epar_shell, row.max_agyro_i, row.max_agyro_e,
            row.n_non_spd, row.max_div_b, row.x_bs, row.x_mp,
            row.E_fluid, row.E_em, row.wall_s,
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
        "[%s] step %4d (t=%.3f): max_ni=%.2f rms_rq=%.3e rms_Ep=%.3e agyro=(%.3f,%.3f) x_bs=%.2f x_mp=%.2f\n",
        tag, r0.step, r0.t, r0.max_ni_norm, r0.rms_rho_q_shell, r0.rms_Epar_shell,
        r0.max_agyro_i, r0.max_agyro_e, r0.x_bs, r0.x_mp,
    )
    flush(stdout)

    while solver.time < p.t_end - 1.0e-12 && (p.max_steps <= 0 || solver.step < p.max_steps)
        t0 = time()
        dt_step = min(solver.dt, p.t_end - solver.time)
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
                "[%s] step %4d (t=%.3f): max_ni=%.2f rms_rq=%.3e rms_Ep=%.3e agyro=(%.3f,%.3f) spd_bad=%d x_bs=%.2f x_mp=%.2f (%.3fs)\n",
                tag, rk.step, rk.t, rk.max_ni_norm, rk.rms_rho_q_shell, rk.rms_Epar_shell,
                rk.max_agyro_i, rk.max_agyro_e, rk.n_non_spd, rk.x_bs, rk.x_mp, dt_wall,
            )
            flush(stdout)
        elseif do_snap
            last_diag = _compute_tenmoment_diagnostics(solver, p, mi_over_me)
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
        max_ni = rows[end].max_ni_norm,
        rms_rq = rows[end].rms_rho_q_shell,
        rms_Ep = rows[end].rms_Epar_shell,
        n_non_spd = rows[end].n_non_spd,
        x_bs = rows[end].x_bs,
        x_mp = rows[end].x_mp,
    )
end

function main()
    !AMReX.amrex_initialized() && AMReX.amrex_init(false)
    try
        p = _load_magnetosphere_params()
        cases_str = get(ENV, "CASES", "ten_moment")
        cases = filter(!isempty, strip.(split(cases_str, ",")))
        mi_over_me = parse(Float64, get(ENV, "MI_OVER_ME", "25.0"))

        @printf("=== Scaled 2D Global Magnetosphere (Two-Fluid 10-Moment Maxwell) ===\n")
        @printf(
            "Grid %dx%d (dx=%.2f), m_i/m_e=%.1f, v_A/c=%.3f, c=%.2f, t_end=%.2f, y_bc=%s\n",
            p.nx, p.ny, p.dx, mi_over_me, p.va_over_c, p.c_light, p.t_end, p.y_bc,
        )
        @printf("Output directory: %s\n\n", p.out_dir)

        for c in cases
            s = run_tenmoment_case(String(c), p)
            @printf(
                "\nSummary [%s]: steps=%d t=%.2f ms/step=%.2f max_ni=%.2f rms_rq=%.3e rms_Ep=%.3e spd_bad=%d x_bs=%.2f x_mp=%.2f\n",
                s.case, s.steps, s.t_final, 1.0e3 * s.steady_s, s.max_ni, s.rms_rq, s.rms_Ep,
                s.n_non_spd, s.x_bs, s.x_mp,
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
