using Krylov

@testset "Phase 3: MultiIon, FiveMoment, Semi-Implicit, Implicit, Diagnostics, PARAM.in & FLEKS Coupling" begin
    @testset "MultiIonPeEq (2-fluid H+ / O+ + Pe)" begin
        grid = FluidGrid(GridConfig(n_cells = (24, 1, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0), is_periodic = (true, true, true)))
        phys = MultiIonPhysics(MultiIonPeEq; mass_ion = (1.0, 16.0), charge_ion = (1.0, 1.0), collision_rate = 0.05)
        scfg = SolverConfig(n_order = 2, flux = FLUX_RUSANOV, limiter = LIMITER_MC, n_stage = 2, is_half_step = true, cfl = 0.4)
        solver = FluidSolver(grid, phys; solver_cfg = scfg)
        init_state!(
            solver, (x, y, z) -> begin
                s = 0.05 * sin(2π * x)
                SVector{14, Float64}(
                    0.8, 0.1, s, 0.0, 0.2,
                    0.2, 0.1, -s, 0.0, 0.05,
                    1.0, s, 0.0,
                    0.15,
                )
            end
        )
        m0 = compute_totals(solver).mass
        run!(solver; max_steps = 6)
        m1 = compute_totals(solver).mass
        @test isapprox(m1, m0; rtol = 1.0e-11)
    end

    @testset "FiveMomentEq{2} (Ion + Electron + Maxwell + Point-Implicit)" begin
        grid = FluidGrid(GridConfig(n_cells = (24, 1, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0), is_periodic = (true, true, true)))
        phys = FiveMomentPhysics(FiveMomentEq{2}; q_over_m = (1.0, -25.0), c_light = 5.0)
        scfg = SolverConfig(n_order = 2, flux = FLUX_RUSANOV, limiter = LIMITER_MINMOD, n_stage = 2, is_half_step = true, cfl = 0.4)
        solver = FluidSolver(grid, phys; solver_cfg = scfg)
        init_state!(
            solver, (x, y, z) -> begin
                ey = 0.05 * sin(2π * x)
                bz = 0.05 * sin(2π * x) / 5.0
                SVector{18, Float64}(
                    1.0, 0.0, 0.0, 0.0, 0.1,
                    0.04, 0.0, 0.0, 0.0, 0.1,
                    0.0, 0.0, bz,
                    0.0, ey, 0.0,
                    0.0, 0.0,
                )
            end
        )
        m0 = compute_totals(solver).mass
        run!(solver; max_steps = 6)
        m1 = compute_totals(solver).mass
        @test isapprox(m1, m0; rtol = 1.0e-11)
    end

    @testset "Semi-Implicit Resistivity (Analytic Magnetic Diffusion Decay)" begin
        eta = 0.1
        grid = FluidGrid(GridConfig(n_cells = (32, 1, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0), is_periodic = (true, true, true)))
        phys = MhdPhysics(MhdEq; eta_resist = eta)
        scfg = SolverConfig(use_semi_implicit = true, semi_impl_coeff = 0.5, semi_tol = 1.0e-8)
        solver = FluidSolver(grid, phys; solver_cfg = scfg)
        init_state!(solver, (x, y, z) -> SVector{8, Float64}(1.0, 0.0, 0.0, 0.0, 0.0, sin(2π * x), 0.0, 1.0))

        # Take 10 pure semi-implicit diffusion steps (Crank-Nicolson theta=0.5)
        dt = 0.02
        for _ in 1:10
            res = advance_semi_implicit_resistivity!(solver, dt)
            @test res.converged
        end
        t_tot = 10 * dt
        expected_amp = exp(-eta * (2π)^2 * t_tot)
        max_by = 0.0
        AMReX.each_fab(solver.state_new[1]) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx
                max_by = max(max_by, abs(arr[i, j, k, iBy(MhdEq)]))
            end
        end
        @test isapprox(max_by, expected_amp; rtol = 0.04)
    end

    @testset "Fully Implicit Backward-Euler Newton-GMRES (Large CFL)" begin
        grid = FluidGrid(GridConfig(n_cells = (16, 1, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0), is_periodic = (true, true, true)))
        phys = ScalarPhysics(velocity = (1.0, 0.0, 0.0))
        scfg = SolverConfig(n_order = 1, use_implicit = true, impl_coeff = 1.0, impl_tol = 1.0e-7, max_iter_newton = 3)
        solver = FluidSolver(grid, phys; solver_cfg = scfg)
        init_state!(solver, ScalarAdvectionIC(kind = :sine, amplitude = 1.0))
        m0 = compute_totals(solver).mass
        # Explicit CFL=1 would be dt = 1/16 = 0.0625; take CFL=4 (dt = 0.25) implicitly!
        res = advance_implicit!(solver, 0.25)
        @test res.converged
        m1 = compute_totals(solver).mass
        @test isapprox(m1, m0; atol = 1.0e-10)
    end

    @testset "Diagnostics: Satellite Sample, GroundMag, Field-Line Trace & SolarWindTable" begin
        grid = FluidGrid(GridConfig(n_cells = (16, 16, 1), prob_lo = (-4.0, -4.0, 0.0), prob_hi = (4.0, 4.0, 1.0), is_periodic = (true, true, true)))
        phys = MhdPhysics(MhdEq; use_b0 = true, dipole_moment = (0.0, 0.0, -1.0))
        solver = FluidSolver(grid, phys)
        init_state!(solver, (x, y, z) -> SVector{8, Float64}(1.0 + 0.1 * x, 0.0, 0.0, 0.0, 0.0, 0.1 * sin(x), 0.0, 1.0))

        val = sample_point(solver, (1.0, 0.0, 0.0))
        @test isapprox(val[iRho(MhdEq)], 1.1; atol = 0.05)

        db = compute_ground_mag(solver, (0.0, 0.0, 0.0); r_min = 0.5)
        @test all(isfinite, db)

        pts = trace_field_line(solver, (2.0, 0.0, 0.0); ds = 0.2, max_steps = 10)
        @test length(pts) >= 2

        sw = SolarWindTable([0.0, 10.0], [SVector{8, Float64}(1, 0, 0, 0, 0, 0, 1, 1), SVector{8, Float64}(2, 0, 0, 0, 0, 0, -1, 2)])
        s_mid = sw(0.0, 0.0, 0.0, 5.0)
        @test isapprox(s_mid[1], 1.5; atol = 1.0e-14)
        @test isapprox(s_mid[7], 0.0; atol = 1.0e-14)

        # M1B regressions: read_solar_wind_file T[K] default & temp_is_pressure=true, plus MultiIonEq AMR subcycling
        mktempdir() do swdir
            swpath = joinpath(swdir, "sw.dat")
            write(swpath, "#START\n0.0 0.0 0.0 -5.0 -400.0 0.0 0.0 5.0 1.0e5\n10.0 0.0 0.0 5.0 -400.0 0.0 0.0 5.0 2.0e5\n")
            u_sw = PlanetaryMhdUnits()
            p_sw = MhdPhysics(MhdEq)
            tbl_T = read_solar_wind_file(swpath, p_sw, u_sw)
            @test length(tbl_T.times) == 2
            p_si_expected = 5.0e6 * LingXiaoFluid._KB_SI * 1.0e5
            @test to_physical(u_sw, cons_to_prim(p_sw, tbl_T.states[1])[iP(MhdEq)], :pressure) ≈ p_si_expected rtol = 1.0e-10
            tbl_P = read_solar_wind_file(swpath, p_sw, u_sw; temp_is_pressure = true)
            @test to_physical(u_sw, cons_to_prim(p_sw, tbl_P.states[1])[iP(MhdEq)], :pressure) ≈ 1.0e5 rtol = 1.0e-10
        end

        g_mi_sub = FluidGrid(
            GridConfig(
                n_cells = (16, 16, 1),
                prob_lo = (-4.0, -4.0, 0.0), prob_hi = (4.0, 4.0, 1.0),
                is_periodic = (true, true, true), max_level = 1, max_grid_size = 8,
            );
            refine_shapes = AbstractGeoShape[BoxShape((-2.0, -2.0, -1.0), (2.0, 2.0, 2.0))],
        )
        s_mi_sub = FluidSolver(
            g_mi_sub, MultiIonPhysics(MultiIonPeEq);
            solver_cfg = SolverConfig(n_order = 2, flux = FLUX_RUSANOV, limiter = LIMITER_MC, n_stage = 2, is_half_step = true, cfl = 0.35, use_subcycling = true),
        )
        init_state!(
            s_mi_sub, (x, y, z) -> SVector{14, Float64}(
                0.8, 0.2, 0.05 * sin(π * x / 4.0), 0.0, 0.2,
                0.2, 0.2, -0.05 * sin(π * x / 4.0), 0.0, 0.05,
                1.0, 0.0, 0.0, 0.1,
            ),
        )
        m_mi0 = compute_totals(s_mi_sub).mass
        run!(s_mi_sub; max_steps = 2)
        @test isapprox(compute_totals(s_mi_sub).mass, m_mi0; rtol = 1.0e-10)

        # MultiIonEq (with split B0) and FiveMomentEq diagnostics + ScalarEq rejection
        g_multi = FluidGrid(
            GridConfig(
                n_cells = (16, 16, 1),
                prob_lo = (-4.0, -4.0, 0.0), prob_hi = (4.0, 4.0, 1.0),
                is_periodic = (true, true, true), max_grid_size = 8,
            )
        )
        s_mi = FluidSolver(g_multi, MultiIonPhysics(MultiIon2Eq; use_b0 = true, dipole_moment = (0.0, 0.0, -1.0)))
        init_state!(
            s_mi, (x, y, z) -> SVector{13, Float64}(
                1.0, 0.0, 0.0, 0.0, 0.4,
                0.5, 0.0, 0.0, 0.0, 0.2,
                0.0, 0.2 * sin(π * x / 4.0), 0.0,
            )
        )
        db_mi = compute_ground_mag(s_mi, (0.5, 0.5, 0.5); r_min = 0.5)
        @test all(isfinite, db_mi) && hypot(db_mi[1], db_mi[2]) > 1.0e-4
        pts_mi = trace_field_line(s_mi, (2.0, 0.0, 0.5); ds = 0.1, max_steps = 5)
        @test length(pts_mi) == 6

        s_5m = FluidSolver(g_multi, FiveMomentPhysics(FiveMomentEq{2}; q_over_m = (1.0, -25.0), c_light = 5.0))
        init_state!(
            s_5m, (x, y, z) -> SVector{18, Float64}(
                1.0, 0.0, 0.0, 0.0, 0.4,
                0.04, 0.0, 0.0, 0.0, 0.3,
                0.5, 0.2 * sin(π * x / 4.0), 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0,
            )
        )
        db_5m = compute_ground_mag(s_5m, (0.5, 0.5, 0.5); r_min = 0.5)
        @test all(isfinite, db_5m) && hypot(db_5m[1], db_5m[2]) > 1.0e-4
        pts_5m = trace_field_line(s_5m, (-3.9, 0.0, 0.5); ds = 0.2, max_steps = 5)
        @test length(pts_5m) == 6

        s_sc = FluidSolver(FluidGrid(GridConfig(n_cells = (8, 8, 1), is_periodic = (true, true, true))), ScalarPhysics())
        @test_throws MethodError compute_ground_mag(s_sc, (0.5, 0.5, 0.5))
        @test_throws MethodError trace_field_line(s_sc, (0.5, 0.5, 0.5))
    end

    @testset "PARAM.in Reader (C++ FLX mag_bench.in Parity)" begin
        mag_in = get(ENV, "FLX_MAG_BENCH_IN", "")
        if !isempty(mag_in) && isfile(mag_in)
            pc = read_param_in(mag_in)
            @test pc.solver_cfg.flux == FLUX_LINDE
            @test pc.solver_cfg.limiter == LIMITER_MC3
            @test pc.grid_cfg.use_body
            @test pc.grid_cfg.body_radius > 0.0
        end
    end

    @testset "Native Julia LingXiaoPIC.jl Shared-Grid Coupling" begin
        gcfg = GridConfig(n_cells = (16, 16, 1), prob_lo = (-4.0, -4.0, 0.0), prob_hi = (4.0, 4.0, 1.0), is_periodic = (true, true, true))
        grid = FluidGrid(gcfg)
        # Wrap the exact same AMReX.AmrCore in a second FluidGrid (same pattern as PICGrid(grid.amr))
        grid_shared = FluidGrid(grid.amr, gcfg)
        mark_pic_region!(grid_shared, AbstractGeoShape[BoxShape((-1.0, -1.0, -1.0), (1.0, 1.0, 2.0))]; buffer_width = 0.5)

        n_pic = 0
        AMReX.each_fab(grid_shared.cell_status[1]) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx
                Bit.is_pic_active(arr[i, j, k, 1]) && (n_pic += 1)
            end
        end
        @test n_pic > 0

        phys = MhdPhysics(MhdEq)
        solver = FluidSolver(grid_shared, phys)
        init_state!(solver, (x, y, z) -> SVector{8, Float64}(1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 1.0, 0.2))

        pic_B = allocate_cell_mf(grid_shared, 0, 3, 1)
        pic_M = allocate_cell_mf(grid_shared, 0, 5, 1)
        extract_pic_coupling_state!(pic_B, pic_M, solver, 0)
        AMReX.set_val_comp!(pic_M, 2.0, 0, 1, 0) # pretend PIC doubled density inside PIC box
        inject_pic_feedback!(solver, pic_B, pic_M, 0; alpha = 1.0)
        center_val = sample_point(solver, (0.0, 0.0, 0.0))
        @test isapprox(center_val[iRho(MhdEq)], 2.0; atol = 1.0e-12)

        # Zero-allocation guarantees for coupling utilities
        tup_pic = (BoxShape((-1.0, -1.0, -1.0), (1.0, 1.0, 2.0)),)
        mark_pic_region!(grid_shared, tup_pic; buffer_width = 0.5)
        @test (@allocated mark_pic_region!(grid_shared, tup_pic; buffer_width = 0.5)) == 0
        if Threads.nthreads() == 1
            @test (@allocated extract_pic_coupling_state!(pic_B, pic_M, solver, 0)) == 0
            @test (@allocated inject_pic_feedback!(solver, pic_B, pic_M, 0; alpha = 1.0)) == 0
        else
            solver_ser = FluidSolver(grid_shared, phys; solver_cfg = SolverConfig(use_threading = false))
            init_state!(solver_ser, (x, y, z) -> SVector{8, Float64}(1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 1.0, 0.2))
            extract_pic_coupling_state!(pic_B, pic_M, solver_ser, 0)
            inject_pic_feedback!(solver_ser, pic_B, pic_M, 0; alpha = 1.0)
            @test (@allocated extract_pic_coupling_state!(pic_B, pic_M, solver_ser, 0)) == 0
            @test (@allocated inject_pic_feedback!(solver_ser, pic_B, pic_M, 0; alpha = 1.0)) == 0
        end
    end

    @testset "Hall MHD Whistler Dispersion, Resistivity Models & MLMG Semi-Implicit" begin
        # 1. Hall MHD whistler dispersion relation test (1D periodic)
        rho0 = 1.0; bx0 = 1.0; p0 = 1.0; di = 0.25; k_w = 2π; amp = 1.0e-3
        half_w = 0.5 * di * k_w^2 * bx0 / rho0
        omega_exact = half_w + sqrt(half_w^2 + k_w^2 * bx0^2 / rho0)
        v_amp = (k_w * bx0 / (rho0 * omega_exact)) * amp

        g_wh = FluidGrid(
            GridConfig(
                n_cells = (64, 1, 1),
                prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0),
                is_periodic = (true, true, true), max_grid_size = 64,
            )
        )
        phys_wh = MhdPhysics(MhdEq; gamma = 5.0 / 3.0, use_hall = true, hall_factor = di)
        scfg_wh = SolverConfig(
            n_order = 2, flux = FLUX_HLLD, limiter = LIMITER_MC3,
            n_stage = 3, is_half_step = false, cfl = 0.3,
        )
        s_wh = FluidSolver(g_wh, phys_wh; solver_cfg = scfg_wh)
        init_state!(
            s_wh, (x, y, z) -> SVector{8, Float64}(
                rho0,
                0.0, -v_amp * cos(k_w * x), v_amp * sin(k_w * x),
                bx0, amp * cos(k_w * x), -amp * sin(k_w * x),
                p0,
            ),
        )
        run!(s_wh; t_end = 0.03)
        plo_w = AMReX.prob_lo(g_wh, 0); dx_w = AMReX.cell_size(g_wh, 0)
        c_cos = 0.0; c_sin = 0.0
        AMReX.each_fab(s_wh.state_new[1]; tiling = false) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx
                xc, _, _ = cell_center(plo_w, dx_w, i, j, k)
                by_v = arr[i, j, k, iBy(MhdEq)]
                bz_v = arr[i, j, k, iBz(MhdEq)]
                # Re( (By - i Bz) * exp(-i k x) ) = By cos(kx) - Bz sin(kx) = amp cos(omega t)
                # Im( (By - i Bz) * exp(-i k x) ) = -By sin(kx) - Bz cos(kx) = amp sin(omega t)
                c_cos += (by_v * cos(k_w * xc) - bz_v * sin(k_w * xc)) * dx_w[1]
                c_sin += (-by_v * sin(k_w * xc) - bz_v * cos(k_w * xc)) * dx_w[1]
            end
        end
        omega_num = atan(-c_sin, c_cos) / s_wh.time
        @test omega_num > k_w * bx0 / sqrt(rho0) # strictly faster than ideal Alfven frequency
        @test isapprox(omega_num, omega_exact; rtol = 0.05)

        # 1b. Hall whistler dissipation honors solver.limiter (WENOZ5 preserves force-free Jz peak vs MC3)
        let nx = 4, ny = 64, Lx = 0.625, Ly = 10.0, Bg = 0.3
            dx = Lx / nx; dy = Ly / ny
            phys_ff = MhdPhysics(MhdHypPeEq; gamma = 5.0 / 3.0, speed_hyp = 4.0, use_hall = true, hall_factor = 1.0)
            bc_ff = BCConfig(ylo = BC_REFLECT, yhi = BC_REFLECT)
            init_ff = (x, y, z) -> begin
                sech = abs(y) > 40.0 ? 0.0 : inv(cosh(y))
                SVector{10, Float64}(1.0, 0.0, 0.0, 0.0, tanh(y), 0.0, sqrt(Bg * Bg + sech * sech), 0.0, 0.05, 0.25)
            end
            function _run_1d_hall_ff(lim, ng)
                g_ff = FluidGrid(
                    GridConfig(
                        n_cells = (nx, ny, 1),
                        prob_lo = (-0.5 * Lx, -0.5 * Ly, -0.5 * dx),
                        prob_hi = (0.5 * Lx, 0.5 * Ly, 0.5 * dx),
                        is_periodic = (true, false, true),
                        n_ghost = ng,
                    )
                )
                scfg_ff = SolverConfig(
                    n_order = 2, flux = FLUX_HLLD, limiter = lim,
                    n_stage = 2, is_half_step = true, cfl = 0.35, use_fofc = true,
                )
                s_ff = FluidSolver(g_ff, phys_ff; solver_cfg = scfg_ff, bc_cfg = bc_ff)
                init_state!(s_ff, init_ff)
                e0 = compute_totals(s_ff).total_energy
                run!(s_ff; t_end = 2.0)
                ef = compute_totals(s_ff).total_energy
                bx = zeros(nx, ny)
                AMReX.each_fab(s_ff.state_new[1]; tiling = false) do _, vbx, arr
                    rx, ry, _ = AMReX.bounds(vbx)
                    for j in ry, i in rx
                        bx[i + 1, j + 1] = arr[i, j, 0, iBx(MhdHypPeEq)]
                    end
                end
                max_jz = maximum(abs((bx[i, j + 1] - bx[i, j - 1]) / (2.0 * dy)) for j in 2:(ny - 1), i in 1:nx)
                return max_jz, abs(ef - e0) / e0
            end
            jz_mc3, dr_mc3 = _run_1d_hall_ff(LIMITER_MC3, 2)
            jz_w5, dr_w5 = _run_1d_hall_ff(LIMITER_WENOZ5, 3)
            @test jz_w5 > 0.90
            @test jz_w5 > jz_mc3
            @test dr_w5 < 1.0e-3
            @test dr_mc3 < 1.0e-2
        end

        # 2. Resistivity models unit tests & explicit diffusive decay
        u_r = UniformResistivity(0.02)
        s_r = SpitzerResistivity(0.01, 0.1, 0.5)
        a_r = AnomalousResistivity(0.001, 0.05, 2.0)
        @test eval_resistivity(u_r, 1.0, 1.0, 5.0) == 0.02
        @test isapprox(eval_resistivity(s_r, 1.0, 0.25, 0.0), 0.01 * 0.25^(-1.5); rtol = 1.0e-12)
        @test eval_resistivity(s_r, 1.0, 0.01, 0.0) == 0.5 * 0.01 * 2.0 |> x -> min(0.5, 0.01 * 0.1^(-1.5))
        @test eval_resistivity(a_r, 1.0, 1.0, 1.5) == 0.001
        @test isapprox(eval_resistivity(a_r, 1.0, 1.0, 3.0), 0.001 + 0.05 * 0.5; rtol = 1.0e-12)

        g_res = FluidGrid(GridConfig(n_cells = (24, 1, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0), is_periodic = (true, true, true)))
        s_exp_r = FluidSolver(g_res, MhdPhysics(MhdEq; resistivity_model = SpitzerResistivity(0.02, 0.1, 0.2)))
        init_state!(s_exp_r, (x, y, z) -> SVector{8, Float64}(1.0, 0.0, 0.0, 0.0, 0.0, sin(2π * x), 0.0, 1.0))
        b_en0 = compute_totals(s_exp_r).b_energy
        run!(s_exp_r; max_steps = 5)
        @test compute_totals(s_exp_r).b_energy < b_en0

        # 3. Variable-coefficient Semi-Implicit :gmres vs :mlmg (3D 2-level AMR)
        g_ml_cfg = GridConfig(
            n_cells = (8, 8, 8),
            prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0),
            is_periodic = (true, true, true), max_level = 1, max_grid_size = 8, blocking_factor = 4,
        )
        rbox = AbstractGeoShape[BoxShape((0.25, 0.25, 0.25), (0.75, 0.75, 0.75))]
        sp_model = SpitzerResistivity(0.05, 0.1, 1.0)
        ic_diff = (x, y, z) -> SVector{8, Float64}(
            1.0, 0.0, 0.0, 0.0,
            0.0, sin(2π * x) * sin(2π * y), 0.0,
            0.8 + 0.2 * cos(2π * x),
        )

        # Single-level 3D exact comparison :gmres vs :mlmg
        g_3d_gm = FluidGrid(GridConfig(n_cells = (12, 12, 12), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0), is_periodic = (true, true, true), max_grid_size = 12))
        g_3d_ml = FluidGrid(GridConfig(n_cells = (12, 12, 12), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0), is_periodic = (true, true, true), max_grid_size = 12))
        s_gm = FluidSolver(g_3d_gm, MhdPhysics(MhdEq; resistivity_model = sp_model); solver_cfg = SolverConfig(use_semi_implicit = true, semi_impl_solver = :gmres, semi_tol = 1.0e-9))
        s_ml = FluidSolver(g_3d_ml, MhdPhysics(MhdEq; resistivity_model = sp_model); solver_cfg = SolverConfig(use_semi_implicit = true, semi_impl_solver = :mlmg, semi_tol = 1.0e-9))
        init_state!(s_gm, ic_diff); init_state!(s_ml, ic_diff)
        rgm = advance_semi_implicit_resistivity!(s_gm, 0.02)
        rml = advance_semi_implicit_resistivity!(s_ml, 0.02)
        @test rgm.converged && rml.converged
        @test isapprox(compute_totals(s_gm).b_energy, compute_totals(s_ml).b_energy; rtol = 1.0e-5)

        # 2-level AMR MLMG solve
        g_amr_ml = FluidGrid(g_ml_cfg; refine_shapes = rbox)
        s_amr_ml = FluidSolver(g_amr_ml, MhdPhysics(MhdEq; resistivity_model = sp_model); solver_cfg = SolverConfig(use_semi_implicit = true, semi_impl_solver = :mlmg, semi_tol = 1.0e-7))
        init_state!(s_amr_ml, ic_diff)
        be0 = compute_totals(s_amr_ml).b_energy
        res_amr = advance_semi_implicit_resistivity!(s_amr_ml, 0.02)
        @test res_amr.converged
        @test compute_totals(s_amr_ml).b_energy < be0
    end

    @testset "Implicit Upgrades: Block-ILU(0), BDF2 Convergence & Part-Implicit AMR" begin
        # 1. BILU(0) cuts GMRES iterations vs unpreconditioned GMRES on stiff 1D MHD step
        g_bilu1 = FluidGrid(GridConfig(n_cells = (16, 1, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0), is_periodic = (true, true, true)))
        g_bilu2 = FluidGrid(GridConfig(n_cells = (16, 1, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0), is_periodic = (true, true, true)))
        phys_im = MhdPhysics(MhdEq; gamma = 5.0 / 3.0)
        ic_im = (x, y, z) -> SVector{8, Float64}(
            1.0 + 0.05 * sin(2π * x), 0.2, 0.05 * cos(2π * x), 0.0,
            1.0, 0.1 * sin(2π * x), 0.0, 1.0,
        )
        s_no_pre = FluidSolver(g_bilu1, phys_im; solver_cfg = SolverConfig(n_order = 1, use_implicit = true, use_bilu = false, impl_tol = 1.0e-8, impl_max_iter = 200, max_iter_newton = 3))
        s_with_bilu = FluidSolver(g_bilu2, phys_im; solver_cfg = SolverConfig(n_order = 1, use_implicit = true, use_bilu = true, impl_tol = 1.0e-8, impl_max_iter = 200, max_iter_newton = 3))
        init_state!(s_no_pre, ic_im); init_state!(s_with_bilu, ic_im)
        r_no = advance_implicit!(s_no_pre, 0.35)
        r_bi = advance_implicit!(s_with_bilu, 0.35)
        @test r_no.converged && r_bi.converged
        @test r_bi.gmres_iters < r_no.gmres_iters
        @test isapprox(compute_totals(s_with_bilu).total_energy, compute_totals(s_no_pre).total_energy; rtol = 1.0e-6)

        # 2. BDF2 2nd-order temporal accuracy on smooth ODE / linear wave (high spatial resolution)
        errs_bdf2 = Float64[]
        for n_steps in (10, 20)
            t_target = 0.2
            dt_b = t_target / n_steps
            gb = FluidGrid(
                GridConfig(
                    n_cells = (64, 1, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0),
                    is_periodic = (true, true, true), n_ghost = 3, max_grid_size = 64,
                )
            )
            sb = FluidSolver(
                gb, ScalarPhysics(velocity = (1.0, 0.0, 0.0));
                solver_cfg = SolverConfig(n_order = 2, limiter = LIMITER_WENOZ5, use_implicit = true, use_bdf2 = true, use_bilu = true, impl_tol = 1.0e-11, max_iter_newton = 4),
            )
            init_state!(sb, (x, y, z) -> (2.0 + sin(2π * x),))
            # Start step 1 cleanly at analytic solution at t=dt_b or take tiny startup so 2nd order dominates
            for _ in 1:n_steps
                step!(sb; dt = dt_b)
            end
            plo_b = AMReX.prob_lo(gb, 0); dx_b = AMReX.cell_size(gb, 0)
            max_e = 0.0
            AMReX.each_fab(sb.state_new[1]; tiling = false) do _, vbx, arr
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    xc, _, _ = cell_center(plo_b, dx_b, i, j, k)
                    max_e = max(max_e, abs(arr[i, j, k, 1] - (2.0 + sin(2π * (xc - sb.time)))))
                end
            end
            push!(errs_bdf2, max_e)
        end
        @test log2(errs_bdf2[1] / errs_bdf2[2]) >= 1.8

        # 3. Part-Implicit on 2-level AMR grid (solves only stiff/selected subset cleanly)
        gp = FluidGrid(
            GridConfig(n_cells = (16, 1, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0), is_periodic = (true, true, true), max_level = 1, max_grid_size = 8, blocking_factor = 4);
            refine_shapes = AbstractGeoShape[BoxShape((0.25, -1.0, -1.0), (0.75, 2.0, 2.0))],
        )
        sp_part = FluidSolver(
            gp, ScalarPhysics(velocity = (1.0, 0.0, 0.0));
            solver_cfg = SolverConfig(
                n_order = 1, limiter = LIMITER_MINMOD, cfl = 0.8,
                use_implicit = true, use_part_implicit = true, use_bilu = true,
                implicit_fn = (x, y, z) -> (0.25 <= x <= 0.75),
                impl_tol = 1.0e-8,
            ),
        )
        init_state!(sp_part, ScalarAdvectionIC(kind = :sine, amplitude = 1.0))
        m_p0 = compute_totals(sp_part).mass
        # dt = 0.04: explicit CFL on coarse (dx=1/16) is 0.64 <= 0.8, fine (dx=1/32) is 1.28 > 0.8
        res_p = advance_implicit!(sp_part, 0.04)
        @test res_p.converged
        @test 0 < res_p.n_impl_cells < 24 # strictly partial subset of active leaf cells
        @test isapprox(compute_totals(sp_part).mass, m_p0; atol = 0.01)
    end

    @testset "Conflicting solver options are rejected" begin
        gcfg(max_level) = GridConfig(n_cells = (8, 8, 1), max_level = max_level)
        g1, g2 = FluidGrid(gcfg(0)), FluidGrid(gcfg(1))
        build(g; kw...) = FluidSolver(g, MhdPhysics(MhdEq); solver_cfg = SolverConfig(; kw...))
        @test_throws "mutually exclusive" build(g1; use_implicit = true, use_semi_implicit = true)
        @test_throws "does not support use_ct" build(g1; use_implicit = true, use_ct = true)
        @test_throws "use_semi_implicit does not support use_ct" build(g1; use_ct = true, use_semi_implicit = true)
        @test_throws "requires use_implicit" build(g1; use_part_implicit = true)
        @test_throws "skip the resistivity solve" build(g2; use_semi_implicit = true, use_subcycling = true)
        @test build(g1; use_semi_implicit = true, use_subcycling = true) isa FluidSolver

        spitzer = SpitzerResistivity(; eta0 = 0.02)
        @test_throws "conflicts with" MhdPhysics(MhdEq; eta_resist = 0.01, resistivity_model = spitzer)
        @test MhdPhysics(MhdEq; resistivity_model = spitzer).eta_resist == 0.02
        @test MhdPhysics(MhdEq; eta_resist = 0.02, resistivity_model = spitzer).eta_resist == 0.02
    end

    @testset "Expanded PARAM.in Reader Keywords" begin
        mktempdir() do pdir
            pin = joinpath(pdir, "PARAM.in")
            write(
                pin, """
                #GRID
                4                       nRootBlockX
                4                       nRootBlockY
                1                       nRootBlockZ
                -2.0                    xMin
                2.0                     xMax
                -2.0                    yMin
                2.0                     yMax
                0.0                     zMin
                1.0                     zMax

                #SCHEME
                2                       nOrder
                HLLD                    TypeFlux
                wenoz5                  TypeLimiter
                1.5                     LimiterBeta

                #CONSTRAINEDTRANSPORT
                T                       UseCT

                #RESISTIVITYMODEL
                spitzer                 TypeResistivity
                0.015                   eta0
                1.0e-3                  Tfloor
                0.5                     etaMax

                #HALLRESISTIVITY
                T                       UseHall
                0.35                    HallFactor

                #SEMIIMPLICIT
                T                       UseSemiImplicit
                0.5                     SemiImplCoeff
                mlmg                    TypeSolver
                1.0e-6                  Tolerance
                80                      MaxIter

                #IMPLICIT
                T                       UseImplicit
                T                       UsePartImplicit
                T                       UseBDF2
                T                       UseBILU
                0.5                     ImplCoeff
                50.0                    CflImpl

                #AMR
                2                       MaxLevel
                5                       RegridInterval
                0.15                    GradThreshold
                1.5                     CurlBThreshold

                #AMRREGION
                inner                   NameRegion
                box                     TypeRegion
                -1.0
                -1.0
                -1.0
                1.0
                1.0
                1.0
                """,
            )
            pc = @test_logs (:warn, r"CflImpl") match_mode = :any read_param_in(pin)
            @test pc.grid_cfg.n_ghost == 3 # auto-adjusted for WenoZ5
            @test pc.grid_cfg.max_level == 2
            @test pc.solver_cfg.limiter == LIMITER_WENOZ5
            @test pc.solver_cfg.use_ct
            @test pc.solver_cfg.use_semi_implicit
            @test pc.solver_cfg.semi_impl_solver == :mlmg
            @test pc.solver_cfg.semi_impl_coeff ≈ 0.5
            @test pc.solver_cfg.use_implicit && pc.solver_cfg.use_part_implicit && pc.solver_cfg.use_bdf2 && pc.solver_cfg.use_bilu
            @test pc.resistivity_model isa SpitzerResistivity
            @test pc.use_hall && pc.hall_factor ≈ 0.35
            @test pc.amr_cfg.regrid_interval == 5
            @test pc.amr_cfg.curl_b_threshold ≈ 1.5
            @test length(pc.amr_cfg.refine_shapes) == 1 && pc.amr_cfg.refine_shapes[1] isa BoxShape
        end
    end
end
