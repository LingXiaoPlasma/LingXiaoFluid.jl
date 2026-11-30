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
            p_si_expected = 5.0e6 * LingXiaoFluid.KB_SI * 1.0e5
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
        mag_in = "/home/hyzhou/simulation/FLX/tests/benchmark/mag_bench.in"
        if isfile(mag_in)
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
end
