@testset "MHD Physics: Waves, Shocks, Vortex, Blast/FOFC, Extended Eqs, AMR & I/O" begin
    @testset "1D Circularly Polarized Alfven Wave (All 4 Fluxes)" begin
        ic = AlfvenWaveIC(rho0 = 1.0, p0 = 0.1, bx0 = 1.0, amp = 0.1, wavelength = 1.0)
        for flx in (FLUX_RUSANOV, FLUX_LINDE, FLUX_SOKOLOV, FLUX_HLLD)
            grid = FluidGrid(GridConfig(n_cells = (32, 1, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0), is_periodic = (true, true, true)))
            phys = MhdPhysics(MhdEq; gamma = 5.0 / 3.0)
            scfg = SolverConfig(n_order = 2, flux = flx, limiter = LIMITER_MC3, n_stage = 2, is_half_step = true, cfl = 0.5)
            solver = FluidSolver(grid, phys; solver_cfg = scfg)
            init_state!(solver, ic)
            t0 = compute_totals(solver)
            run!(solver; t_end = 1.0)
            t1 = compute_totals(solver)
            @test isapprox(t1.mass, t0.mass; rtol = 1.0e-12)
            @test isapprox(t1.total_energy, t0.total_energy; rtol = 1.0e-4)
            # Check wave returned close to initial profile after 1 Alfven period
            plo = AMReX.prob_lo(grid, 0)
            dx = AMReX.cell_size(grid, 0)
            l1_by = 0.0
            AMReX.each_fab(solver.state_new[1]) do _, vbx, arr
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    xc, yc, zc = cell_center(plo, dx, i, j, k)
                    l1_by += abs(arr[i, j, k, iBy(MhdEq)] - ic(xc, yc, zc)[6]) * dx[1]
                end
            end
            @test l1_by < 0.03
        end
    end

    @testset "1D Brio-Wu Shock Tube (Float BC, SSP-RK3)" begin
        grid = FluidGrid(GridConfig(n_cells = (64, 1, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0), is_periodic = (false, true, true)))
        phys = MhdPhysics(MhdEq; gamma = 2.0)
        scfg = SolverConfig(n_order = 2, flux = FLUX_HLLD, limiter = LIMITER_MINMOD, n_stage = 3, is_half_step = false, cfl = 0.4)
        bc = BCConfig(xlo = BC_FLOAT, xhi = BC_FLOAT)
        solver = FluidSolver(grid, phys; solver_cfg = scfg, bc_cfg = bc)
        init_state!(solver, ShockTubeIC(kind = :brio_wu, x0 = 0.5))
        run!(solver; t_end = 0.05)

        # Verify positivity of density and pressure everywhere
        min_rho = Inf; min_p = Inf
        AMReX.each_fab(solver.state_new[1]) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx
                min_rho = min(min_rho, arr[i, j, k, iRho(MhdEq)])
                min_p = min(min_p, arr[i, j, k, iP(MhdEq)])
            end
        end
        @test min_rho > 0.05
        @test min_p > 0.05
    end

    @testset "2D Orszag-Tang Vortex + Extended MHD Equations" begin
        ot = OrszagTangIC(gamma = 5.0 / 3.0, L = 1.0)
        for Eq in (MhdEq, MhdHypEq, MhdPeEq, MhdAnisoPEq)
            grid = FluidGrid(GridConfig(n_cells = (24, 24, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0), is_periodic = (true, true, true), max_grid_size = 12))
            phys = MhdPhysics(Eq; gamma = 5.0 / 3.0, speed_hyp = 2.0, hyp_decay = 0.2, tau_aniso = 0.5)
            scfg = SolverConfig(n_order = 2, flux = FLUX_LINDE, limiter = LIMITER_MC3, n_stage = 2, is_half_step = true, cfl = 0.4)
            solver = FluidSolver(grid, phys; solver_cfg = scfg)
            init_state!(solver, (x, y, z) -> extend_mhd_prim(Eq, ot(x, y, z)))
            t0 = compute_totals(solver)
            run!(solver; max_steps = 8)
            t1 = compute_totals(solver)
            @test isapprox(t1.mass, t0.mass; rtol = 1.0e-11)
            @test isfinite(t1.total_energy) && t1.total_energy > 0.0
        end
    end

    @testset "2D MHD Blast Wave with FOFC & Dynamic Regrid" begin
        gcfg = GridConfig(
            n_cells = (16, 16, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0),
            is_periodic = (true, true, true), max_level = 1, max_grid_size = 8,
        )
        acfg = AmrConfig(regrid_interval = 4, grad_var = iP(MhdEq), grad_threshold = 0.3)
        grid = FluidGrid(gcfg)
        phys = MhdPhysics(MhdEq; gamma = 5.0 / 3.0, rho_min = 1.0e-6, p_min = 1.0e-6, use_fofc_repair = true)
        scfg = SolverConfig(n_order = 2, flux = FLUX_RUSANOV, limiter = LIMITER_MC, n_stage = 2, is_half_step = true, cfl = 0.35, use_fofc = true)
        solver = FluidSolver(grid, phys; solver_cfg = scfg, amr_cfg = acfg)
        init_state!(solver, MhdBlastIC(p_blast = 10.0, p_bg = 0.1, r_blast = 0.15))
        m0 = compute_totals(solver).mass
        run!(solver; max_steps = 6)
        m1 = compute_totals(solver).mass
        @test isapprox(m1, m0; rtol = 1.0e-10)
        @test n_levels(solver.grid) >= 1
    end

    @testset "2D MHD AMR Subcycling, Split Dipole B0, Body & I/O" begin
        gcfg = GridConfig(
            n_cells = (16, 16, 1), prob_lo = (-4.0, -4.0, 0.0), prob_hi = (4.0, 4.0, 1.0),
            is_periodic = (false, false, true), max_level = 1, max_grid_size = 8,
            use_body = true, body_center = (0.0, 0.0, 0.0), body_radius = 1.0,
        )
        shapes = AbstractGeoShape[BoxShape((-2.0, -2.0, -1.0), (2.0, 2.0, 2.0))]
        grid = FluidGrid(gcfg; refine_shapes = shapes)
        sw = SVector{8, Float64}(1.0, -1.0, 0.0, 0.0, 0.0, 0.0, -0.1, 0.1)
        bs = SVector{8, Float64}(2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2)
        phys = MhdPhysics(
            MhdEq;
            use_b0 = true, dipole_moment = (0.0, 0.0, -0.5),
            use_boris_simple = true, c_light = 5.0,
            body_state = bs, solar_wind = sw,
            rho_min = 1.0e-4, p_min = 1.0e-4,
        )
        bc = BCConfig(xlo = BC_FLOAT, xhi = BC_INFLOW, ylo = BC_FLOAT, yhi = BC_FLOAT)
        scfg = SolverConfig(n_order = 2, flux = FLUX_LINDE, limiter = LIMITER_MC3, n_stage = 2, is_half_step = true, cfl = 0.35, use_subcycling = true)
        solver = FluidSolver(grid, phys; solver_cfg = scfg, bc_cfg = bc)
        init_state!(solver, (x, y, z) -> sw)
        run!(solver; max_steps = 4)
        tot = compute_totals(solver)
        @test isfinite(tot.mass) && tot.mass > 0.0
        @test isfinite(tot.total_energy) && tot.total_energy > 0.0

        # Test IDL .out & AMReX plotfile I/O in a temp directory
        mktempdir() do dir
            idl_path = joinpath(dir, "state.out")
            write_idl_out(solver, idl_path; lev = 0)
            @test isfile(idl_path)
            @test filesize(idl_path) > 100

            plt_path = joinpath(dir, "plt00004")
            write_plotfile(solver, plt_path)
            @test isdir(plt_path)
            @test isfile(joinpath(plt_path, "Header"))

            plt_h5 = joinpath(dir, "plt_h5_00004")
            write_plotfile(solver, plt_h5; hdf5 = true)
            @test isfile(plt_h5 * ".h5") || isdir(plt_h5) || isfile(plt_h5)

            # 2-level AMR checkpoint/restart exact continuation test
            amr_gcfg = GridConfig(
                n_cells = (16, 16, 1),
                prob_lo = (0.0, 0.0, 0.0),
                prob_hi = (1.0, 1.0, 1.0),
                is_periodic = (true, true, true),
                max_level = 1,
                max_grid_size = 8,
                blocking_factor = 4,
            )
            rshape = BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 1.0))
            g_ref = FluidGrid(amr_gcfg; refine_shapes = AbstractGeoShape[rshape])
            s_ref = FluidSolver(g_ref, MhdPhysics(MhdEq); solver_cfg = scfg)
            init_state!(s_ref, OrszagTangIC())
            for _ in 1:4
                step!(s_ref; dt = 0.002)
            end
            tot_ref = compute_totals(s_ref)

            g1 = FluidGrid(amr_gcfg; refine_shapes = AbstractGeoShape[rshape])
            s1 = FluidSolver(g1, MhdPhysics(MhdEq); solver_cfg = scfg)
            init_state!(s1, OrszagTangIC())
            for _ in 1:2
                step!(s1; dt = 0.002)
            end
            chk_dir = joinpath(dir, "fluid_amr_chk")
            save_checkpoint!(s1, chk_dir)
            @test isfile(joinpath(chk_dir, "Header"))
            @test isfile(joinpath(chk_dir, "AMRHierarchy"))

            g2 = FluidGrid(GridConfig(n_cells = (16, 16, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0), is_periodic = (true, true, true), max_level = 1, max_grid_size = 8, blocking_factor = 4))
            s2 = FluidSolver(g2, MhdPhysics(MhdEq); solver_cfg = scfg)
            load_checkpoint!(s2, chk_dir)
            @test n_levels(s2.grid) == n_levels(s1.grid)
            for _ in 1:2
                step!(s2; dt = 0.002)
            end
            tot_rst = compute_totals(s2)
            @test isapprox(tot_rst.mass, tot_ref.mass; rtol = 1.0e-13)
            @test isapprox(tot_rst.total_energy, tot_ref.total_energy; rtol = 1.0e-13)
            @test isapprox(tot_rst.b_energy, tot_ref.b_energy; rtol = 1.0e-13)
            @test s2.step == s_ref.step
            @test isapprox(s2.time, s_ref.time; atol = 1.0e-14)
        end
    end

    @testset "Simple Boris momentum gamma_A^2 transform consistency" begin
        phys_b = MhdPhysics(MhdEq; use_boris_simple = true, c_light = 2.0, gamma = 5 / 3)
        u_init = SVector{8, Float64}(1.0, 0.3, -0.2, 0.1, 0.0, 2.0, 0.0, 0.25)
        u_cons_b = LingXiaoFluid._state_to_conservative(phys_b, u_init, true, (0.0, 0.0, 0.0))
        g2_exp = 1.0 + 4.0 / (2.0^2) # 1 + B^2 / (rho * c^2) = 2.0
        @test u_cons_b[2] ≈ g2_exp * u_init[2]
        @test u_cons_b[3] ≈ g2_exp * u_init[3]
        @test u_cons_b[4] ≈ g2_exp * u_init[4]

        # Zero flux divergence and zero source must preserve the initial state exactly
        zero9 = zero(SVector{9, Float64})
        nfc = LingXiaoFluid.nface_comp(phys_b)
        zero_faces = (zero(SVector{nfc, Float64}), zero(SVector{nfc, Float64}), zero(SVector{nfc, Float64}))
        st = LingXiaoFluid.StageInfo(1, 2, true, false)
        unew, is_bad = LingXiaoFluid.update_cell(
            phys_b, u_init, u_init, zero9,
            zero_faces, zero_faces, (1.0, 1.0, 1.0), (0.0, 0.0, 0.0),
            0.05, st,
        )
        @test !is_bad
        @test isapprox(unew, u_init; atol = 1.0e-14)

        # A flux difference in momentum scales by 1 / gamma_A^2
        rmx = SVector{9, Float64}(0.0, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        unew_f, _ = LingXiaoFluid.update_cell(
            phys_b, u_init, u_init, rmx,
            zero_faces, zero_faces, (1.0, 1.0, 1.0), (0.0, 0.0, 0.0),
            0.1, st,
        )
        @test isapprox(unew_f[2] - u_init[2], 0.1 * 0.4 / g2_exp; rtol = 1.0e-13)
    end
end
