import MagnetostaticsCore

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

    @testset "Physics AMR Taggers (grad_vars, |curl B|, Lohner)" begin
        gcfg = GridConfig(
            n_cells = (16, 16, 1),
            prob_lo = (0.0, 0.0, 0.0),
            prob_hi = (1.0, 1.0, 1.0),
            is_periodic = (true, true, true),
            max_level = 1,
            max_grid_size = 8,
            blocking_factor = 4,
        )
        # Current-sheet profile: constant density and pressure, localized shear in By(x) -> high |curl B| near x=0.5
        sheet_ic = (x, y, z) -> (
            1.0, 0.0, 0.0, 0.0,
            0.0, tanh((x - 0.5) / 0.08), 0.0,
            1.0,
        )

        # 1.grad_vars multi-variable tagging triggers on By even when Rho has grad=0
        s_gv = FluidSolver(
            FluidGrid(gcfg), MhdPhysics(MhdEq);
            amr_cfg = AmrConfig(grad_var = 1, grad_vars = [1, iBy(MhdEq)], grad_threshold = 0.2),
        )
        init_state!(s_gv, sheet_ic)
        @test n_levels(s_gv.grid) == 1
        regrid!(s_gv, 0.0)
        @test n_levels(s_gv.grid) == 2

        # 2. |curl B| current-density tagging alone (huge grad_threshold disables grad tagger)
        s_jb = FluidSolver(
            FluidGrid(gcfg), MhdPhysics(MhdEq);
            amr_cfg = AmrConfig(grad_threshold = 1.0e9, curl_b_threshold = 2.0),
        )
        init_state!(s_jb, sheet_ic)
        regrid!(s_jb, 0.0)
        @test n_levels(s_jb.grid) == 2

        # 3. Lohner normalized second-difference curvature tagging
        s_lh = FluidSolver(
            FluidGrid(gcfg), MhdPhysics(MhdEq);
            amr_cfg = AmrConfig(grad_threshold = 1.0e9, lohner_vars = [iBy(MhdEq)], lohner_threshold = 0.25),
        )
        init_state!(s_lh, sheet_ic)
        regrid!(s_lh, 0.0)
        @test n_levels(s_lh.grid) == 2
    end

    @testset "Constrained Transport (2D OT + 3D 2-level AMR + Subcycling + Regrid)" begin
        # 2D Orszag-Tang with CT
        ot_grid = FluidGrid(
            GridConfig(
                n_cells = (16, 16, 1),
                prob_lo = (0.0, 0.0, 0.0),
                prob_hi = (1.0, 1.0, 1.0),
                is_periodic = (true, true, true),
                max_grid_size = 8,
                blocking_factor = 4,
            )
        )
        ot_scfg = SolverConfig(
            n_order = 2, limiter = LIMITER_MC, flux = FLUX_HLLD,
            n_stage = 2, is_half_step = true, cfl = 0.3, use_ct = true,
        )
        ot_solver = FluidSolver(ot_grid, MhdPhysics(MhdEq; gamma = 5 / 3); solver_cfg = ot_scfg)
        init_state!(ot_solver, OrszagTangIC())
        @test compute_ct_divb_all(ot_solver) < 1.0e-13
        for _ in 1:6
            step!(ot_solver)
        end
        @test compute_ct_divb_all(ot_solver) < 1.0e-13
        tot_ot = compute_totals(ot_solver)
        @test isfinite(tot_ot.total_energy) && tot_ot.b_energy > 0.0

        # 3D 2-level AMR CT from vector potential, testing synced and subcycled stepping + FaceDivFree regrid
        amr3_cfg = GridConfig(
            n_cells = (8, 8, 8),
            prob_lo = (0.0, 0.0, 0.0),
            prob_hi = (1.0, 1.0, 1.0),
            is_periodic = (true, true, true),
            max_level = 1,
            max_grid_size = 8,
            blocking_factor = 4,
        )
        rbox3 = BoxShape((0.25, 0.25, 0.25), (0.75, 0.75, 0.75))
        pot_fn = (x, y, z) -> (
            0.0,
            0.05 * cos(2π * x) * cos(2π * z),
            0.05 * sin(2π * x) * sin(2π * y),
        )
        base_ic3 = (x, y, z) -> (
            1.0 + 0.1 * sin(2π * z),
            0.1 * cos(2π * y), -0.1 * sin(2π * x), 0.05 * sin(2π * z),
            0.0, 0.0, 0.0,
            0.5,
        )

        for do_sub in (false, true)
            g3 = FluidGrid(amr3_cfg; refine_shapes = AbstractGeoShape[rbox3])
            sc3 = SolverConfig(
                n_order = 2, limiter = LIMITER_MINMOD, flux = FLUX_HLLD,
                n_stage = 2, is_half_step = true, cfl = 0.25,
                use_subcycling = do_sub, use_ct = true,
            )
            s3 = FluidSolver(g3, MhdPhysics(MhdEq); solver_cfg = sc3)
            init_state!(s3, base_ic3)
            init_ct_from_potential!(s3, pot_fn)
            @test n_levels(g3) == 2
            @test compute_ct_divb_all(s3) < 1.0e-13
            for _ in 1:4
                step!(s3; dt = 0.01)
            end
            @test compute_ct_divb_all(s3) < 1.0e-13
        end

        # Dynamic regrid with FaceDivFree prolongation preserves div B == 0
        g_dyn = FluidGrid(amr3_cfg)
        s_dyn = FluidSolver(
            g_dyn, MhdPhysics(MhdEq);
            solver_cfg = SolverConfig(n_order = 2, limiter = LIMITER_MC, flux = FLUX_HLLD, cfl = 0.25, use_ct = true),
            amr_cfg = AmrConfig(grad_var = iBy(MhdEq), grad_threshold = 0.05),
        )
        init_state!(s_dyn, base_ic3)
        init_ct_from_potential!(s_dyn, pot_fn)
        @test n_levels(g_dyn) == 1
        step!(s_dyn; dt = 0.01)
        regrid!(s_dyn, s_dyn.time)
        @test n_levels(g_dyn) == 2
        @test compute_ct_divb_all(s_dyn) < 1.0e-13
        step!(s_dyn; dt = 0.01)
        @test compute_ct_divb_all(s_dyn) < 1.0e-13

        # CT checkpoint save/load round-trip preserves face_B and divB == 0
        mktempdir() do ct_dir
            save_checkpoint!(s_dyn, ct_dir)
            g_rst = FluidGrid(amr3_cfg)
            s_rst = FluidSolver(
                g_rst, MhdPhysics(MhdEq);
                solver_cfg = SolverConfig(n_order = 2, limiter = LIMITER_MC, flux = FLUX_HLLD, cfl = 0.25, use_ct = true),
            )
            load_checkpoint!(s_rst, ct_dir)
            @test n_levels(g_rst) == n_levels(g_dyn)
            @test compute_ct_divb_all(s_rst) < 1.0e-13
            @test isapprox(compute_ct_divb_all(s_rst), compute_ct_divb_all(s_dyn); atol = 1.0e-14, rtol = 1.0e-12)
            step!(s_dyn; dt = 0.01)
            step!(s_rst; dt = 0.01)
            @test compute_ct_divb_all(s_rst) < 1.0e-13
            @test isapprox(compute_totals(s_rst).b_energy, compute_totals(s_dyn).b_energy; rtol = 1.0e-13)
        end
    end

    @testset "B0-Split BC_FLOAT & Conducting Body (body_fix_b=false)" begin
        ldip = MagnetostaticsCore.LineDipole2D(SVector(0.0, -400.0); r_min = 1.6, k = 1.0)
        gcfg = GridConfig(
            n_cells = (24, 32, 1),
            prob_lo = (-36.0, -16.0, -0.5),
            prob_hi = (-12.0, 16.0, 0.5),
            is_periodic = (false, false, true),
            max_grid_size = 32,
            n_ghost = 2,
        )
        grid = FluidGrid(gcfg)
        bc = BCConfig(xlo = BC_VARY, xhi = BC_FLOAT, ylo = BC_FLOAT, yhi = BC_FLOAT, zlo = BC_PERIODIC, zhi = BC_PERIODIC)

        # MHD with LineDipole2D: uniform B_tot = (0, -1, 0) must stay exact in BC_FLOAT ghosts & corners
        sw_mhd = SVector{8, Float64}(1.0, 3.5, 0.0, 0.0, 0.0, -1.0, 0.0, 0.5)
        p_mhd = MhdPhysics(MhdEq; use_b0 = true, b0_field = ldip, solar_wind = sw_mhd)
        u_sw_mhd = prim_to_cons_state(p_mhd, sw_mhd)
        vary_mhd = (x, y, z, t) -> begin
            b0 = ldip(x, y, z)
            SVector{8, Float64}(
                u_sw_mhd[1], u_sw_mhd[2], u_sw_mhd[3], u_sw_mhd[4],
                u_sw_mhd[5] - b0[1], u_sw_mhd[6] - b0[2], u_sw_mhd[7] - b0[3], u_sw_mhd[8],
            )
        end
        s_mhd = FluidSolver(grid, p_mhd; solver_cfg = SolverConfig(flux = FLUX_LINDE, limiter = LIMITER_MC3, cfl = 0.35), bc_cfg = bc, vary_bc_fn = vary_mhd)
        init_state!(
            s_mhd, (x, y, z) -> begin
                b0 = ldip(x, y, z)
                SVector{8, Float64}(1.0, 3.5, 0.0, 0.0, -b0[1], -1.0 - b0[2], -b0[3], 0.5)
            end
        )
        plo = AMReX.prob_lo(grid, 0)
        dx = AMReX.cell_size(grid, 0)
        max_btot_err = 0.0
        AMReX.each_fab(s_mhd.state_new[1]) do _, _, arr
            for k in axes(arr, 3), j in axes(arr, 2), i in axes(arr, 1)
                xc, yc, zc = cell_center(plo, dx, i, j, k)
                b0 = ldip(xc, yc, zc)
                err = max(abs(arr[i, j, k, iBx(MhdEq)] + b0[1]), abs(arr[i, j, k, iBy(MhdEq)] + b0[2] + 1.0), abs(arr[i, j, k, iBz(MhdEq)] + b0[3]))
                err > max_btot_err && (max_btot_err = err)
            end
        end
        @test max_btot_err < 1.0e-12
        run!(s_mhd; max_steps = 5)
        max_run_err = 0.0
        AMReX.each_fab(s_mhd.state_new[1]) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx
                xc, yc, zc = cell_center(plo, dx, i, j, k)
                b0 = ldip(xc, yc, zc)
                err = max(abs(arr[i, j, k, iBx(MhdEq)] + b0[1]), abs(arr[i, j, k, iBy(MhdEq)] + b0[2] + 1.0), abs(arr[i, j, k, iBz(MhdEq)] + b0[3]))
                err > max_run_err && (max_run_err = err)
            end
        end
        @test max_run_err < 0.01

        # FiveMoment with LineDipole2D: uniform B_tot = (0, -1, 0) preserved across BC_FLOAT + steps
        Eq5 = FiveMomentEq{2}
        sw_5m = SVector{18, Float64}(1.0, 3.5, 0.0, 0.0, 0.125, 0.04, 3.5, 0.0, 0.0, 0.375, 0.0, -1.0, 0.0, 0.0, 0.0, 3.5, 0.0, 0.0)
        p_5m = FiveMomentPhysics(Eq5; q_over_m = (1.0, -25.0), c_light = 16.67, hyp_decay = 0.2, beta_point_impl = 0.5, fixed_state = sw_5m, b0_field = ldip)
        u_sw_5m = prim_to_cons_state(p_5m, sw_5m)
        vary_5m = (x, y, z, t) -> begin
            b0 = ldip(x, y, z)
            u = MVector{18, Float64}(u_sw_5m)
            u[iBx(Eq5)] -= b0[1]
            u[iBy(Eq5)] -= b0[2]
            u[iBz(Eq5)] -= b0[3]
            SVector{18, Float64}(u)
        end
        s_5m = FluidSolver(grid, p_5m; solver_cfg = SolverConfig(flux = FLUX_LINDE, limiter = LIMITER_MC, cfl = 0.35), bc_cfg = bc, vary_bc_fn = vary_5m)
        init_state!(
            s_5m, (x, y, z) -> begin
                b0 = ldip(x, y, z)
                SVector{18, Float64}(1.0, 3.5, 0.0, 0.0, 0.125, 0.04, 3.5, 0.0, 0.0, 0.375, -b0[1], -1.0 - b0[2], -b0[3], 0.0, 0.0, 3.5, 0.0, 0.0)
            end
        )
        max_btot_5m = 0.0
        AMReX.each_fab(s_5m.state_new[1]) do _, _, arr
            for k in axes(arr, 3), j in axes(arr, 2), i in axes(arr, 1)
                xc, yc, zc = cell_center(plo, dx, i, j, k)
                b0 = ldip(xc, yc, zc)
                err = max(abs(arr[i, j, k, iBx(Eq5)] + b0[1]), abs(arr[i, j, k, iBy(Eq5)] + b0[2] + 1.0), abs(arr[i, j, k, iBz(Eq5)] + b0[3]))
                err > max_btot_5m && (max_btot_5m = err)
            end
        end
        @test max_btot_5m < 1.0e-12
        run!(s_5m; max_steps = 5)
        max_run_5m = 0.0
        AMReX.each_fab(s_5m.state_new[1]) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx
                xc, yc, zc = cell_center(plo, dx, i, j, k)
                b0 = ldip(xc, yc, zc)
                err = max(abs(arr[i, j, k, iBx(Eq5)] + b0[1]), abs(arr[i, j, k, iBy(Eq5)] + b0[2] + 1.0), abs(arr[i, j, k, iBz(Eq5)] + b0[3]))
                err > max_run_5m && (max_run_5m = err)
            end
        end
        @test max_run_5m < 0.02

        # Conducting inner body (body_fix_b = false) leaves B1 unclamped and evolving via Faraday's law
        body_5m = SVector{18, Float64}(0.35, 0.0, 0.0, 0.0, 0.05, 0.014, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        p_body = FiveMomentPhysics(Eq5; q_over_m = (1.0, -25.0), c_light = 10.0, fixed_state = sw_5m, body_state = body_5m)
        ic_body = (x, y, z) -> SVector{18, Float64}(1.0, 2.0, 0.0, 0.0, 0.2, 0.04, 2.0, 0.0, 0.0, 0.3, 0.2, -1.0, 0.3, 0.1, -0.2, hypot(x, y) > 2.0 ? 3.5 : 0.0, 0.05, -0.04)
        for fix_b in (false, true)
            gb = FluidGrid(GridConfig(n_cells = (16, 16, 1), prob_lo = (-4.0, -4.0, -0.5), prob_hi = (4.0, 4.0, 0.5), is_periodic = (false, false, true), use_body = true, body_radius = 2.0, body_fix_b = fix_b))
            sb = FluidSolver(gb, p_body; bc_cfg = BCConfig(xlo = BC_FLOAT, xhi = BC_FLOAT, ylo = BC_FLOAT, yhi = BC_FLOAT, zlo = BC_PERIODIC, zhi = BC_PERIODIC))
            init_state!(sb, ic_body)
            checked_body = false
            AMReX.each_fab(sb.state_new[1]) do mfi, vbx, arr
                sarr = AMReX.iarray4(gb.cell_status[1], mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    if Bit.is_body(sarr[i, j, k, 1])
                        checked_body = true
                        @test arr[i, j, k, iFluidRho(Eq5, 1)] == 0.35
                        @test arr[i, j, k, iFluidMx(Eq5, 1)] == 0.0
                        @test arr[i, j, k, iEx(Eq5)] == 0.0
                        @test arr[i, j, k, iHypB(Eq5)] == 0.0
                        @test arr[i, j, k, iHypE(Eq5)] == 0.0
                        if fix_b
                            @test arr[i, j, k, iBx(Eq5)] == 0.0
                            @test arr[i, j, k, iBy(Eq5)] == 0.0
                            @test arr[i, j, k, iBz(Eq5)] == 0.0
                        else
                            @test arr[i, j, k, iBx(Eq5)] == 0.2
                            @test arr[i, j, k, iBy(Eq5)] == -1.0
                            @test arr[i, j, k, iBz(Eq5)] == 0.3
                        end
                    end
                end
            end
            @test checked_body

            step!(sb; dt = 0.01)
            max_db1_body = 0.0
            AMReX.each_fab(sb.state_new[1]) do mfi, vbx, arr
                sarr = AMReX.iarray4(gb.cell_status[1], mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    if Bit.is_body(sarr[i, j, k, 1])
                        @test arr[i, j, k, iFluidRho(Eq5, 1)] == 0.35
                        @test arr[i, j, k, iFluidMx(Eq5, 1)] == 0.0
                        @test arr[i, j, k, iEx(Eq5)] == 0.0
                        @test arr[i, j, k, iHypB(Eq5)] == 0.0
                        @test arr[i, j, k, iHypE(Eq5)] == 0.0
                        if fix_b
                            @test arr[i, j, k, iBx(Eq5)] == 0.0
                            @test arr[i, j, k, iBy(Eq5)] == 0.0
                            @test arr[i, j, k, iBz(Eq5)] == 0.0
                        else
                            db = max(abs(arr[i, j, k, iBx(Eq5)] - 0.2), abs(arr[i, j, k, iBy(Eq5)] + 1.0), abs(arr[i, j, k, iBz(Eq5)] - 0.3))
                            db > max_db1_body && (max_db1_body = db)
                        end
                    end
                end
            end
            !fix_b && @test max_db1_body > 1.0e-4
        end
    end
end
