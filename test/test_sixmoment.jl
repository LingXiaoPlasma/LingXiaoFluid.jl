@testset "Six-Moment Multi-Fluid Maxwell Solver (FLX / BATS-R-US Parity)" begin
    @testset "Flux Consistency, Gyrotropic Tensor, Zero-B Edge Case & Zero Allocations" begin
        Eq = SixMomentEq{2}
        phys = SixMomentPhysics(Eq; q_over_m = (1.0, -100.0), c_light = 10.0)
        # Anisotropic state: p1 = 0.4, ppar1 = 0.7 -> pperp1 = 0.25; p2 = 0.3, ppar2 = 0.1 -> pperp2 = 0.4
        w = SVector{20, Float64}(
            1.2, 0.3, -0.2, 0.1, 0.7, 0.4,
            0.012, -0.1, 0.4, -0.2, 0.1, 0.3,
            0.8, -0.5, 0.3,
            0.02, -0.04, 0.01,
            0.005, -0.003,
        )
        u = @inferred prim_to_cons_state(phys, w)
        w_rt = @inferred cons_to_prim(phys, u)
        @test isapprox(w_rt, w; rtol = 1.0e-14)
        @test @allocated(prim_to_cons_state(phys, w)) == 0
        @test @allocated(cons_to_prim(phys, u)) == 0

        for dir in 1:3
            f_phys, u_phys = @inferred physical_flux(phys, w, dir)
            @test @allocated(physical_flux(phys, w, dir)) == 0
            for scheme in (RusanovFlux(), LindeFlux())
                fd = @inferred face_flux(phys, scheme, w, w, dir, (0.0, 0.0, 0.0))
                @test @allocated(face_flux(phys, scheme, w, w, dir, (0.0, 0.0, 0.0))) == 0
                for n in 1:nflux(Eq)
                    @test isapprox(fd[n], f_phys[n]; rtol = 1.0e-13, atol = 1.0e-14)
                end
                @test fd[icmax(phys)] >= phys.c_light
            end
        end

        # Verify gyrotropic stress tensor orientation:
        # When B || x (Bx = 2, By = Bz = 0) and u = 0:
        #   F_x[Mx] = ppar, F_y[My] = pperp, F_z[Mz] = pperp
        w_bx = SVector{20, Float64}(
            1.0, 0.0, 0.0, 0.0, 0.7, 0.4,
            0.01, 0.0, 0.0, 0.0, 0.1, 0.3,
            2.0, 0.0, 0.0,
            0.0, 0.0, 0.0,
            0.0, 0.0,
        )
        fx, _ = physical_flux(phys, w_bx, 1)
        fy, _ = physical_flux(phys, w_bx, 2)
        fz, _ = physical_flux(phys, w_bx, 3)
        @test isapprox(fx[iFluidMx(Eq, 1)], 0.7; atol = 1.0e-14)   # Ppar1
        @test isapprox(fy[iFluidMy(Eq, 1)], 0.25; atol = 1.0e-14)  # Pperp1 = (3*0.4 - 0.7)/2
        @test isapprox(fz[iFluidMz(Eq, 1)], 0.25; atol = 1.0e-14)
        @test isapprox(fx[iFluidMx(Eq, 2)], 0.1; atol = 1.0e-14)   # Ppar2
        @test isapprox(fy[iFluidMy(Eq, 2)], 0.4; atol = 1.0e-14)   # Pperp2 = (3*0.3 - 0.1)/2

        # Zero-B edge case: must produce finite fluxes with no division by zero
        w_b0 = SVector{20, Float64}(
            1.0, 0.2, 0.0, 0.0, 0.4, 0.4,
            0.01, 0.2, 0.0, 0.0, 0.3, 0.3,
            0.0, 0.0, 0.0,
            0.0, 0.0, 0.0,
            0.0, 0.0,
        )
        f0, _ = physical_flux(phys, w_b0, 1)
        @test all(isfinite, f0)
        @test isapprox(f0[iFluidMx(Eq, 1)], 1.0 * 0.04 + 0.4; atol = 1.0e-14)

        # Zero allocations for update_cell and after_step_cell
        R0 = zero(SVector{nflux(Eq), Float64})
        fc0 = zero(SVector{nface_comp(phys), Float64})
        stage = StageInfo(2, 2, true, true)
        un, is_bad = @inferred update_cell(
            phys, u, u, R0, (fc0, fc0, fc0), (fc0, fc0, fc0),
            (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), 0.01, stage,
        )
        @test !is_bad && all(isfinite, un)
        @test @allocated(
            update_cell(
                phys, u, u, R0, (fc0, fc0, fc0), (fc0, fc0, fc0),
                (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), 0.01, stage,
            )
        ) == 0
        ua = @inferred after_step_cell(phys, u, 0.01)
        @test all(isfinite, ua)
        @test @allocated(after_step_cell(phys, u, 0.01)) == 0
    end

    @testset "Point-Implicit Cyclotron Rotation & Langmuir Oscillation (Exact Energy & Stiffness)" begin
        Eq = SixMomentEq{2}
        # Pure cyclotron rotation: E = 0, single species charge-neutral test or B = (0,0,5), beta = 0.5
        phys = SixMomentPhysics(
            Eq; q_over_m = (1.0, -100.0), c_light = 10.0,
            beta_point_impl = 0.5, hyp_decay = 0.0,
        )
        # Initialize stiff electron cyclotron motion with zero net current (or pure Langmuir)
        # Case 1: Pure Langmuir oscillation (B = 0, Ex = 0.2, u_i = u_e = 0)
        w_lang = SVector{20, Float64}(
            1.0, 0.0, 0.0, 0.0, 0.1, 0.1,
            0.01, 0.0, 0.0, 0.0, 0.1, 0.1,
            0.0, 0.0, 0.0,
            0.2, 0.0, 0.0,
            0.0, 0.0,
        )
        u0 = prim_to_cons_state(phys, w_lang)
        R0 = zero(SVector{nflux(Eq), Float64})
        fc0 = zero(SVector{nface_comp(phys), Float64})
        # Stage 2 uses beta_point_impl = 0.5 (Crank-Nicolson -> exact quadratic invariant!)
        stage_cn = StageInfo(2, 2, true, true)
        u_cur = u0
        e_kin_em(uv) = 0.5 * (uv[iFluidMx(Eq, 1)]^2 + uv[iFluidMy(Eq, 1)]^2 + uv[iFluidMz(Eq, 1)]^2) / uv[iFluidRho(Eq, 1)] +
            0.5 * (uv[iFluidMx(Eq, 2)]^2 + uv[iFluidMy(Eq, 2)]^2 + uv[iFluidMz(Eq, 2)]^2) / uv[iFluidRho(Eq, 2)] +
            0.5 * (uv[iEx(Eq)]^2 + uv[iEy(Eq)]^2 + uv[iEz(Eq)]^2) / phys.c_light2
        e0 = e_kin_em(u0)
        for _ in 1:20
            u_cur, bad = update_cell(
                phys, u_cur, u_cur, R0, (fc0, fc0, fc0), (fc0, fc0, fc0),
                (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), 0.05, stage_cn,
            )
            @test !bad
        end
        @test isapprox(e_kin_em(u_cur), e0; rtol = 1.0e-12)
        # Zero spurious thermal heating in collisionless Langmuir oscillation at beta = 0.5
        @test isapprox(u_cur[iFluidP(Eq, 1)], 0.1; rtol = 1.0e-12)
        @test isapprox(u_cur[iFluidP(Eq, 2)], 0.1; rtol = 1.0e-12)

        # Case 2: Stiff cyclotron rotation (Omega_ce * dt = 100 * 5 * 0.1 = 50 >> 1)
        w_cyc = SVector{20, Float64}(
            1.0, 0.0, 0.0, 0.0, 0.2, 0.2,
            0.01, 0.5, 0.0, 0.0, 0.2, 0.2,
            0.0, 0.0, 5.0,
            0.0, 0.0, 0.0,
            0.0, 0.0,
        )
        u_cyc = prim_to_cons_state(phys, w_cyc)
        e_cyc0 = e_kin_em(u_cyc)
        u_cyc1, bad = update_cell(
            phys, u_cyc, u_cyc, R0, (fc0, fc0, fc0), (fc0, fc0, fc0),
            (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), 0.1, stage_cn,
        )
        @test !bad && all(isfinite, u_cyc1)
        @test isapprox(e_kin_em(u_cyc1), e_cyc0; rtol = 1.0e-12)
        @test isapprox(u_cyc1[iFluidP(Eq, 2)], 0.2; rtol = 1.0e-12)
    end

    @testset "Anisotropy Relaxation & Kinetic Instability Limits (Firehose, Mirror, Ion-Cyclotron)" begin
        Eq = SixMomentEq{2}
        # 1. Global relaxation only (use_constant_tau=true, tau_instability=-1, tau_global=10.0)
        phys_g = SixMomentPhysics(
            Eq; q_over_m = (1.0, -100.0),
            use_constant_tau = (true, true),
            tau_instability = (-1.0, -1.0),
            tau_global = (10.0, -1.0),
        )
        u_g = SVector{20, Float64}(
            1.0, 0.0, 0.0, 0.0, 0.2, 0.5,
            0.01, 0.0, 0.0, 0.0, 0.2, 0.5,
            1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        )
        ug1 = after_step_cell(phys_g, u_g, 2.0)
        @test isapprox(ug1[iFluidPpar(Eq, 1)], 0.2 + 2.0 * (0.5 - 0.2) / (2.0 + 10.0); atol = 1.0e-14)
        @test isapprox(ug1[iFluidPpar(Eq, 2)], 0.2; atol = 1.0e-14) # fluid 2 has tau_global = -1

        # 2. Firehose instability: ppar - pperp > B^2
        #    Take B = 0.5 (B^2 = 0.25), p = 1.0, ppar = 2.2 -> pperp = 0.4, ppar - pperp = 1.8 > 0.25
        u_fh = SVector{20, Float64}(
            1.0, 0.0, 0.0, 0.0, 2.2, 1.0,
            0.01, 0.0, 0.0, 0.0, 2.2, 1.0,
            0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        )
        for const_tau in (true, false)
            phys_fh = SixMomentPhysics(
                Eq; q_over_m = (1.0, -100.0),
                use_constant_tau = (const_tau, const_tau),
                tau_instability = const_tau ? (5.0, 5.0) : (-1.0, -1.0),
            )
            u_out = after_step_cell(phys_fh, u_fh, 1.0)
            @test u_out[iFluidPpar(Eq, 1)] < 2.2
            @test u_out[iFluidPpar(Eq, 2)] < 2.2
            # Growth-rate mode: electrons (smaller mass_per_charge) relax faster than ions!
            if !const_tau
                @test u_out[iFluidPpar(Eq, 2)] < u_out[iFluidPpar(Eq, 1)]
            end
        end

        # 3. Mirror & Ion-cyclotron instability: pperp >> ppar
        #    Take B = 0.5 (B^2 = 0.25), p = 1.0, ppar = 0.2 -> pperp = 1.4
        u_mir = SVector{20, Float64}(
            1.0, 0.0, 0.0, 0.0, 0.2, 1.0,
            0.01, 0.0, 0.0, 0.0, 0.2, 1.0,
            0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        )
        for const_tau in (true, false)
            phys_mir = SixMomentPhysics(
                Eq; q_over_m = (1.0, -100.0),
                use_constant_tau = (const_tau, const_tau),
                tau_instability = const_tau ? (5.0, 5.0) : (-1.0, -1.0),
            )
            u_out = after_step_cell(phys_mir, u_mir, 1.0)
            @test u_out[iFluidPpar(Eq, 1)] > 0.2
            @test u_out[iFluidPpar(Eq, 2)] > 0.2
            if !const_tau
                @test u_out[iFluidPpar(Eq, 2)] > u_out[iFluidPpar(Eq, 1)]
            end
        end

        # 4. Realizability clamp: Ppar > 3p must be clamped to <= 3p - 2*p_min
        u_over = SVector{20, Float64}(
            1.0, 0.0, 0.0, 0.0, 5.0, 1.0,
            0.01, 0.0, 0.0, 0.0, -1.0, 1.0,
            1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        )
        u_cl = after_step_cell(phys_g, u_over, 0.1)
        @test u_cl[iFluidPpar(Eq, 1)] <= 3.0 * u_cl[iFluidP(Eq, 1)]
        @test u_cl[iFluidPpar(Eq, 2)] >= phys_g.p_min
    end

    @testset "1D Electromagnetic Light Wave Propagation & 2nd-Order Convergence" begin
        Eq = SixMomentEq{1}
        c = 5.0
        A = 0.1
        # Vacuum-like neutral fluid (q/m = 0) to isolate pure Maxwell light wave
        phys = SixMomentPhysics(Eq; q_over_m = (0.0,), c_light = c, hyp_decay = 0.0, use_point_implicit = false)
        scfg = SolverConfig(n_order = 2, flux = FLUX_RUSANOV, limiter = LIMITER_MC, n_stage = 2, is_half_step = true, cfl = 0.4)

        errs = Float64[]
        for nx in (32, 64)
            grid = FluidGrid(GridConfig(n_cells = (nx, 1, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0), is_periodic = (true, true, true)))
            solver = FluidSolver(grid, phys; solver_cfg = scfg)
            # Right-going EM wave: Ey = c * Bz = A * sin(2π x)
            init_state!(
                solver, (x, y, z) -> begin
                    s = A * sin(2π * x)
                    SVector{14, Float64}(1.0, 0.0, 0.0, 0.0, 0.1, 0.1, 0.0, 0.0, s / c, 0.0, s, 0.0, 0.0, 0.0)
                end
            )
            t0 = compute_totals(solver)
            # Propagate one full period T = L / c = 0.2
            run!(solver; t_end = 1.0 / c)
            t1 = compute_totals(solver)
            @test isapprox(t1.mass, t0.mass; rtol = 1.0e-12)

            l2_err = 0.0
            n_pts = 0
            plo = AMReX.prob_lo(grid, 0); dx = AMReX.cell_size(grid, 0)
            AMReX.each_fab(solver.state_new[1]) do _, vbx, arr
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    xc, _, _ = cell_center(plo, dx, i, j, k)
                    l2_err += (arr[i, j, k, iEy(Eq)] - A * sin(2π * xc))^2
                    n_pts += 1
                end
            end
            push!(errs, sqrt(l2_err / n_pts) / A)
        end
        @test errs[2] < 0.02
        # 2nd-order convergence: halving dx reduces L2 error by > 2.5x (TVD limiter near extrema ~O(h^1.8..2))
        @test errs[1] / errs[2] > 2.5
    end

    @testset "1D CGL Anisotropic Compression Source (-2 Ppar b·∇u·b)" begin
        # Compressing flow ux = -0.1 * sin(2π x) with B || x: at x = 0, ∂ux/∂x < 0, so
        # Ppar grows faster than P (Ppar > P), while with B || y (⊥ x), b·∇u·b = 0 so Ppar
        # only advects while P grows from -(P - Ppar/3) div u (Ppar < P)!
        Eq = SixMomentEq{1}
        grid = FluidGrid(GridConfig(n_cells = (32, 1, 1), prob_lo = (-0.5, 0.0, 0.0), prob_hi = (0.5, 1.0, 1.0), is_periodic = (true, true, true)))
        phys = SixMomentPhysics(Eq; q_over_m = (0.0,), c_light = 5.0, use_point_implicit = false)
        scfg = SolverConfig(n_order = 2, flux = FLUX_RUSANOV, limiter = LIMITER_MC, n_stage = 2, is_half_step = true, cfl = 0.4)

        s_par = FluidSolver(grid, phys; solver_cfg = scfg)
        init_state!(s_par, (x, y, z) -> SVector{14, Float64}(1.0, -0.1 * sin(2π * x), 0.0, 0.0, 0.5, 0.5, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        run!(s_par; max_steps = 5)
        c_par = sample_point(s_par, (0.0, 0.5, 0.5))
        @test c_par[iFluidPpar(Eq, 1)] > c_par[iFluidP(Eq, 1)]

        s_perp = FluidSolver(grid, phys; solver_cfg = scfg)
        init_state!(s_perp, (x, y, z) -> SVector{14, Float64}(1.0, -0.1 * sin(2π * x), 0.0, 0.0, 0.5, 0.5, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        run!(s_perp; max_steps = 5)
        c_perp = sample_point(s_perp, (0.0, 0.5, 0.5))
        @test c_perp[iFluidPpar(Eq, 1)] < c_perp[iFluidP(Eq, 1)]
    end

    @testset "1D Six-Moment Brio-Wu Shock Tube (Conservative & Non-Conservative, Rusanov & Linde)" begin
        Eq = SixMomentEq{2}
        gcfg = GridConfig(
            n_cells = (48, 1, 1),
            prob_lo = (-0.5, 0.0, 0.0), prob_hi = (0.5, 1.0, 1.0),
            is_periodic = (false, true, true),
        )
        bccfg = BCConfig(xlo = BC_FLOAT, xhi = BC_FLOAT)

        for (use_noncons, flx) in ((false, FLUX_RUSANOV), (false, FLUX_LINDE), (true, FLUX_RUSANOV))
            grid = FluidGrid(gcfg)
            phys = SixMomentPhysics(
                Eq;
                q_over_m = (10.0, -1000.0),
                c_light = 1.0,
                use_non_conservative = use_noncons,
                beta_point_impl = 0.5,
            )
            scfg = SolverConfig(n_order = 2, flux = flx, limiter = LIMITER_MC, limiter_beta = 1.5, n_stage = 2, is_half_step = true, cfl = 0.4)
            solver = FluidSolver(grid, phys; solver_cfg = scfg, bc_cfg = bccfg)
            init_state!(solver, SixMomentShockTubeIC(x0 = 0.0, mass_ratio = 100.0))
            t0 = compute_totals(solver)
            run!(solver; max_steps = 15)
            t1 = compute_totals(solver)

            # Check strict positivity & anisotropy realizability everywhere
            all_valid = true
            aniso_developed = false
            AMReX.each_fab(solver.state_new[1]) do _, vbx, arr
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    for f in 1:2
                        r = arr[i, j, k, iFluidRho(Eq, f)]
                        p = arr[i, j, k, iFluidP(Eq, f)]
                        pp = arr[i, j, k, iFluidPpar(Eq, f)]
                        if !(isfinite(r) && isfinite(p) && isfinite(pp) && r > 0 && p > 0 && pp > 0 && pp <= 3.0 * p)
                            all_valid = false
                        end
                        abs(pp - p) > 1.0e-8 && (aniso_developed = true)
                    end
                end
            end
            @test all_valid
            @test aniso_developed
            # Mass is conserved before waves reach float boundaries; magnetic jump diffuses O(dx [B]^2) ~1-2%
            @test isapprox(t1.mass, t0.mass; rtol = 1.0e-3)
            if !use_noncons
                @test isapprox(t1.total_energy, t0.total_energy; rtol = 0.03)
            end
        end
    end

    @testset "1D Alfvén Wave with correct_electron_fluid! & Anisotropy Relaxation (FLX sm_alfven_correct)" begin
        Eq = SixMomentEq{2}
        grid = FluidGrid(GridConfig(n_cells = (32, 1, 1), prob_lo = (-1.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0), is_periodic = (true, true, true)))
        phys = SixMomentPhysics(
            Eq;
            q_over_m = (1.0, -100.0),
            c_light = 5.0,
            beta_point_impl = 0.5,
            use_constant_tau = (true, true),
            tau_instability = (1.0, 1.0),
            tau_global = (10.0, -1.0),
        )
        scfg = SolverConfig(n_order = 2, flux = FLUX_RUSANOV, limiter = LIMITER_MC, n_stage = 2, is_half_step = true, cfl = 0.4)
        solver = FluidSolver(grid, phys; solver_cfg = scfg)
        init_state!(
            solver, (x, y, z) -> begin
                by = 0.1 * cos(π * x)
                uy = 0.1 * cos(π * x)
                SVector{20, Float64}(
                    1.0, 0.0, uy, 0.0, 0.02, 0.05,
                    0.01, 0.0, 0.0, 0.0, 0.02, 0.05,
                    1.0, by, 0.0,
                    0.0, 0.0, 0.0,
                    0.0, 0.0,
                )
            end
        )
        correct_electron_fluid!(solver; correct_efield = true)

        # Verify quasi-neutrality and non-zero E = -u_e × B after correction
        max_charge_err = 0.0
        max_ez = 0.0
        AMReX.each_fab(solver.state_new[1]) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx
                rq = phys.q_over_m[1] * arr[i, j, k, iFluidRho(Eq, 1)] +
                    phys.q_over_m[2] * arr[i, j, k, iFluidRho(Eq, 2)]
                max_charge_err = max(max_charge_err, abs(rq))
                max_ez = max(max_ez, abs(arr[i, j, k, iEz(Eq)]))
            end
        end
        @test max_charge_err < 1.0e-13
        @test max_ez > 0.05

        t0 = compute_totals(solver)
        run!(solver; max_steps = 10)
        t1 = compute_totals(solver)
        @test isapprox(t1.mass, t0.mass; rtol = 1.0e-11)
        @test isapprox(t1.total_energy, t0.total_energy; rtol = 1.0e-2)
    end

    @testset "2-Level AMR Subcycling, Reflecting BCs & IDL Output" begin
        Eq = SixMomentEq{2}
        gcfg = GridConfig(
            n_cells = (16, 16, 1),
            prob_lo = (-1.0, -1.0, 0.0), prob_hi = (1.0, 1.0, 1.0),
            is_periodic = (false, true, true),
            max_level = 1, max_grid_size = 8,
        )
        shapes = AbstractGeoShape[BoxShape((-0.5, -0.5, -1.0), (0.5, 0.5, 2.0))]
        grid = FluidGrid(gcfg; refine_shapes = shapes)
        phys = SixMomentPhysics(Eq; q_over_m = (1.0, -25.0), c_light = 5.0)
        scfg = SolverConfig(
            n_order = 2, flux = FLUX_RUSANOV, limiter = LIMITER_MINMOD,
            n_stage = 2, is_half_step = true, cfl = 0.3, use_subcycling = true,
        )
        bccfg = BCConfig(xlo = BC_REFLECT, xhi = BC_REFLECT)
        solver = FluidSolver(grid, phys; solver_cfg = scfg, bc_cfg = bccfg)
        init_state!(
            solver, (x, y, z) -> begin
                p = 0.2 + 0.05 * exp(-(x * x + y * y) / 0.1)
                SVector{20, Float64}(
                    1.0, 0.0, 0.0, 0.0, 0.8 * p, p,
                    0.04, 0.0, 0.0, 0.0, 1.2 * p, p,
                    0.5, 0.1 * sin(π * y), 0.0,
                    0.0, 0.0, 0.0,
                    0.0, 0.0,
                )
            end
        )
        t0 = compute_totals(solver)
        run!(solver; max_steps = 4)
        t1 = compute_totals(solver)
        @test isapprox(t1.mass, t0.mass; rtol = 1.0e-9)

        outdir = mktempdir()
        outpath = joinpath(outdir, "sixmoment_check.out")
        write_idl_out(solver, outpath; lev = 0)
        @test isfile(outpath) && filesize(outpath) > 0
        rm(outdir; recursive = true, force = true)
    end

    @testset "3D SixMoment, SSP-RK2 & 8-Wave div B Source Edge Cases" begin
        Eq = SixMomentEq{2}
        grid = FluidGrid(GridConfig(n_cells = (8, 8, 8), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0), is_periodic = (true, true, true), max_grid_size = 8))
        phys = SixMomentPhysics(Eq; q_over_m = (1.0, -25.0), c_light = 5.0, use_divb_source = true)
        scfg = SolverConfig(n_order = 2, flux = FLUX_LINDE, limiter = LIMITER_MINMOD, n_stage = 2, is_half_step = false, cfl = 0.3, use_fofc = true)
        solver = FluidSolver(grid, phys; solver_cfg = scfg)
        init_state!(
            solver, (x, y, z) -> begin
                s = 0.05 * sin(2π * z)
                SVector{20, Float64}(
                    1.0, 0.0, 0.0, s, 0.25, 0.2,
                    0.04, 0.0, 0.0, -s, 0.15, 0.2,
                    0.3, 0.2, 0.5 + 0.05 * sin(2π * x),
                    0.0, 0.0, 0.0, 0.0, 0.0,
                )
            end
        )
        t0 = compute_totals(solver)
        run!(solver; max_steps = 3)
        t1 = compute_totals(solver)
        @test isapprox(t1.mass, t0.mass; rtol = 1.0e-10)
        @test isfinite(t1.total_energy)
    end

    @testset "Conservative SSP-RK2/RK3 Energy, Reflecting HypB Parity & No-Floor FOFC" begin
        # 1. Exact conservative energy under SSP-RK2 and SSP-RK3 (neutral 1D wave)
        Eq1 = SixMomentEq{1}
        grid1 = FluidGrid(GridConfig(n_cells = (32, 1, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0), is_periodic = (true, true, true)))
        phys1 = SixMomentPhysics(Eq1; q_over_m = (0.0,), c_light = 5.0, use_point_implicit = false)
        for n_stage in (2, 3)
            sc = SolverConfig(n_order = 2, flux = FLUX_LINDE, limiter = LIMITER_MC, n_stage = n_stage, is_half_step = false, cfl = 0.4)
            s = FluidSolver(grid1, phys1; solver_cfg = sc)
            init_state!(
                s, (x, y, z) -> begin
                    sv = sin(2π * x)
                    SVector{14, Float64}(1.0 + 0.3 * sv, 0.5 * cos(2π * x), 0.3 * sv, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                end
            )
            t0 = compute_totals(s)
            run!(s; max_steps = 20)
            t1 = compute_totals(s)
            @test isapprox(t1.mass, t0.mass; rtol = 1.0e-12)
            @test isapprox(t1.total_energy, t0.total_energy; rtol = 1.0e-12)
        end

        # 2. Reflecting wall GLM parity: HypB is EVEN (+1), HypE is ODD (-1)
        Eq2 = SixMomentEq{2}
        for dir in 1:3
            @test LingXiaoFluid._reflect_sign(Eq2, dir, iHypB(Eq2)) == 1.0
            @test LingXiaoFluid._reflect_sign(Eq2, dir, iHypE(Eq2)) == -1.0
        end

        # 3. Negative rho_min/p_min (no-floor FOFC mode) flags is_bad and preserves strict positivity
        phys_nf = SixMomentPhysics(Eq1; rho_min = -1.0, p_min = -1.0, use_point_implicit = false)
        u_bad = SVector{14, Float64}(0.5, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        R_bad = SVector{15, Float64}(-10.0, 0.0, 0.0, 0.0, -10.0, -10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -10.0)
        fc0 = zero(SVector{nface_comp(phys_nf), Float64})
        un, is_bad = update_cell(phys_nf, u_bad, u_bad, R_bad, (fc0, fc0, fc0), (fc0, fc0, fc0), (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), 0.1, StageInfo(2, 2, true, true))
        @test is_bad
        @test un[iFluidRho(Eq1, 1)] > 0.0
        @test un[iFluidP(Eq1, 1)] > 0.0
        @test un[iFluidPpar(Eq1, 1)] > 0.0 && un[iFluidPpar(Eq1, 1)] <= 3.0 * un[iFluidP(Eq1, 1)]

        # 4. Default fixed_state is strictly realizable and SSP-RK2 update_cell is zero-alloc
        @test phys1.fixed_state[iFluidRho(Eq1, 1)] == 1.0
        @test phys1.fixed_state[iFluidP(Eq1, 1)] == 1.0
        @test phys1.fixed_state[iFluidPpar(Eq1, 1)] == 1.0
        stage_rk2 = StageInfo(2, 2, false, true)
        update_cell(phys1, u_bad, u_bad, zero(SVector{15, Float64}), (fc0, fc0, fc0), (fc0, fc0, fc0), (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), 0.01, stage_rk2)
        @test @allocated(update_cell(phys1, u_bad, u_bad, zero(SVector{15, Float64}), (fc0, fc0, fc0), (fc0, fc0, fc0), (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), 0.01, stage_rk2)) == 0
    end

    @testset "Diagnostics (compute_ground_mag & trace_field_line)" begin
        Eq = SixMomentEq{2}
        grid = FluidGrid(
            GridConfig(
                n_cells = (16, 16, 1),
                prob_lo = (-4.0, -4.0, 0.0), prob_hi = (4.0, 4.0, 1.0),
                is_periodic = (true, true, true), max_grid_size = 8,
            )
        )
        phys = SixMomentPhysics(Eq; q_over_m = (1.0, -25.0), c_light = 5.0)
        solver = FluidSolver(grid, phys)

        # 1. Uniform oblique B = (0.6, 0.8, 0.0): curl B = 0 and linear field-line trace
        init_state!(
            solver, (x, y, z) -> SVector{20, Float64}(
                1.0, 0.0, 0.0, 0.0, 0.4, 0.4,
                0.04, 0.0, 0.0, 0.0, 0.3, 0.3,
                0.6, 0.8, 0.0,
                0.0, 0.0, 0.0,
                0.0, 0.0,
            )
        )
        db_zero = compute_ground_mag(solver, (0.5, 0.5, 0.5); r_min = 0.5)
        @test all(isfinite, db_zero)
        @test maximum(abs, db_zero) < 1.0e-12

        pts_fwd = trace_field_line(solver, (0.0, 0.0, 0.5); ds = 0.2, max_steps = 5, dir = 1)
        @test length(pts_fwd) == 6
        @test isapprox(pts_fwd[end][1], 0.6; atol = 1.0e-12)
        @test isapprox(pts_fwd[end][2], 0.8; atol = 1.0e-12)
        pts_bwd = trace_field_line(solver, (0.0, 0.0, 0.5); ds = 0.2, max_steps = 5, dir = -1)
        @test length(pts_bwd) == 6
        @test isapprox(pts_bwd[end][1], -0.6; atol = 1.0e-12)
        @test isapprox(pts_bwd[end][2], -0.8; atol = 1.0e-12)

        # First half-cell near lower domain boundary [prob_lo, prob_lo + 0.5*dx)
        u_edge = sample_point(solver, (-3.9, -3.9, 0.5))
        @test isapprox(u_edge[iBx(Eq)], 0.6; atol = 1.0e-12)
        @test isapprox(u_edge[iBy(Eq)], 0.8; atol = 1.0e-12)
        pts_edge = trace_field_line(solver, (-3.9, -3.9, 0.5); ds = 0.2, max_steps = 5, dir = 1)
        @test length(pts_edge) == 6
        @test isapprox(pts_edge[end][1], -3.3; atol = 1.0e-12)
        @test isapprox(pts_edge[end][2], -3.1; atol = 1.0e-12)

        # 2. Non-uniform B with Jz = dBy/dx != 0: Biot-Savart yields finite non-zero (dBx, dBy, 0)
        init_state!(
            solver, (x, y, z) -> SVector{20, Float64}(
                1.0, 0.0, 0.0, 0.0, 0.4, 0.4,
                0.04, 0.0, 0.0, 0.0, 0.3, 0.3,
                0.5, 0.2 * sin(π * x / 4.0), 0.0,
                0.0, 0.0, 0.0,
                0.0, 0.0,
            )
        )
        db = compute_ground_mag(solver, (0.5, 0.5, 0.5); r_min = 0.5)
        @test all(isfinite, db)
        @test hypot(db[1], db[2]) > 1.0e-4
        @test abs(db[3]) < 1.0e-14
        pts = trace_field_line(solver, (0.0, 0.0, 0.5); ds = 0.2, max_steps = 10)
        @test length(pts) == 11

        # 3. Post-run! decomposition invariance (stale-ghost-cell regression test)
        ic_nonunif = (x, y, z) -> SVector{20, Float64}(
            1.0, 0.0, 0.0, 0.0, 0.4, 0.4,
            0.04, 0.0, 0.0, 0.0, 0.3, 0.3,
            0.5, 0.2 * sin(π * x / 4.0), 0.1 * cos(π * y / 4.0),
            0.0, 0.0, 0.0,
            0.0, 0.0,
        )
        g16 = FluidGrid(
            GridConfig(
                n_cells = (16, 16, 1),
                prob_lo = (-4.0, -4.0, 0.0), prob_hi = (4.0, 4.0, 1.0),
                is_periodic = (true, true, true), max_grid_size = 16,
            )
        )
        scfg = SolverConfig(n_order = 2, flux = FLUX_LINDE, limiter = LIMITER_MC, n_stage = 2, is_half_step = true, cfl = 0.3)
        s8 = FluidSolver(grid, phys; solver_cfg = scfg)
        s16 = FluidSolver(g16, phys; solver_cfg = scfg)
        init_state!(s8, ic_nonunif)
        init_state!(s16, ic_nonunif)
        run!(s8; max_steps = 4)
        run!(s16; max_steps = 4)
        @test isapprox(
            compute_ground_mag(s8, (0.5, 0.5, 0.5); r_min = 0.5),
            compute_ground_mag(s16, (0.5, 0.5, 0.5); r_min = 0.5);
            atol = 1.0e-12,
        )
        p8 = trace_field_line(s8, (-0.1, 0.2, 0.5); ds = 0.2, max_steps = 6)
        p16 = trace_field_line(s16, (-0.1, 0.2, 0.5); ds = 0.2, max_steps = 6)
        @test length(p8) == length(p16) == 7
        @test maximum(abs, SVector{3, Float64}(p8[end]) - SVector{3, Float64}(p16[end])) < 1.0e-12
    end

    @testset "Independent hyp_e_decay Damping Across Multi-Fluid Physics" begin
        stage2 = StageInfo(2, 2, true, true)
        dt = 0.1
        c_light = 10.0

        # 5-moment
        Eq5 = FiveMomentEq{2}
        p5_def = FiveMomentPhysics(Eq5; c_light = c_light, hyp_decay = 0.2)
        @test p5_def.hyp_e_decay == 0.2
        p5 = FiveMomentPhysics(Eq5; c_light = c_light, hyp_decay = 0.2, hyp_e_decay = 20.0)
        @test p5.hyp_decay == 0.2 && p5.hyp_e_decay == 20.0
        w5 = SVector{18, Float64}(1.0, 0.0, 0.0, 0.0, 0.1, 0.04, 0.0, 0.0, 0.0, 0.1, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0)
        u5 = prim_to_cons_state(p5, w5)
        fc5 = zero(SVector{nface_comp(p5), Float64})
        un5, bad5 = update_cell(p5, u5, u5, zero(SVector{nflux(Eq5), Float64}), (fc5, fc5, fc5), (fc5, fc5, fc5), (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), dt, stage2)
        @test !bad5
        @test isapprox(un5[iHypB(Eq5)], exp(-dt * c_light * 0.2); rtol = 1.0e-13)
        @test isapprox(un5[iHypE(Eq5)], exp(-dt * c_light * 20.0); rtol = 1.0e-13)

        # 6-moment
        Eq6 = SixMomentEq{2}
        p6_def = SixMomentPhysics(Eq6; c_light = c_light, hyp_decay = 0.2)
        @test p6_def.hyp_e_decay == 0.2
        p6 = SixMomentPhysics(Eq6; c_light = c_light, hyp_decay = 0.2, hyp_e_decay = 20.0)
        @test p6.hyp_decay == 0.2 && p6.hyp_e_decay == 20.0
        w6 = SVector{20, Float64}(1.0, 0.0, 0.0, 0.0, 0.1, 0.1, 0.01, 0.0, 0.0, 0.0, 0.1, 0.1, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0)
        u6 = prim_to_cons_state(p6, w6)
        fc6 = zero(SVector{nface_comp(p6), Float64})
        un6, bad6 = update_cell(p6, u6, u6, zero(SVector{nflux(Eq6), Float64}), (fc6, fc6, fc6), (fc6, fc6, fc6), (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), dt, stage2)
        @test !bad6
        @test isapprox(un6[iHypB(Eq6)], exp(-dt * c_light * 0.2); rtol = 1.0e-13)
        @test isapprox(un6[iHypE(Eq6)], exp(-dt * c_light * 20.0); rtol = 1.0e-13)

        # 10-moment
        Eq10 = TenMomentEq{2}
        p10_def = TenMomentPhysics(Eq10; c_light = c_light, hyp_decay = 0.2)
        @test p10_def.hyp_e_decay == 0.2
        p10 = TenMomentPhysics(Eq10; c_light = c_light, hyp_decay = 0.2, hyp_e_decay = 20.0)
        @test p10.hyp_decay == 0.2 && p10.hyp_e_decay == 20.0
        w10 = SVector{28, Float64}(1.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.1, 0.0, 0.1, 0.04, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.1, 0.0, 0.1, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0)
        u10 = prim_to_cons_state(p10, w10)
        fc10 = zero(SVector{nface_comp(p10), Float64})
        un10, bad10 = update_cell(p10, u10, u10, zero(SVector{28, Float64}), (fc10, fc10, fc10), (fc10, fc10, fc10), (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), dt, stage2)
        @test !bad10
        @test isapprox(un10[iHypB(Eq10)], exp(-dt * c_light * 0.2); rtol = 1.0e-13)
        @test isapprox(un10[iHypE(Eq10)], exp(-dt * c_light * 20.0); rtol = 1.0e-13)
    end

    @testset "GLM HypE-Langmuir Resonance Stability (1D Force-Free Sheet)" begin
        mi_me = 25.0
        rho_e_fac = 1.0 / mi_me
        he_crit = glm_hyp_e_decay((1.0, -mi_me), (1.0, rho_e_fac))
        @test isapprox(he_crit, sqrt(26.0); rtol = 1.0e-14)
        @test isapprox(glm_hyp_e_decay((1.0, -mi_me), (1.0, rho_e_fac); safety = 1.5), 1.5 * sqrt(26.0); rtol = 1.0e-14)

        nx, ny = 4, 64
        Lx, Ly = 0.625, 10.0
        dx = Lx / nx
        c_light = 16.67
        Bg = 0.3
        beta_i = 0.5
        beta_e = 0.1
        p_i = 0.5 * beta_i
        p_e = 0.5 * beta_e
        t_end = 5.0

        gcfg = GridConfig(
            n_cells = (nx, ny, 1),
            prob_lo = (-0.5 * Lx, -0.5 * Ly, -0.5 * dx),
            prob_hi = (0.5 * Lx, 0.5 * Ly, 0.5 * dx),
            is_periodic = (true, false, true),
            n_ghost = 3,
        )
        grid = FluidGrid(gcfg)
        bc_cfg = BCConfig(ylo = BC_REFLECT, yhi = BC_REFLECT)
        scfg = SolverConfig(
            n_order = 2, flux = FLUX_LINDE, limiter = LIMITER_WENOZ5,
            n_stage = 2, is_half_step = true, cfl = 0.30, use_fofc = true,
        )

        for Eq in (FiveMomentEq{2}, TenMomentEq{2})
            phys = Eq === FiveMomentEq{2} ?
                FiveMomentPhysics(
                    Eq; gamma = 5.0 / 3.0, q_over_m = (1.0, -mi_me),
                    c_light = c_light, hyp_decay = 0.2, hyp_e_decay = he_crit,
                    beta_point_impl = 0.5,
                ) :
                TenMomentPhysics(
                    Eq; q_over_m = (1.0, -mi_me),
                    c_light = c_light, hyp_decay = 0.2, hyp_e_decay = he_crit,
                    beta_point_impl = 0.5, k0 = (1.0, 5.0),
                )
            solver = FluidSolver(grid, phys; solver_cfg = scfg, bc_cfg = bc_cfg)
            init_state!(
                solver, (x, y, z) -> begin
                    sech_y = abs(y) > 40.0 ? 0.0 : inv(cosh(y))
                    sech2 = sech_y * sech_y
                    tanh_y = tanh(y)
                    bx = tanh_y
                    bz = sqrt(Bg * Bg + sech2)
                    uxe = sech2 * tanh_y / bz
                    uze = sech2
                    if Eq === FiveMomentEq{2}
                        return SVector{18, Float64}(
                            1.0, 0.0, 0.0, 0.0, p_i,
                            rho_e_fac, uxe, 0.0, uze, p_e,
                            bx, 0.0, bz, 0.0, 0.0, 0.0, 0.0, 0.0,
                        )
                    else
                        return SVector{28, Float64}(
                            1.0, 0.0, 0.0, 0.0, p_i, 0.0, 0.0, p_i, 0.0, p_i,
                            rho_e_fac, uxe, 0.0, uze, p_e, 0.0, 0.0, p_e, 0.0, p_e,
                            bx, 0.0, bz, 0.0, 0.0, 0.0, 0.0, 0.0,
                        )
                    end
                end,
            )
            e0 = compute_totals(solver).total_energy
            while solver.time < t_end - 1.0e-12 && solver.step < 50000
                step!(solver; dt = min(solver.dt, t_end - solver.time))
            end
            ef = compute_totals(solver).total_energy
            @test abs(ef - e0) / e0 < 2.0e-3

            max_he = 0.0
            max_rq = 0.0
            min_rho = Inf
            min_p = Inf
            all_finite = true
            AMReX.each_fab(solver.state_new[1]; tiling = false) do _, vbx, arr
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    ri = arr[i, j, k, iFluidRho(Eq, 1)]
                    re = arr[i, j, k, iFluidRho(Eq, 2)]
                    he = arr[i, j, k, iHypE(Eq)]
                    if Eq === FiveMomentEq{2}
                        pf = min(arr[i, j, k, iFluidP(Eq, 1)], arr[i, j, k, iFluidP(Eq, 2)])
                    else
                        pf = min(
                            arr[i, j, k, iFluidPxx(Eq, 1)], arr[i, j, k, iFluidPyy(Eq, 1)], arr[i, j, k, iFluidPzz(Eq, 1)],
                            arr[i, j, k, iFluidPxx(Eq, 2)], arr[i, j, k, iFluidPyy(Eq, 2)], arr[i, j, k, iFluidPzz(Eq, 2)],
                        )
                    end
                    if !(isfinite(ri) && isfinite(re) && isfinite(he) && isfinite(pf))
                        all_finite = false
                    end
                    min_rho = min(min_rho, ri, re)
                    min_p = min(min_p, pf)
                    max_he = max(max_he, abs(he))
                    max_rq = max(max_rq, abs(ri - mi_me * re))
                end
            end
            @test all_finite
            @test min_rho > 0.0
            @test min_p > 0.0
            @test max_he < 1.0e-2
            @test max_rq < 1.0e-2
        end
    end
end
