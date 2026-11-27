@testset "Ten-Moment Multi-Fluid Maxwell Solver (Gkeyll Formulation)" begin
    @testset "Flux Consistency, Energy Trace Identity & Zero Allocations" begin
        Eq = TenMomentEq{2}
        phys = TenMomentPhysics(Eq; q_over_m = (1.0, -25.0), c_light = 10.0, k0 = (0.5, 2.0))
        # Fully anisotropic, non-gyrotropic SPD pressure tensors for both species
        w = SVector{28, Float64}(
            1.2, 0.3, -0.2, 0.15, 0.8, 0.12, -0.08, 0.5, 0.05, 0.6,
            0.048, -0.25, 0.4, -0.1, 0.4, -0.05, 0.03, 0.6, -0.04, 0.35,
            0.7, -0.4, 0.5,
            0.02, -0.03, 0.01,
            0.004, -0.002,
        )
        @test is_spd_pressure(0.8, 0.12, -0.08, 0.5, 0.05, 0.6)
        @test is_spd_pressure(0.4, -0.05, 0.03, 0.6, -0.04, 0.35)
        @test @allocated(is_spd_pressure(0.8, 0.12, -0.08, 0.5, 0.05, 0.6)) == 0

        u = @inferred prim_to_cons_state(phys, w)
        w_rt = @inferred cons_to_prim(phys, u)
        @test isapprox(w_rt, w; rtol = 1.0e-14)
        @test @allocated(prim_to_cons_state(phys, w)) == 0
        @test @allocated(cons_to_prim(phys, u)) == 0

        for dir in 1:3
            f_phys, u_phys = @inferred physical_flux(phys, w, dir)
            @test @allocated(physical_flux(phys, w, dir)) == 0

            # Exact trace identity: 0.5*(F[Pxx]+F[Pyy]+F[Pzz]) == u_d * E_hd + (P · u)_d
            for f in 1:2
                rho = w[iFluidRho(Eq, f)]
                ux = w[iFluidMx(Eq, f)]; uy = w[iFluidMy(Eq, f)]; uz = w[iFluidMz(Eq, f)]
                pxx = w[iFluidPxx(Eq, f)]; pxy = w[iFluidPxy(Eq, f)]; pxz = w[iFluidPxz(Eq, f)]
                pyy = w[iFluidPyy(Eq, f)]; pyz = w[iFluidPyz(Eq, f)]; pzz = w[iFluidPzz(Eq, f)]
                e_hd = 0.5 * (pxx + pyy + pzz) + 0.5 * rho * (ux^2 + uy^2 + uz^2)
                un = dir == 1 ? ux : (dir == 2 ? uy : uz)
                pu_d = if dir == 1
                    pxx * ux + pxy * uy + pxz * uz
                elseif dir == 2
                    pxy * ux + pyy * uy + pyz * uz
                else
                    pxz * ux + pyz * uy + pzz * uz
                end
                f_energy = 0.5 * (f_phys[iFluidPxx(Eq, f)] + f_phys[iFluidPyy(Eq, f)] + f_phys[iFluidPzz(Eq, f)])
                @test isapprox(f_energy, un * e_hd + pu_d; rtol = 1.0e-14)
            end

            for scheme in (RusanovFlux(), LindeFlux())
                fd = @inferred face_flux(phys, scheme, w, w, dir, (0.0, 0.0, 0.0))
                @test @allocated(face_flux(phys, scheme, w, w, dir, (0.0, 0.0, 0.0))) == 0
                for n in 1:nflux(Eq)
                    @test isapprox(fd[n], f_phys[n]; rtol = 1.0e-13, atol = 1.0e-14)
                end
                @test fd[icmax(phys)] >= phys.c_light
            end
        end

        # Zero allocations for update_cell, after_step_cell, and rotate_pressure_tensor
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
        @test @allocated(rotate_pressure_tensor(0.8, 0.12, -0.08, 0.5, 0.05, 0.6, 0.7, -0.4, 0.5, -25.0, 0.1)) == 0
    end

    @testset "Exact 3D Rodrigues Pressure Tensor Rotation (Wang et al. 2020)" begin
        # 1. Analytical solution for B = (0, 0, Bz):
        #    Pxx(t) = (Pxx0+Pyy0)/2 + (Pxx0-Pyy0)/2 cos(2Ωt) + Pxy0 sin(2Ωt)
        #    Pxy(t) = Pxy0 cos(2Ωt) - (Pxx0-Pyy0)/2 sin(2Ωt)
        #    Pzz(t) = Pzz0
        pxx0, pxy0, pxz0, pyy0, pyz0, pzz0 = 1.4, 0.25, -0.1, 0.6, 0.15, 0.9
        bz = 2.5; qm = 3.0; dt = 0.17
        omega = qm * bz
        rxx, rxy, rxz, ryy, ryz, rzz = rotate_pressure_tensor(
            pxx0, pxy0, pxz0, pyy0, pyz0, pzz0,
            0.0, 0.0, bz, qm, dt,
        )
        pxx_exact = 0.5 * (pxx0 + pyy0) + 0.5 * (pxx0 - pyy0) * cos(2 * omega * dt) + pxy0 * sin(2 * omega * dt)
        pyy_exact = 0.5 * (pxx0 + pyy0) - 0.5 * (pxx0 - pyy0) * cos(2 * omega * dt) - pxy0 * sin(2 * omega * dt)
        pxy_exact = pxy0 * cos(2 * omega * dt) - 0.5 * (pxx0 - pyy0) * sin(2 * omega * dt)
        @test isapprox(rxx, pxx_exact; atol = 1.0e-14)
        @test isapprox(ryy, pyy_exact; atol = 1.0e-14)
        @test isapprox(rxy, pxy_exact; atol = 1.0e-14)
        @test isapprox(rzz, pzz0; atol = 1.0e-14)

        # 2. General oblique 3D B: check ODE dP/dt = Ω P + P Ωᵀ and exact invariants at stiff |Ω|dt = 100
        bx, by, bz3 = 0.7, -1.2, 0.9
        qm3 = -25.0
        P0 = SMatrix{3, 3, Float64}(pxx0, pxy0, pxz0, pxy0, pyy0, pyz0, pxz0, pyz0, pzz0)
        # Ω v = qm (v × B)
        Om = qm3 * SMatrix{3, 3, Float64}(0.0, -bz3, by, bz3, 0.0, -bx, -by, bx, 0.0)
        dP_exact = Om * P0 + P0 * transpose(Om)

        eps_t = 1.0e-7
        rp = rotate_pressure_tensor(pxx0, pxy0, pxz0, pyy0, pyz0, pzz0, bx, by, bz3, qm3, eps_t)
        rm = rotate_pressure_tensor(pxx0, pxy0, pxz0, pyy0, pyz0, pzz0, bx, by, bz3, qm3, -eps_t)
        dP_fd = SMatrix{3, 3, Float64}(
            (rp[1] - rm[1]), (rp[2] - rm[2]), (rp[3] - rm[3]),
            (rp[2] - rm[2]), (rp[4] - rm[4]), (rp[5] - rm[5]),
            (rp[3] - rm[3]), (rp[5] - rm[5]), (rp[6] - rm[6]),
        ) / (2.0 * eps_t)
        @test isapprox(dP_fd, dP_exact; rtol = 1.0e-7)

        # Stiff rotation (|Ω| dt > 100): exact trace, det, Frobenius norm, and SPD preservation
        rs = rotate_pressure_tensor(pxx0, pxy0, pxz0, pyy0, pyz0, pzz0, bx, by, bz3, qm3, 3.0)
        Ps = SMatrix{3, 3, Float64}(rs[1], rs[2], rs[3], rs[2], rs[4], rs[5], rs[3], rs[5], rs[6])
        @test is_spd_pressure(rs...)
        @test isapprox(tr(Ps), tr(P0); rtol = 1.0e-13)
        @test isapprox(det(Ps), det(P0); rtol = 1.0e-13)
        @test isapprox(norm(Ps), norm(P0); rtol = 1.0e-13)

        # Zero-B edge case
        rz = rotate_pressure_tensor(pxx0, pxy0, pxz0, pyy0, pyz0, pzz0, 0.0, 0.0, 0.0, qm3, 1.0)
        @test rz == (pxx0, pxy0, pxz0, pyy0, pyz0, pzz0)
    end

    @testset "SPD Realizability Repair, Gkeyll Local k0 Closure & Reflecting Parity" begin
        # 1. SPD repair preserves diagonal trace when off-diagonal violates Sylvester's criterion
        pxx, pxy, pxz, pyy, pyz, pzz, rep = LingXiaoFluid._enforce_spd_pressure(1.0, 1.5, 0.2, 1.0, -0.3, 1.0, 1.0e-10)
        @test rep
        @test is_spd_pressure(pxx, pxy, pxz, pyy, pyz, pzz)
        @test isapprox(pxx + pyy + pzz, 3.0; atol = 1.0e-14)

        # Negative diagonal + NaN off-diagonal repair
        pxx2, pxy2, pxz2, pyy2, pyz2, pzz2, rep2 = LingXiaoFluid._enforce_spd_pressure(-0.5, NaN, 0.0, 0.2, 0.0, 0.3, 1.0e-8)
        @test rep2
        @test is_spd_pressure(pxx2, pxy2, pxz2, pyy2, pyz2, pzz2)
        @test pxx2 >= 1.0e-8 && pxy2 == 0.0

        # 2. Gkeyll local k0 Hammett-Perkins relaxation closure
        Eq = TenMomentEq{2}
        phys_0 = TenMomentPhysics(Eq; k0 = 0.0, nu_iso = 0.0)
        @test !LingXiaoFluid.has_after_step(phys_0)

        phys_k0 = TenMomentPhysics(Eq; k0 = (1.5, 4.0), nu_iso = (0.2, 0.0))
        @test LingXiaoFluid.has_after_step(phys_k0)
        u_aniso = SVector{28, Float64}(
            1.0, 0.0, 0.0, 0.0, 1.2, 0.2, -0.1, 0.6, 0.05, 0.3,
            0.04, 0.0, 0.0, 0.0, 0.5, -0.08, 0.04, 0.2, 0.02, 0.2,
            0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        )
        dt = 0.25
        u_rel = after_step_cell(phys_k0, u_aniso, dt)

        # Exact analytical check for fluid 1: p_iso = (1.2+0.6+0.3)/3 = 0.7, v_th = sqrt(0.7/1.0)
        p1_iso = 0.7
        nu1 = 1.5 * sqrt(p1_iso / 1.0) + 0.2
        dec1 = exp(-nu1 * dt)
        @test isapprox(u_rel[iFluidPxx(Eq, 1)], p1_iso + dec1 * (1.2 - p1_iso); rtol = 1.0e-14)
        @test isapprox(u_rel[iFluidPxy(Eq, 1)], dec1 * 0.2; rtol = 1.0e-14)
        @test isapprox(u_rel[iFluidPxx(Eq, 1)] + u_rel[iFluidPyy(Eq, 1)] + u_rel[iFluidPzz(Eq, 1)], 3 * p1_iso; rtol = 1.0e-14)
        @test is_spd_pressure(
            u_rel[iFluidPxx(Eq, 1)], u_rel[iFluidPxy(Eq, 1)], u_rel[iFluidPxz(Eq, 1)],
            u_rel[iFluidPyy(Eq, 1)], u_rel[iFluidPyz(Eq, 1)], u_rel[iFluidPzz(Eq, 1)],
        )

        # Stiff relaxation (dt = 1000): collapses cleanly to exact isotropic pressure tensor
        u_iso = after_step_cell(phys_k0, u_aniso, 1000.0)
        @test isapprox(u_iso[iFluidPxx(Eq, 1)], p1_iso; atol = 1.0e-13)
        @test isapprox(u_iso[iFluidPyy(Eq, 1)], p1_iso; atol = 1.0e-13)
        @test isapprox(u_iso[iFluidPzz(Eq, 1)], p1_iso; atol = 1.0e-13)
        @test abs(u_iso[iFluidPxy(Eq, 1)]) < 1.0e-13

        # 3. Reflecting BC parity for symmetric pressure tensor components
        @test LingXiaoFluid._reflect_sign(Eq, 1, iFluidPxx(Eq, 1)) == 1.0
        @test LingXiaoFluid._reflect_sign(Eq, 1, iFluidPxy(Eq, 1)) == -1.0
        @test LingXiaoFluid._reflect_sign(Eq, 1, iFluidPxz(Eq, 1)) == -1.0
        @test LingXiaoFluid._reflect_sign(Eq, 1, iFluidPyz(Eq, 1)) == 1.0
        @test LingXiaoFluid._reflect_sign(Eq, 2, iFluidPxy(Eq, 1)) == -1.0
        @test LingXiaoFluid._reflect_sign(Eq, 2, iFluidPxz(Eq, 1)) == 1.0
        @test LingXiaoFluid._reflect_sign(Eq, 2, iFluidPyz(Eq, 1)) == -1.0
        @test LingXiaoFluid._reflect_sign(Eq, 3, iFluidPxy(Eq, 1)) == 1.0
        @test LingXiaoFluid._reflect_sign(Eq, 3, iFluidPxz(Eq, 1)) == -1.0
        @test LingXiaoFluid._reflect_sign(Eq, 3, iFluidPyz(Eq, 1)) == -1.0
    end

    @testset "Point-Implicit Langmuir Oscillation (Zero Spurious Heating & Exact Energy)" begin
        Eq = TenMomentEq{2}
        phys = TenMomentPhysics(Eq; q_over_m = (1.0, -25.0), c_light = 10.0, beta_point_impl = 0.5, hyp_decay = 0.0)
        w0 = SVector{28, Float64}(
            1.0, 0.0, 0.0, 0.0, 0.3, 0.04, -0.02, 0.2, 0.01, 0.25,
            0.04, 0.0, 0.0, 0.0, 0.2, -0.02, 0.01, 0.3, -0.01, 0.15,
            0.0, 0.0, 0.0,
            0.25, 0.0, 0.0,
            0.0, 0.0,
        )
        u_cur = prim_to_cons_state(phys, w0)
        R0 = zero(SVector{nflux(Eq), Float64})
        fc0 = zero(SVector{nface_comp(phys), Float64})
        stage_cn = StageInfo(2, 2, true, true)
        e_tot(uv) = 0.5 * (uv[iFluidMx(Eq, 1)]^2 + uv[iFluidMy(Eq, 1)]^2 + uv[iFluidMz(Eq, 1)]^2) / uv[iFluidRho(Eq, 1)] +
            0.5 * (uv[iFluidMx(Eq, 2)]^2 + uv[iFluidMy(Eq, 2)]^2 + uv[iFluidMz(Eq, 2)]^2) / uv[iFluidRho(Eq, 2)] +
            0.5 * (uv[iEx(Eq)]^2 + uv[iEy(Eq)]^2 + uv[iEz(Eq)]^2) / phys.c_light2
        e0 = e_tot(u_cur)
        for _ in 1:20
            u_cur, bad = update_cell(
                phys, u_cur, u_cur, R0, (fc0, fc0, fc0), (fc0, fc0, fc0),
                (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), 0.05, stage_cn,
            )
            @test !bad
        end
        @test isapprox(e_tot(u_cur), e0; rtol = 1.0e-12)
        # Thermal pressure tensor untouched by uniform E field (zero spurious heating!)
        @test isapprox(u_cur[iFluidPxx(Eq, 1)], 0.3; atol = 1.0e-14)
        @test isapprox(u_cur[iFluidPxy(Eq, 2)], -0.02; atol = 1.0e-14)
    end

    @testset "1D Neutral Ten-Moment Gas Dynamics (Exact Conservative Energy & γ=3 Compression)" begin
        Eq = TenMomentEq{1}
        grid = FluidGrid(GridConfig(n_cells = (40, 1, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0), is_periodic = (true, true, true)))
        phys = TenMomentPhysics(Eq; q_over_m = (0.0,), c_light = 5.0, use_point_implicit = false)
        scfg = SolverConfig(n_order = 2, flux = FLUX_LINDE, limiter = LIMITER_MC, n_stage = 2, is_half_step = true, cfl = 0.4)
        solver = FluidSolver(grid, phys; solver_cfg = scfg)
        # Periodic density/velocity wave with shear (uy != 0) to generate off-diagonal Pxy
        init_state!(
            solver, (x, y, z) -> begin
                s = sin(2π * x)
                SVector{18, Float64}(
                    1.0 + 0.2 * s, 0.2 * cos(2π * x), 0.15 * s, 0.0,
                    0.5, 0.0, 0.0, 0.5, 0.0, 0.5,
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                )
            end
        )
        t0 = compute_totals(solver)
        run!(solver; max_steps = 20)
        t1 = compute_totals(solver)
        # Pure conservative 10-moment hyperbolic system conserves mass, momentum, AND total energy to machine precision!
        @test isapprox(t1.mass, t0.mass; rtol = 1.0e-12)
        @test isapprox(t1.momentum[1], t0.momentum[1]; atol = 1.0e-12)
        @test isapprox(t1.momentum[2], t0.momentum[2]; atol = 1.0e-12)
        @test isapprox(t1.total_energy, t0.total_energy; rtol = 1.0e-11)

        # Shear ∂uy/∂x must self-consistently generate off-diagonal Pxy != 0 and Pxx != Pyy!
        max_pxy = 0.0; max_aniso = 0.0; all_spd = true
        AMReX.each_fab(solver.state_new[1]) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx
                pxx = arr[i, j, k, iFluidPxx(Eq, 1)]; pxy = arr[i, j, k, iFluidPxy(Eq, 1)]
                pxz = arr[i, j, k, iFluidPxz(Eq, 1)]; pyy = arr[i, j, k, iFluidPyy(Eq, 1)]
                pyz = arr[i, j, k, iFluidPyz(Eq, 1)]; pzz = arr[i, j, k, iFluidPzz(Eq, 1)]
                all_spd &= is_spd_pressure(pxx, pxy, pxz, pyy, pyz, pzz)
                max_pxy = max(max_pxy, abs(pxy))
                max_aniso = max(max_aniso, abs(pxx - pyy))
            end
        end
        @test all_spd
        @test max_pxy > 1.0e-3
        @test max_aniso > 1.0e-3
    end

    @testset "1D Two-Fluid Ten-Moment Brio-Wu Shock Tube (Rusanov & Linde/HLL)" begin
        Eq = TenMomentEq{2}
        gcfg = GridConfig(
            n_cells = (48, 1, 1),
            prob_lo = (-0.5, 0.0, 0.0), prob_hi = (0.5, 1.0, 1.0),
            is_periodic = (false, true, true),
        )
        bccfg = BCConfig(xlo = BC_FLOAT, xhi = BC_FLOAT)

        for flx in (FLUX_RUSANOV, FLUX_LINDE)
            grid = FluidGrid(gcfg)
            phys = TenMomentPhysics(Eq; q_over_m = (1.0, -25.0), c_light = 10.0, beta_point_impl = 0.5, k0 = (1.0, 5.0))
            scfg = SolverConfig(n_order = 2, flux = flx, limiter = LIMITER_MINMOD, n_stage = 2, is_half_step = true, cfl = 0.4)
            solver = FluidSolver(grid, phys; solver_cfg = scfg, bc_cfg = bccfg)
            init_state!(solver, TenMomentShockTubeIC(x0 = 0.0, mass_ratio = 25.0))
            t0 = compute_totals(solver)
            run!(solver; max_steps = 15)
            t1 = compute_totals(solver)

            all_spd = true
            aniso_dev = false
            offdiag_dev = false
            AMReX.each_fab(solver.state_new[1]) do _, vbx, arr
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    for f in 1:2
                        r = arr[i, j, k, iFluidRho(Eq, f)]
                        pxx = arr[i, j, k, iFluidPxx(Eq, f)]; pxy = arr[i, j, k, iFluidPxy(Eq, f)]
                        pxz = arr[i, j, k, iFluidPxz(Eq, f)]; pyy = arr[i, j, k, iFluidPyy(Eq, f)]
                        pyz = arr[i, j, k, iFluidPyz(Eq, f)]; pzz = arr[i, j, k, iFluidPzz(Eq, f)]
                        if !(isfinite(r) && r > 0 && is_spd_pressure(pxx, pxy, pxz, pyy, pyz, pzz))
                            all_spd = false
                        end
                        abs(pxx - pyy) > 1.0e-5 && (aniso_dev = true)
                        (abs(pxy) + abs(pxz) + abs(pyz)) > 1.0e-6 && (offdiag_dev = true)
                    end
                end
            end
            @test all_spd
            @test aniso_dev
            @test offdiag_dev
            @test isapprox(t1.mass, t0.mass; rtol = 1.0e-3)
        end
    end

    @testset "2D Ten-Moment GEM Magnetic Reconnection (Wang et al. 2015 Gkeyll Benchmark)" begin
        Eq = TenMomentEq{2}
        Lx = 12.8; Ly = 6.4
        gcfg = GridConfig(
            n_cells = (24, 16, 1),
            prob_lo = (-0.5 * Lx, -0.5 * Ly, 0.0), prob_hi = (0.5 * Lx, 0.5 * Ly, 1.0),
            is_periodic = (true, false, true),
            max_grid_size = 16,
        )
        bccfg = BCConfig(ylo = BC_REFLECT, yhi = BC_REFLECT)
        grid = FluidGrid(gcfg)
        phys = TenMomentPhysics(
            Eq;
            q_over_m = (1.0, -25.0),
            c_light = 10.0,
            beta_point_impl = 0.5,
            k0 = (0.5, 2.5),
        )
        scfg = SolverConfig(n_order = 2, flux = FLUX_LINDE, limiter = LIMITER_MINMOD, n_stage = 2, is_half_step = true, cfl = 0.35)
        solver = FluidSolver(grid, phys; solver_cfg = scfg, bc_cfg = bccfg)
        init_state!(solver, TenMomentGemReconnectIC(Lx = Lx, Ly = Ly, mass_ratio = 25.0))

        t0 = compute_totals(solver)
        run!(solver; max_steps = 10)
        t1 = compute_totals(solver)

        @test isapprox(t1.mass, t0.mass; rtol = 1.0e-9)
        @test isapprox(t1.total_energy, t0.total_energy; rtol = 0.05)

        all_spd = true
        max_offdiag_e = 0.0
        AMReX.each_fab(solver.state_new[1]) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx
                for f in 1:2
                    pxx = arr[i, j, k, iFluidPxx(Eq, f)]; pxy = arr[i, j, k, iFluidPxy(Eq, f)]
                    pxz = arr[i, j, k, iFluidPxz(Eq, f)]; pyy = arr[i, j, k, iFluidPyy(Eq, f)]
                    pyz = arr[i, j, k, iFluidPyz(Eq, f)]; pzz = arr[i, j, k, iFluidPzz(Eq, f)]
                    all_spd &= is_spd_pressure(pxx, pxy, pxz, pyy, pyz, pzz)
                    if f == 2
                        max_offdiag_e = max(max_offdiag_e, abs(pxy), abs(pxz), abs(pyz))
                    end
                end
            end
        end
        @test all_spd
        # Reconnection dynamics must excite non-gyrotropic off-diagonal electron pressure tensor components!
        @test max_offdiag_e > 1.0e-6
    end

    @testset "2-Level AMR Subcycling & IDL Output" begin
        Eq = TenMomentEq{2}
        gcfg = GridConfig(
            n_cells = (16, 16, 1),
            prob_lo = (-1.0, -1.0, 0.0), prob_hi = (1.0, 1.0, 1.0),
            is_periodic = (true, true, true),
            max_level = 1, max_grid_size = 8,
        )
        shapes = AbstractGeoShape[BoxShape((-0.5, -0.5, -1.0), (0.5, 0.5, 2.0))]
        grid = FluidGrid(gcfg; refine_shapes = shapes)
        phys = TenMomentPhysics(Eq; q_over_m = (1.0, -25.0), c_light = 5.0, k0 = (0.5, 2.0))
        scfg = SolverConfig(
            n_order = 2, flux = FLUX_LINDE, limiter = LIMITER_MINMOD,
            n_stage = 2, is_half_step = true, cfl = 0.3, use_subcycling = true,
        )
        solver = FluidSolver(grid, phys; solver_cfg = scfg)
        init_state!(
            solver, (x, y, z) -> begin
                p = 0.3 + 0.05 * exp(-(x * x + y * y) / 0.1)
                SVector{28, Float64}(
                    1.0, 0.0, 0.0, 0.0, 1.1 * p, 0.02 * p, 0.0, 0.9 * p, 0.0, p,
                    0.04, 0.0, 0.0, 0.0, 0.9 * p, -0.02 * p, 0.0, 1.1 * p, 0.0, p,
                    0.5, 0.1 * sin(π * y), 0.2,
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
        outpath = joinpath(outdir, "tenmoment_check.out")
        write_idl_out(solver, outpath; lev = 0)
        @test isfile(outpath) && filesize(outpath) > 0
        rm(outdir; recursive = true, force = true)
    end

    @testset "3D TenMoment, SSP-RK2, FOFC & correct_electron_fluid!" begin
        Eq = TenMomentEq{2}
        grid = FluidGrid(GridConfig(n_cells = (8, 8, 8), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0), is_periodic = (true, true, true), max_grid_size = 8))
        phys = TenMomentPhysics(Eq; q_over_m = (1.0, -25.0), c_light = 5.0, k0 = (0.5, 2.0))
        scfg = SolverConfig(n_order = 2, flux = FLUX_LINDE, limiter = LIMITER_MINMOD, n_stage = 2, is_half_step = false, cfl = 0.3, use_fofc = true)
        solver = FluidSolver(grid, phys; solver_cfg = scfg)
        init_state!(
            solver, (x, y, z) -> begin
                s = 0.05 * sin(2π * z)
                SVector{28, Float64}(
                    1.0, 0.0, s, 0.0, 0.25, 0.01, -0.01, 0.2, 0.01, 0.3,
                    0.04, 0.0, 0.0, 0.0, 0.2, -0.01, 0.01, 0.25, -0.01, 0.2,
                    0.3, 0.2 + 0.05 * cos(2π * z), 0.5,
                    0.0, 0.0, 0.0, 0.0, 0.0,
                )
            end
        )
        correct_electron_fluid!(solver; correct_efield = true)
        t0 = compute_totals(solver)
        run!(solver; max_steps = 3)
        t1 = compute_totals(solver)
        @test isapprox(t1.mass, t0.mass; rtol = 1.0e-10)
        @test isfinite(t1.total_energy)
    end

    @testset "Exact Force-Balance Equilibrium, Conservative SSP-RK2/RK3, HypB Parity & No-Floor FOFC" begin
        Eq = TenMomentEq{2}
        phys = TenMomentPhysics(Eq; q_over_m = (1.0, -25.0), c_light = 10.0, beta_point_impl = 0.5, hyp_decay = 0.0)
        # 1. Exact two-fluid Harris-sheet cell force balance (R_M + S_M = 0, R_E + S_E = 0):
        #    Must preserve momentum, E, and full pressure tensor to machine precision even at |Ω_ce Δt| = 100
        w_eq = SVector{28, Float64}(
            1.0, 0.0, 0.0, 1.0, 0.5, 0.0, 0.0, 0.5, 0.0, 0.5,
            0.04, 0.0, 0.0, -1.0, 0.1, 0.0, 0.0, 0.1, 0.0, 0.1,
            1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        )
        u_eq = prim_to_cons_state(phys, w_eq)
        R_eq = MVector{28, Float64}(zeros(28))
        R_eq[iFluidMy(Eq, 1)] = -1.0; R_eq[iFluidPyz(Eq, 1)] = -1.0
        R_eq[iFluidMy(Eq, 2)] = -1.0; R_eq[iFluidPyz(Eq, 2)] = 1.0
        R_eq[iEz(Eq)] = 200.0
        R_s = SVector{28, Float64}(R_eq)
        fc0 = zero(SVector{nface_comp(phys), Float64})
        stage2 = StageInfo(2, 2, true, true)
        for dt in (0.007, 0.05, 4.0)
            un, is_bad = update_cell(phys, u_eq, u_eq, R_s, (fc0, fc0, fc0), (fc0, fc0, fc0), (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), dt, stage2)
            @test !is_bad
            @test maximum(abs.(un .- u_eq)) < 1.0e-14
        end
        stage_rk2 = StageInfo(2, 2, false, true)
        update_cell(phys, u_eq, u_eq, R_s, (fc0, fc0, fc0), (fc0, fc0, fc0), (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), 0.05, stage_rk2)
        @test @allocated(update_cell(phys, u_eq, u_eq, R_s, (fc0, fc0, fc0), (fc0, fc0, fc0), (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), 0.05, stage_rk2)) == 0

        # 2. Exact conservative energy under SSP-RK2 and SSP-RK3 (neutral 1D shear wave)
        Eq1 = TenMomentEq{1}
        grid1 = FluidGrid(GridConfig(n_cells = (32, 1, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0), is_periodic = (true, true, true)))
        phys1 = TenMomentPhysics(Eq1; q_over_m = (0.0,), c_light = 5.0, use_point_implicit = false)
        for n_stage in (2, 3)
            sc = SolverConfig(n_order = 2, flux = FLUX_LINDE, limiter = LIMITER_MC, n_stage = n_stage, is_half_step = false, cfl = 0.4)
            s = FluidSolver(grid1, phys1; solver_cfg = sc)
            init_state!(
                s, (x, y, z) -> begin
                    sv = sin(2π * x)
                    SVector{18, Float64}(1.0 + 0.3 * sv, 0.5 * cos(2π * x), 0.3 * sv, 0.0, 0.5, 0.0, 0.0, 0.5, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                end
            )
            t0 = compute_totals(s)
            run!(s; max_steps = 20)
            t1 = compute_totals(s)
            @test isapprox(t1.mass, t0.mass; rtol = 1.0e-12)
            @test isapprox(t1.total_energy, t0.total_energy; rtol = 1.0e-12)
        end

        # 3. Reflecting wall GLM parity: HypB is EVEN (+1), HypE is ODD (-1)
        for dir in 1:3
            @test LingXiaoFluid._reflect_sign(Eq, dir, iHypB(Eq)) == 1.0
            @test LingXiaoFluid._reflect_sign(Eq, dir, iHypE(Eq)) == -1.0
        end

        # 4. Negative rho_min/p_min (no-floor FOFC mode) flags is_bad and returns strictly SPD state
        phys_nf = TenMomentPhysics(Eq1; rho_min = -1.0, p_min = -1.0, use_point_implicit = false)
        u_bad = SVector{18, Float64}(0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.5, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        R_bad = SVector{18, Float64}(-10.0, 0.0, 0.0, 0.0, -10.0, 0.0, 0.0, -10.0, 0.0, -10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        fc1 = zero(SVector{nface_comp(phys_nf), Float64})
        un, is_bad = update_cell(phys_nf, u_bad, u_bad, R_bad, (fc1, fc1, fc1), (fc1, fc1, fc1), (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), 0.1, stage2)
        @test is_bad
        @test un[iFluidRho(Eq1, 1)] > 0.0
        @test is_spd_pressure(
            un[iFluidPxx(Eq1, 1)], un[iFluidPxy(Eq1, 1)], un[iFluidPxz(Eq1, 1)],
            un[iFluidPyy(Eq1, 1)], un[iFluidPyz(Eq1, 1)], un[iFluidPzz(Eq1, 1)],
        )

        # 5. Default fixed_state is strictly realizable
        @test phys1.fixed_state[iFluidRho(Eq1, 1)] == 1.0
        @test is_spd_pressure(
            phys1.fixed_state[iFluidPxx(Eq1, 1)], phys1.fixed_state[iFluidPxy(Eq1, 1)], phys1.fixed_state[iFluidPxz(Eq1, 1)],
            phys1.fixed_state[iFluidPyy(Eq1, 1)], phys1.fixed_state[iFluidPyz(Eq1, 1)], phys1.fixed_state[iFluidPzz(Eq1, 1)],
        )
    end

    @testset "Diagnostics (compute_ground_mag & trace_field_line)" begin
        Eq = TenMomentEq{2}
        grid = FluidGrid(
            GridConfig(
                n_cells = (16, 16, 1),
                prob_lo = (-4.0, -4.0, 0.0), prob_hi = (4.0, 4.0, 1.0),
                is_periodic = (true, true, true), max_grid_size = 8,
            )
        )
        phys = TenMomentPhysics(Eq; q_over_m = (1.0, -25.0), c_light = 5.0)
        solver = FluidSolver(grid, phys)

        # 1. Uniform oblique B = (0.6, 0.8, 0.0): curl B = 0 and linear field-line trace
        init_state!(
            solver, (x, y, z) -> SVector{28, Float64}(
                1.0, 0.0, 0.0, 0.0, 0.4, 0.0, 0.0, 0.4, 0.0, 0.4,
                0.04, 0.0, 0.0, 0.0, 0.3, 0.0, 0.0, 0.3, 0.0, 0.3,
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
            solver, (x, y, z) -> SVector{28, Float64}(
                1.0, 0.0, 0.0, 0.0, 0.4, 0.02, 0.0, 0.35, 0.0, 0.45,
                0.04, 0.0, 0.0, 0.0, 0.3, -0.01, 0.0, 0.35, 0.0, 0.25,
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
        ic_nonunif = (x, y, z) -> SVector{28, Float64}(
            1.0, 0.0, 0.0, 0.0, 0.4, 0.02, 0.0, 0.35, 0.0, 0.45,
            0.04, 0.0, 0.0, 0.0, 0.3, -0.01, 0.0, 0.35, 0.0, 0.25,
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
        scfg = SolverConfig(n_order = 2, flux = FLUX_LINDE, limiter = LIMITER_MINMOD, n_stage = 2, is_half_step = true, cfl = 0.3)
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
end
