using Exosphere
using IonosphereElectrodynamics
using Krylov
using MagnetostaticsCore: MagnetostaticsCore

@testset "M2C: FluidExosphereSource & FluidIonosphereCoupler" begin
    if !AMReX.amrex_initialized()
        AMReX.amrex_init(false)
    end

    @testset "FluidExosphereSource Conservative Coupling & Kinetic Masking" begin
        # Two-way Cartesian neutral grid matched to 4x4x4 FluidGrid on [-2, 2]^3 (dx = 1.0, cell centers -1.5:1.0:1.5)
        ngrid = CartesianNeutralGrid((-1.5, -1.5, -1.5), (1.0, 1.0, 1.0), (4, 4, 4))
        g_neu = GriddedNeutralField(ngrid, 1; masses = [1.0], two_way = true)
        g_neu.n .= 2.0
        g_neu.T .= 0.5
        g_neu.u .= Ref(SVector{3, Float64}(0.25, -0.1, 0.0))

        ch = (Photoionization(0.05), ResonantChargeExchange(0.2), ElasticCollision(0.1))
        exo_src = FluidExosphereSource(g_neu, ch; m_ion = 1.0, kB = 1.0)

        grid = FluidGrid(GridConfig(n_cells = (4, 4, 4), prob_lo = (-2.0, -2.0, -2.0), prob_hi = (2.0, 2.0, 2.0), is_periodic = (true, true, true), max_grid_size = 4))
        phys = MhdPhysics(MhdEq; gamma = 5.0 / 3.0)
        solver = FluidSolver(grid, phys; exosphere = exo_src)
        init_state!(solver, (x, y, z) -> SVector{8, Float64}(1.5, -0.4, 0.2, 0.1, 0.0, 0.0, 0.5, 0.8))

        tot_before = compute_totals(solver)
        dt = 0.01
        reset_sources!(g_neu.sources)
        apply_exosphere_sources!(solver, exo_src, dt)
        tot_after = compute_totals(solver)

        # Conservative sum: Δ(Fluid mass/mom/energy) + Δ(Neutral deposited mass/mom/energy) ≈ 0
        dm_neu = sum(g_neu.sources.dn) * dt
        dpx_neu = sum(g_neu.sources.dmom_x) * dt
        dpy_neu = sum(g_neu.sources.dmom_y) * dt
        dpz_neu = sum(g_neu.sources.dmom_z) * dt
        dE_neu = sum(g_neu.sources.dE) * dt
        dV = 1.0

        dm_fl = tot_after.mass - tot_before.mass
        dpx_fl = tot_after.momentum[1] - tot_before.momentum[1]
        dpy_fl = tot_after.momentum[2] - tot_before.momentum[2]
        dpz_fl = tot_after.momentum[3] - tot_before.momentum[3]
        dE_fl = tot_after.total_energy - tot_before.total_energy

        @test dm_fl > 0.0
        @test isapprox(dm_fl + dm_neu * dV, 0.0; atol = 1.0e-12)
        @test isapprox(dpx_fl + dpx_neu * dV, 0.0; atol = 1.0e-12)
        @test isapprox(dpy_fl + dpy_neu * dV, 0.0; atol = 1.0e-12)
        @test isapprox(dpz_fl + dpz_neu * dV, 0.0; atol = 1.0e-12)
        @test isapprox(dE_fl + dE_neu * dV, 0.0; atol = 1.0e-11)

        # Test skip_kinetic_active = true leaves kinetic_active cells untouched
        grid_m = FluidGrid(GridConfig(n_cells = (4, 4, 4), prob_lo = (-2.0, -2.0, -2.0), prob_hi = (2.0, 2.0, 2.0), is_periodic = (true, true, true), max_grid_size = 4))
        mark_pic_region!(grid_m, [BoxShape((-2.0, -2.0, -2.0), (2.0, 2.0, 2.0))])
        g_neu2 = GriddedNeutralField(ngrid, 1; masses = [1.0], two_way = true)
        g_neu2.n .= 2.0
        g_neu2.T .= 0.5
        exo_skip = FluidExosphereSource(g_neu2, ch; m_ion = 1.0, kB = 1.0, skip_kinetic_active = true)
        sol_skip = FluidSolver(grid_m, phys; exosphere = exo_skip)
        init_state!(sol_skip, (x, y, z) -> SVector{8, Float64}(1.5, -0.4, 0.2, 0.1, 0.0, 0.0, 0.5, 0.8))
        b_skip = compute_totals(sol_skip)
        apply_exosphere_sources!(sol_skip, exo_skip, dt)
        a_skip = compute_totals(sol_skip)
        @test a_skip.mass == b_skip.mass
        @test sum(abs, g_neu2.sources.dn) == 0.0

        # Test MultiIonEq{2, true} exosphere coupling
        phys_mi = MultiIonPhysics(MultiIonPeEq; mass_ion = (1.0, 16.0), charge_ion = (1.0, 1.0))
        exo_mi_field = GriddedNeutralField(ngrid, 2; masses = [1.0, 16.0], two_way = false)
        exo_mi_field.n[:, :, :, 1] .= 1.0
        exo_mi_field.n[:, :, :, 2] .= 0.5
        exo_mi_field.T .= 0.2
        exo_mi = FluidExosphereSource(exo_mi_field, [Photoionization(0.1), Photoionization(0.05)]; species_map = [1, 2])
        sol_mi = FluidSolver(grid, phys_mi; exosphere = exo_mi)
        init_state!(sol_mi, (x, y, z) -> SVector{14, Float64}(1.0, 0.0, 0.0, 0.0, 0.2, 0.5, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.5, 0.1))
        m_before = compute_totals(sol_mi).mass
        step!(sol_mi; dt = 0.01)
        m_after = compute_totals(sol_mi).mass
        @test m_after > m_before
    end

    @testset "FluidIonosphereCoupler 3D Dipole & Body E×B BC" begin
        g_cfg = GridConfig(
            n_cells = (12, 12, 12),
            prob_lo = (-6.0, -6.0, -6.0),
            prob_hi = (6.0, 6.0, 6.0),
            is_periodic = (false, false, false),
            max_grid_size = 12,
            use_body = true,
            body_radius = 1.5,
        )
        grid = FluidGrid(g_cfg)
        sw = SVector{8, Float64}(1.0, -1.0, 0.0, 0.0, 0.0, 0.0, -0.05, 0.1)
        bs = SVector{8, Float64}(2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2)
        phys = MhdPhysics(
            MhdEq;
            use_b0 = true, dipole_moment = (0.0, 0.0, -2.0),
            use_boris_simple = true, c_light = 10.0,
            body_state = bs, solar_wind = sw,
        )
        bc_cfg = BCConfig(xlo = BC_FLOAT, xhi = BC_INFLOW, ylo = BC_FLOAT, yhi = BC_FLOAT, zlo = BC_FLOAT, zhi = BC_FLOAT)

        icfg = IonosphereConfig(; n_theta_hem = 13, n_phi = 24, conductance = UniformConductance(5.0, 2.0))
        isolver = IonosphereSolver(icfg; r_iono = 0.75, dipole_moment = (0.0, 0.0, -2.0))
        coupler = FluidIonosphereCoupler(isolver; r_fac = 2.5, fac_scale = 1.0, u_scale = 1.0, u_max = 0.5)

        solver = FluidSolver(
            grid, phys;
            solver_cfg = SolverConfig(flux = FLUX_LINDE, limiter = LIMITER_MC3, cfl = 0.4),
            bc_cfg = bc_cfg,
            ionosphere = coupler,
        )
        # Seed twisted B1 perturbation so ∇×B1 has non-zero J_parallel at r_fac = 2.5
        init_state!(
            solver, (x, y, z) -> begin
                r2 = x * x + y * y + z * z + 1.0
                bx1 = -0.05 * y / r2
                by1 = 0.05 * x / r2
                bz1 = -0.05 + 0.02 * (x * z) / r2
                SVector{8, Float64}(1.0, -0.5, 0.0, 0.0, bx1, by1, bz1, 0.1)
            end
        )

        @test update_ionosphere!(coupler, solver; force = true)
        @test maximum(abs, isolver.jr_outward) > 0.0
        @test maximum(abs, isolver.phi_pot) > 0.0

        fill_ghost_cells!(solver, solver.time)

        # Verify body cell velocities got non-zero E×B velocity orthogonal to B0
        max_u_body = 0.0
        max_u_dot_b = 0.0
        plo = AMReX.prob_lo(grid, 0)
        dx = AMReX.cell_size(grid, 0)
        AMReX.each_fab(solver.state_new[1]) do mfi, vbx, arr
            sarr = AMReX.iarray4(grid.cell_status[1], mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                if Bit.is_body(sarr[i, j, k, 1])
                    rho = arr[i, j, k, 1]
                    ux = arr[i, j, k, 2] / rho
                    uy = arr[i, j, k, 3] / rho
                    uz = arr[i, j, k, 4] / rho
                    umag = sqrt(ux * ux + uy * uy + uz * uz)
                    umag > max_u_body && (max_u_body = umag)
                    xc, yc, zc = LingXiaoFluid.cell_center(plo, dx, i, j, k)
                    b0 = eval_b0(phys, xc, yc, zc)
                    bmag = sqrt(b0[1]^2 + b0[2]^2 + b0[3]^2)
                    if bmag > 0.0 && umag > 1.0e-12
                        d = abs(ux * b0[1] + uy * b0[2] + uz * b0[3]) / (umag * bmag)
                        d > max_u_dot_b && (max_u_dot_b = d)
                    end
                end
            end
        end
        @test max_u_body > 0.0
        @test max_u_dot_b < 1.0e-12

        # Advance 2 steps continuously with ionosphere enabled
        dt1 = step!(solver)
        dt2 = step!(solver)
        @test dt1 > 0.0 && dt2 > 0.0 && solver.step == 2
        tots = compute_totals(solver)
        @test isfinite(tots.mass) && all(isfinite, tots.momentum) && isfinite(tots.total_energy)

        # Verify apply_ionosphere_body_bc! respects body_fix_b = false
        g_nofix = FluidGrid(
            GridConfig(
                n_cells = (16, 16, 16), prob_lo = (-4.0, -4.0, -4.0), prob_hi = (4.0, 4.0, 4.0),
                is_periodic = (false, false, false), max_grid_size = 8,
                use_body = true, body_radius = 1.0, body_fix_b = false,
            ),
        )
        s_nofix = FluidSolver(
            g_nofix, phys;
            solver_cfg = SolverConfig(flux = FLUX_LINDE, limiter = LIMITER_MC3, cfl = 0.4),
            bc_cfg = bc_cfg,
            ionosphere = coupler,
        )
        b_sentinel = (0.123, -0.456, 0.789)
        init_state!(s_nofix, (x, y, z) -> SVector{8, Float64}(1.0, 0.0, 0.0, 0.0, b_sentinel[1], b_sentinel[2], b_sentinel[3], 0.1))
        apply_ionosphere_body_bc!(s_nofix.state_new[1], g_nofix, 0, phys, coupler)
        n_checked = 0
        AMReX.each_fab(s_nofix.state_new[1]) do mfi, vbx, arr
            sarr = AMReX.iarray4(g_nofix.cell_status[1], mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                if Bit.is_body(sarr[i, j, k, 1])
                    n_checked += 1
                    @test arr[i, j, k, iBx(MhdEq)] == b_sentinel[1]
                    @test arr[i, j, k, iBy(MhdEq)] == b_sentinel[2]
                    @test arr[i, j, k, iBz(MhdEq)] == b_sentinel[3]
                end
            end
        end
        @test n_checked > 0
    end

    @testset "Ionosphere is solved and applied on the $name path" for (name, max_level, scfg) in (
            ("subcycled", 1, SolverConfig(n_order = 1, cfl = 0.4, use_subcycling = true)),
            (
                "implicit", 0,
                SolverConfig(n_order = 1, cfl = 0.4, use_implicit = true, use_bilu = false, impl_max_iter = 5),
            ),
        )
        grid = FluidGrid(
            GridConfig(
                n_cells = (8, 8, 8), prob_lo = (-4.0, -4.0, -4.0), prob_hi = (4.0, 4.0, 4.0),
                is_periodic = (false, false, false), max_level = max_level, max_grid_size = 16,
                use_body = true, body_radius = 1.5,
            );
            refine_shapes = AbstractGeoShape[SphereShape((0.0, 0.0, 0.0), 1.8)],
        )
        @test n_levels(grid) == max_level + 1
        phys = MhdPhysics(
            MhdEq;
            use_b0 = true, dipole_moment = (0.0, 0.0, -2.0),
            body_state = SVector{8, Float64}(2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2),
        )
        isolver = IonosphereSolver(
            IonosphereConfig(; n_theta_hem = 9, n_phi = 12, conductance = UniformConductance(5.0, 2.0));
            r_iono = 0.75, dipole_moment = (0.0, 0.0, -2.0),
        )
        coupler = FluidIonosphereCoupler(isolver; r_fac = 2.5, u_max = 0.5)
        bc = BCConfig(xlo = BC_FLOAT, xhi = BC_FLOAT, ylo = BC_FLOAT, yhi = BC_FLOAT, zlo = BC_FLOAT, zhi = BC_FLOAT)
        solver = FluidSolver(grid, phys; solver_cfg = scfg, bc_cfg = bc, ionosphere = coupler)
        init_state!(
            solver, (x, y, z) -> begin
                r2 = x * x + y * y + z * z + 1.0
                SVector{8, Float64}(1.0, 0.0, 0.0, 0.0, -0.05 * y / r2, 0.05 * x / r2, 0.02 * x * z / r2, 0.1)
            end
        )
        for n in 1:2
            step!(solver)
            @test coupler.last_solve_step == solver.step - 1 == n - 1
        end

        # The body is at rest unless the convection velocity is applied to it.
        for lev in 0:max_level
            max_mom = 0.0
            AMReX.each_fab(solver.state_new[lev + 1]) do mfi, vbx, arr
                sarr = AMReX.iarray4(grid.cell_status[lev + 1], mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    Bit.is_body(sarr[i, j, k, 1]) || continue
                    max_mom = max(max_mom, abs(arr[i, j, k, 2]), abs(arr[i, j, k, 3]))
                end
            end
            @test max_mom > 0.0
        end
    end
end

function _check_b0_alloc(phys, x, y, z)
    eval_b0(phys, x, y, z)
    return @allocated eval_b0(phys, x, y, z)
end

function _check_m3a_solver_alloc(solver, dt)
    compute_dt(solver)
    advance!(solver, dt)
    return (@allocated compute_dt(solver)), (@allocated advance!(solver, dt))
end

@testset "M3A: MagnetostaticsCore AbstractMagneticField in MhdPhysics" begin
    if !AMReX.amrex_initialized()
        AMReX.amrex_init(false)
    end

    dip = MagnetostaticsCore.Dipole(SVector(0.0, 0.0, -0.5); r_min = 1.0e-6, k = 1.0)
    phys_core = MhdPhysics(MhdEq; b0_field = dip)
    phys_legacy = MhdPhysics(MhdEq; use_b0 = true, dipole_moment = (0.0, 0.0, -0.5))

    @test has_b0(phys_core)
    @test collect(eval_b0(phys_core, 1.3, -0.4, 0.6)) ≈ collect(eval_b0(phys_legacy, 1.3, -0.4, 0.6)) atol = 1.0e-14

    comp = MagnetostaticsCore.CompositeField((dip, MagnetostaticsCore.UniformField(SVector(0.0, 0.0, -0.1))))
    phys_comp = MhdPhysics(MhdEq; b0_field = comp)
    @test has_b0(phys_comp)
    @test collect(eval_b0(phys_comp, 1.3, -0.4, 0.6)) ≈ collect(eval_b0(phys_legacy, 1.3, -0.4, 0.6)) .+ [0.0, 0.0, -0.1] atol = 1.0e-14
    @test _check_b0_alloc(phys_comp, 1.3, -0.4, 0.6) == 0

    g = FluidGrid(
        GridConfig(
            n_cells = (8, 8, 8), prob_lo = (-4.0, -4.0, -4.0), prob_hi = (4.0, 4.0, 4.0),
            is_periodic = (false, false, false), max_grid_size = 8,
            use_body = true, body_radius = 1.0,
        )
    )
    sw = SVector{8, Float64}(1.0, -1.0, 0.0, 0.0, 0.0, 0.0, -0.1, 0.1)
    bs = SVector{8, Float64}(2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2)
    phys_sim = MhdPhysics(MhdEq; b0_field = dip, use_boris_simple = true, c_light = 10.0, body_state = bs, solar_wind = sw)
    bc = BCConfig(xlo = BC_FLOAT, xhi = BC_INFLOW, ylo = BC_FLOAT, yhi = BC_FLOAT, zlo = BC_FLOAT, zhi = BC_FLOAT)
    solver = FluidSolver(g, phys_sim; solver_cfg = SolverConfig(flux = FLUX_LINDE, limiter = LIMITER_MC3, use_threading = false), bc_cfg = bc)
    init_state!(solver, (x, y, z) -> sw)
    dt = @inferred compute_dt(solver)
    a_dt, a_adv = _check_m3a_solver_alloc(solver, dt)
    @test a_dt == 0
    @test a_adv == 0
    tots = compute_totals(solver)
    @test isfinite(tots.mass) && isfinite(tots.total_energy)
end

@testset "Multi-Fluid Split LineDipole2D B0 & Separate body_state" begin
    if !AMReX.amrex_initialized()
        AMReX.amrex_init(false)
    end

    ldip = MagnetostaticsCore.LineDipole2D(SVector(0.0, -20.0); r_min = 0.5, k = 1.0)
    g2 = FluidGrid(
        GridConfig(
            n_cells = (12, 12, 1),
            prob_lo = (-6.0, -6.0, -0.5),
            prob_hi = (6.0, 6.0, 0.5),
            is_periodic = (false, false, true),
            max_grid_size = 12,
            use_body = true,
            body_radius = 1.5,
        )
    )
    bc2 = BCConfig(
        xlo = BC_INFLOW, xhi = BC_FLOAT,
        ylo = BC_FLOAT, yhi = BC_FLOAT,
        zlo = BC_PERIODIC, zhi = BC_PERIODIC,
    )

    @testset "MultiIonPhysics with LineDipole2D & trace-species CFL" begin
        sw_mi = SVector{14, Float64}(
            1.0, 1.0, 0.0, 0.0, 0.1,
            1.0e-4, 1.0, 0.0, 0.0, 1.0e-4,
            0.0, -1.0, 0.0, 0.1,
        )
        bs_mi = SVector{14, Float64}(
            0.5, 0.0, 0.0, 0.0, 0.1,
            0.5, 0.0, 0.0, 0.0, 0.1,
            0.0, 0.0, 0.0, 0.1,
        )
        p_mi = MultiIonPhysics(
            MultiIonPeEq;
            mass_ion = (1.0, 16.0),
            charge_ion = (1.0, 1.0),
            b0_field = ldip,
            body_state = bs_mi,
            solar_wind = sw_mi,
        )
        @test has_b0(p_mi)
        @test _check_b0_alloc(p_mi, 2.0, 1.0, 0.0) == 0
        @test collect(eval_b0(p_mi, 2.0, 1.0, 0.0)) ≈ collect(ldip(2.0, 1.0, 0.0)) atol = 1.0e-14

        # Verify J = curl(B1) is zero when B1 is uniform (no spurious curl_h(B0) force)
        w0 = SVector{14, Float64}(
            1.0, 0.0, 0.0, 0.0, 0.1,
            0.2, 0.0, 0.0, 0.0, 0.1,
            0.0, 0.0, 0.0, 0.1,
        )
        u0 = prim_to_cons_state(p_mi, w0)
        b0_a = eval_b0(p_mi, 2.0, 1.0, 0.0)
        fd_a = face_flux(p_mi, RusanovFlux(), w0, w0, 1, b0_a)
        b0_b = eval_b0(p_mi, 3.0, 1.0, 0.0)
        fd_b = face_flux(p_mi, RusanovFlux(), w0, w0, 1, b0_b)
        @test fd_a[nflux(MultiIonPeEq) + 4] == 0.0
        @test fd_b[nflux(MultiIonPeEq) + 5] == 0.0

        # Verify trace O+ does not collapse CFL dt (va2 uses total rho_tot)
        s_mi = FluidSolver(
            g2, p_mi;
            solver_cfg = SolverConfig(flux = FLUX_RUSANOV, limiter = LIMITER_MC3, cfl = 0.4, use_threading = false),
            bc_cfg = bc2,
        )
        init_state!(s_mi, (x, y, z) -> sw_mi)
        dt_mi = @inferred compute_dt(s_mi)
        @test dt_mi > 3.0e-3
        a_dt, a_adv = _check_m3a_solver_alloc(s_mi, dt_mi)
        @test a_dt == 0
        @test a_adv == 0
    end

    @testset "FiveMomentPhysics split B0, body_state, symmetric GLM & theta-method" begin
        sw_5 = SVector{18, Float64}(
            1.0, 1.0, 0.0, 0.0, 0.1,
            0.04, 1.0, 0.0, 0.0, 0.1,
            0.0, -1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0,
        )
        bs_5 = SVector{18, Float64}(
            0.35, 0.0, 0.0, 0.0, 0.05,
            0.014, 0.0, 0.0, 0.0, 0.05,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        )
        p_5 = FiveMomentPhysics(
            FiveMomentEq{2};
            q_over_m = (1.0, -25.0),
            c_light = 10.0,
            hyp_decay = 0.0,
            beta_point_impl = 0.5,
            fixed_state = sw_5,
            body_state = bs_5,
            b0_field = ldip,
        )
        @test has_b0(p_5)
        @test _check_b0_alloc(p_5, 2.0, 1.0, 0.0) == 0

        # Check HypE source is dt * c_light^3 * rho_q (symmetric GLM)
        w_q = SVector{18, Float64}(
            1.2, 0.0, 0.0, 0.0, 0.1,
            0.04, 0.0, 0.0, 0.0, 0.1,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        )
        u_q = prim_to_cons_state(p_5, w_q)
        fd_q = face_flux(p_5, RusanovFlux(), w_q, w_q, 1, (0.0, 0.0, 0.0))
        f3_q = (fd_q, fd_q, fd_q)
        dt_q = 0.01
        u_out, _ = update_cell(
            p_5, u_q, u_q, zero(SVector{20, Float64}), f3_q, f3_q,
            (1.0, 1.0, 1.0), (10.0, 10.0, 0.0), dt_q, StageInfo(1, 1, false, true),
        )
        expected_hype = dt_q * p_5.c_light * p_5.c_light2 * (1.0 * 1.2 - 25.0 * 0.04)
        @test isapprox(u_out[iHypE(FiveMomentEq{2})], expected_hype; rtol = 1.0e-12)

        # Per-fluid Linde HLL flux isolation: fast electron sound speed must not diffuse ion fluxes
        w_ion_L = SVector{18, Float64}(
            2.0, 0.5, 0.0, 0.0, 0.4,
            0.04, 0.5, 0.0, 0.0, 0.01,
            0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        )
        w_ion_R = SVector{18, Float64}(
            1.0, -0.2, 0.0, 0.0, 0.1,
            0.04, 0.5, 0.0, 0.0, 0.01,
            0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        )
        w_hot_e_L = setindex(w_ion_L, 100.0, iFluidP(FiveMomentEq{2}, 2))
        w_hot_e_R = setindex(w_ion_R, 100.0, iFluidP(FiveMomentEq{2}, 2))
        flx_cold_e = face_flux(p_5, LindeFlux(), w_ion_L, w_ion_R, 1, (0.0, 0.0, 0.0))
        flx_hot_e = face_flux(p_5, LindeFlux(), w_hot_e_L, w_hot_e_R, 1, (0.0, 0.0, 0.0))
        @test isapprox(flx_cold_e[1:5], flx_hot_e[1:5]; atol = 1.0e-14)
        @test isapprox(flx_cold_e[19], flx_hot_e[19]; atol = 1.0e-14)

        # Theta-method point-implicit consistency with beta_point_impl = 0.5 (matches SixMomentPhysics)
        p_5_nob0 = FiveMomentPhysics(
            FiveMomentEq{2};
            q_over_m = (1.0, -25.0),
            c_light = 10.0,
            hyp_decay = 0.0,
            beta_point_impl = 0.5,
        )
        p_6_nob0 = SixMomentPhysics(
            SixMomentEq{2};
            q_over_m = (1.0, -25.0),
            c_light = 10.0,
            hyp_decay = 0.0,
            beta_point_impl = 0.5,
        )
        w5_t = SVector{18, Float64}(
            1.0, 0.8, 0.0, 0.0, 0.2,
            0.04, 0.2, 0.0, 0.0, 0.2,
            0.0, 0.0, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0,
        )
        w6_t = SVector{20, Float64}(
            1.0, 0.8, 0.0, 0.0, 0.2, 0.2,
            0.04, 0.2, 0.0, 0.0, 0.2, 0.2,
            0.0, 0.0, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0,
        )
        u5_t = prim_to_cons_state(p_5_nob0, w5_t)
        u6_t = prim_to_cons_state(p_6_nob0, w6_t)
        fd_5t = face_flux(p_5_nob0, LindeFlux(), w5_t, w5_t, 1, (0.0, 0.0, 0.0))
        fd_6t = face_flux(p_6_nob0, LindeFlux(), w6_t, w6_t, 1, (0.0, 0.0, 0.0))
        dt_t = 0.05
        st_t = StageInfo(2, 2, false, true)
        u5_out, _ = update_cell(
            p_5_nob0, u5_t, u5_t, zero(SVector{20, Float64}),
            (fd_5t, fd_5t, fd_5t), (fd_5t, fd_5t, fd_5t),
            (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), dt_t, st_t,
        )
        u6_out, _ = update_cell(
            p_6_nob0, u6_t, u6_t, zero(SVector{22, Float64}),
            (fd_6t, fd_6t, fd_6t), (fd_6t, fd_6t, fd_6t),
            (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), dt_t, st_t,
        )
        @test isapprox(u5_out[iFluidMy(FiveMomentEq{2}, 1)], u6_out[iFluidMy(SixMomentEq{2}, 1)]; rtol = 1.0e-12)
        @test isapprox(u5_out[iEy(FiveMomentEq{2})], u6_out[iEy(SixMomentEq{2})]; rtol = 1.0e-12)

        s_5 = FluidSolver(
            g2, p_5;
            solver_cfg = SolverConfig(flux = FLUX_LINDE, limiter = LIMITER_MC, cfl = 0.35, use_threading = false),
            bc_cfg = bc2,
        )
        init_state!(s_5, (x, y, z) -> sw_5)
        dt_5 = @inferred compute_dt(s_5)
        a_dt, a_adv = _check_m3a_solver_alloc(s_5, dt_5)
        @test a_dt == 0
        @test a_adv == 0

        # Verify body cell got bs_5 while xlo ghost got sw_5
        u_center = sample_point(s_5, (0.0, 0.0, 0.0))
        @test isapprox(u_center[iFluidRho(FiveMomentEq{2}, 1)], 0.35; atol = 1.0e-12)
        @test isapprox(u_center[iFluidMx(FiveMomentEq{2}, 1)], 0.0; atol = 1.0e-12)
    end

    @testset "SixMomentPhysics split B0, body_state, after_step_cell & correct_electron_fluid!" begin
        sw_6 = SVector{20, Float64}(
            1.0, 1.0, 0.0, 0.0, 0.1, 0.1,
            0.04, 1.0, 0.0, 0.0, 0.1, 0.1,
            0.0, -1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0,
        )
        bs_6 = SVector{20, Float64}(
            0.35, 0.0, 0.0, 0.0, 0.05, 0.05,
            0.014, 0.0, 0.0, 0.0, 0.05, 0.05,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        )
        p_6 = SixMomentPhysics(
            SixMomentEq{2};
            q_over_m = (1.0, -25.0),
            c_light = 10.0,
            use_constant_tau = false,
            tau_instability = 0.0,
            fixed_state = sw_6,
            body_state = bs_6,
            b0_field = ldip,
        )
        @test has_b0(p_6)

        # Firehose test with B1=0 and nonzero B0: physical gyrofrequency relaxation triggers when |B0| > 0
        w_fh = SVector{20, Float64}(
            1.0, 0.0, 0.0, 0.0, 2.0, 1.0,
            0.04, 0.0, 0.0, 0.0, 0.1, 0.1,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        )
        u_fh = prim_to_cons_state(p_6, w_fh)
        u_nob0 = after_step_cell(p_6, u_fh, 0.01, (0.0, 0.0, 0.0))
        u_withb0 = after_step_cell(p_6, u_fh, 0.01, (0.0, 1.2, 0.0))
        @test u_withb0[iFluidPpar(SixMomentEq{2}, 1)] < u_nob0[iFluidPpar(SixMomentEq{2}, 1)]

        s_6 = FluidSolver(
            g2, p_6;
            solver_cfg = SolverConfig(flux = FLUX_LINDE, limiter = LIMITER_MC, cfl = 0.35, use_threading = false),
            bc_cfg = bc2,
        )
        init_state!(s_6, (x, y, z) -> sw_6)
        correct_electron_fluid!(s_6; correct_efield = true)
        # Evaluate at cell center (3.5, 0.5, 0.0) so trilinear sampling is exact
        val_ext = sample_point(s_6, (3.5, 0.5, 0.0))
        b0_ext = eval_b0(p_6, 3.5, 0.5, 0.0)
        by_tot_ext = val_ext[iBy(SixMomentEq{2})] + b0_ext[2]
        @test isapprox(val_ext[iEz(SixMomentEq{2})], -1.0 * by_tot_ext; rtol = 1.0e-10)

        dt_6 = @inferred compute_dt(s_6)
        a_dt, a_adv = _check_m3a_solver_alloc(s_6, dt_6)
        @test a_dt == 0
        @test a_adv == 0
    end

    @testset "TenMomentPhysics split B0, body_state & Rodrigues rotation" begin
        sw_10 = SVector{28, Float64}(
            1.0, 1.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.1, 0.0, 0.1,
            0.04, 1.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.1, 0.0, 0.1,
            0.0, -1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0,
        )
        bs_10 = SVector{28, Float64}(
            0.35, 0.0, 0.0, 0.0, 0.05, 0.0, 0.0, 0.05, 0.0, 0.05,
            0.014, 0.0, 0.0, 0.0, 0.05, 0.0, 0.0, 0.05, 0.0, 0.05,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        )
        p_10 = TenMomentPhysics(
            TenMomentEq{2};
            q_over_m = (1.0, -25.0),
            c_light = 10.0,
            k0 = (1.0, 5.0),
            fixed_state = sw_10,
            body_state = bs_10,
            b0_field = ldip,
        )
        @test has_b0(p_10)

        # With B1=0 and nonzero B0 along y, anisotropic Pxx != Pzz should rotate via Rodrigues
        w_rot = SVector{28, Float64}(
            1.0, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.1, 0.0, 0.05,
            0.04, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.1, 0.0, 0.1,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        )
        u_rot = prim_to_cons_state(p_10, w_rot)
        fd_rot = face_flux(p_10, LindeFlux(), w_rot, w_rot, 1, (0.0, 0.0, 0.0))
        f3_rot = (fd_rot, fd_rot, fd_rot)
        u_after, _ = update_cell(
            p_10, u_rot, u_rot, zero(SVector{28, Float64}), f3_rot, f3_rot,
            (1.0, 1.0, 1.0), (2.0, 0.0, 0.0), 0.05, StageInfo(1, 1, false, true),
        )
        @test abs(u_after[iFluidPxz(TenMomentEq{2}, 1)]) > 1.0e-4

        s_10 = FluidSolver(
            g2, p_10;
            solver_cfg = SolverConfig(flux = FLUX_LINDE, limiter = LIMITER_MC, cfl = 0.35, use_threading = false),
            bc_cfg = bc2,
        )
        init_state!(s_10, (x, y, z) -> sw_10)
        dt_10 = @inferred compute_dt(s_10)
        a_dt, a_adv = _check_m3a_solver_alloc(s_10, dt_10)
        @test a_dt == 0
        @test a_adv == 0
    end
end
