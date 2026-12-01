using Exosphere
using IonosphereElectrodynamics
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
