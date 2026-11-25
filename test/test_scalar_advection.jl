@testset "Scalar Advection: Convergence, AMR & Subcycling Conservation" begin
    @testset "1D Sine Wave 2nd-Order Convergence" begin
        errs = Float64[]
        for nx in (32, 64)
            grid = FluidGrid(GridConfig(n_cells = (nx, 1, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0), is_periodic = (true, true, true)))
            phys = ScalarPhysics(velocity = (1.0, 0.0, 0.0))
            scfg = SolverConfig(n_order = 2, limiter = LIMITER_MC, limiter_beta = 1.5, n_stage = 2, is_half_step = true, cfl = 0.5)
            solver = FluidSolver(grid, phys; solver_cfg = scfg)
            ic = ScalarAdvectionIC(kind = :sine, amplitude = 1.0, k = (2π, 0.0, 0.0))
            init_state!(solver, ic)
            m0 = compute_totals(solver).mass
            run!(solver; t_end = 1.0)
            m1 = compute_totals(solver).mass
            @test isapprox(m1, m0; atol = 1.0e-12)

            # L1 error after one full period
            l1 = 0.0
            plo = AMReX.prob_lo(grid, 0)
            dx = AMReX.cell_size(grid, 0)
            AMReX.each_fab(solver.state_new[1]) do _, vbx, arr
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    xc, yc, zc = cell_center(plo, dx, i, j, k)
                    l1 += abs(arr[i, j, k, 1] - ic(xc, yc, zc)[1]) * dx[1]
                end
            end
            push!(errs, l1)
        end
        order = log2(errs[1] / errs[2])
        @test order > 1.7
    end

    @testset "2D Scalar AMR + Berger-Oliger Subcycling Conservation" begin
        gcfg = GridConfig(
            n_cells = (16, 16, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0),
            is_periodic = (true, true, true), max_level = 1, max_grid_size = 8,
        )
        shapes = AbstractGeoShape[BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 2.0))]
        grid = FluidGrid(gcfg; refine_shapes = shapes)
        phys = ScalarPhysics(velocity = (1.0, 0.5, 0.0))
        ic = ScalarAdvectionIC(kind = :gaussian, center = (0.5, 0.5, 0.0), width = 0.12)

        for use_sub in (false, true)
            scfg = SolverConfig(n_order = 2, limiter = LIMITER_MC3, n_stage = 2, is_half_step = true, cfl = 0.4, use_subcycling = use_sub)
            solver = FluidSolver(grid, phys; solver_cfg = scfg)
            init_state!(solver, ic)
            m0 = compute_totals(solver).mass
            run!(solver; max_steps = 10)
            m1 = compute_totals(solver).mass
            @test isapprox(m1, m0; rtol = 1.0e-11)
        end
    end
end
