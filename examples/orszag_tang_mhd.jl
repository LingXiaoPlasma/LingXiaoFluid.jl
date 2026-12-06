# # 2D Orszag-Tang MHD Vortex
#
# Classic 2D ideal MHD benchmark comparing Linde (HLLE) + MC3 reconstruction on `LingXiaoFluid.jl`.

using AMReX
using LingXiaoFluid

AMReX.amrex_init(false)
try
    grid = FluidGrid(
        GridConfig(
            n_cells = (64, 64, 1),
            prob_lo = (0.0, 0.0, 0.0),
            prob_hi = (1.0, 1.0, 1.0),
            is_periodic = (true, true, true),
            max_grid_size = 16,
        )
    )
    phys = MhdPhysics(MhdEq; gamma = 5.0 / 3.0)
    scfg = SolverConfig(n_order = 2, flux = FLUX_LINDE, limiter = LIMITER_MC3, n_stage = 2, is_half_step = true, cfl = 0.4)
    solver = FluidSolver(grid, phys; solver_cfg = scfg)

    init_state!(solver, OrszagTangIC())
    t0 = compute_totals(solver)
    run!(solver; t_end = 0.5)
    t1 = compute_totals(solver)
    println("Steps: $(solver.step), t=$(solver.time), Δmass/mass=$(abs(t1.mass - t0.mass) / t0.mass), max|∇·B|=$(t1.max_div_b)")
    print_timer(solver)
finally
    GC.gc()
    AMReX.amrex_finalize()
end
