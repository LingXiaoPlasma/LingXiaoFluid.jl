# # 2D Scalar Advection with Adaptive Mesh Refinement & Subcycling
#
# Demonstrates multi-level AMR with Berger-Oliger level subcycling (`YAFluxRegister`)
# and exact mass conservation in `LingXiaoFluid.jl`.

using AMReX
using LingXiaoFluid

AMReX.amrex_init(false)
try
    gcfg = GridConfig(
        n_cells = (32, 32, 1),
        prob_lo = (0.0, 0.0, 0.0),
        prob_hi = (1.0, 1.0, 1.0),
        is_periodic = (true, true, true),
        max_level = 1,
        max_grid_size = 16,
    )
    shapes = AbstractGeoShape[BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 2.0))]
    grid = FluidGrid(gcfg; refine_shapes = shapes)
    phys = ScalarPhysics(velocity = (1.0, 0.5, 0.0))
    scfg = SolverConfig(n_order = 2, limiter = LIMITER_MC3, cfl = 0.4, use_subcycling = true)
    solver = FluidSolver(grid, phys; solver_cfg = scfg)

    init_state!(solver, ScalarAdvectionIC(kind = :gaussian, center = (0.5, 0.5, 0.0), width = 0.1))
    m0 = compute_totals(solver).mass
    run!(solver; t_end = 0.25)
    m1 = compute_totals(solver).mass
    println("Steps: $(solver.step), t=$(solver.time), Δmass/mass = $(abs(m1 - m0) / m0)")
    print_timer(solver)
finally
    GC.gc()
    AMReX.amrex_finalize()
end
