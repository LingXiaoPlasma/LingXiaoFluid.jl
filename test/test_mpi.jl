# Multi-rank MPI verification script for LingXiaoFluid.jl
# Run with: mpirun -np 4 julia --project=LingXiaoFluid.jl LingXiaoFluid.jl/test/test_mpi.jl

using Test
using AMReX
using LingXiaoFluid

AMReX.amrex_init(false)
try
    rank = Int(AMReX.parallel_myproc())
    nprocs = Int(AMReX.parallel_nprocs())

    grid = FluidGrid(GridConfig(
        n_cells = (32, 32, 1),
        prob_lo = (0.0, 0.0, 0.0),
        prob_hi = (1.0, 1.0, 1.0),
        is_periodic = (true, true, true),
        max_grid_size = 8,
    ))
    phys = MhdPhysics(MhdEq)
    scfg = SolverConfig(n_order = 2, flux = FLUX_LINDE, limiter = LIMITER_MC3, n_stage = 2, is_half_step = true, cfl = 0.4)
    solver = FluidSolver(grid, phys; solver_cfg = scfg)
    init_state!(solver, OrszagTangIC())
    t0 = compute_totals(solver)
    run!(solver; max_steps = 10)
    t1 = compute_totals(solver)

    if rank == 0
        @testset "MPI ($nprocs ranks) Orszag-Tang Conservation" begin
            @test isapprox(t1.mass, t0.mass; rtol = 1.0e-11)
            @test isfinite(t1.total_energy) && t1.total_energy > 0.0
            println("MPI ($nprocs ranks) PASSED: mass=$(t1.mass), E=$(t1.total_energy)")
        end
    end

    AMReX.parallel_barrier()
    outdir = joinpath(tempdir(), "lingxiaofluid_mpi_idl_$(AMReX.parallel_nprocs())")
    outpath = joinpath(outdir, "ot.out")
    if rank == 0
        mkpath(outdir)
    end
    AMReX.parallel_barrier()
    write_idl_out(solver, outpath; lev = 0)
    AMReX.parallel_barrier()
    if rank == 0
        @testset "MPI ($nprocs ranks) write_idl_out completeness" begin
            lines = readlines(outpath)
            @test length(lines) == 4 + 32 * 32
            rhos = [parse(Float64, split(l)[3]) for l in lines[5:end]]
            @test all(>(0.0), rhos)
        end
        rm(outdir; recursive = true, force = true)
    end
    AMReX.parallel_barrier()
finally
    GC.gc()
    AMReX.amrex_finalize()
end
