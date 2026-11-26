# Head-to-head 3D MHD benchmark matching C++ FLX `tests/benchmark/mag_bench.in`:
#   Grid: 128 x 64 x 64 = 524,288 cells (max_grid_size = 16 or 32)
#   Scheme: 2nd order, Linde (HLLE) flux, MC3 limiter, beta = 1.5, 2-stage half-step,
#           simple Boris correction, split dipole B0, spherical inner body.
#   Run 1 warmup step (JIT) + N timed steps, report wall time, ms/step, Mcell-steps/s,
#   and TimerOutputs breakdown.
#
# Usage:
#   julia --project=LingXiaoFluid.jl LingXiaoFluid.jl/benchmark/compare_cpp_flx.jl [nsteps=30] [nx=128] [ny=64] [nz=64]
#   mpirun -np 4 julia --project=LingXiaoFluid.jl LingXiaoFluid.jl/benchmark/compare_cpp_flx.jl 30

using AMReX
using LingXiaoFluid
using StaticArrays
using Printf
using TimerOutputs

function run_mag_bench(; nsteps::Int = 30, n_cells::NTuple{3, Int} = (128, 64, 64), max_grid_size::Int = 16)
    AMReX.amrex_init(false)
    return try
        rank = Int(AMReX.parallel_myproc())
        nprocs = Int(AMReX.parallel_nprocs())
        total_cells = n_cells[1] * n_cells[2] * n_cells[3]

        gcfg = GridConfig(
            n_cells = n_cells,
            prob_lo = (-48.0, -24.0, -24.0),
            prob_hi = (16.0, 24.0, 24.0),
            is_periodic = (false, false, false),
            max_level = 0,
            max_grid_size = max_grid_size,
            use_body = true,
            body_center = (0.0, 0.0, 0.0),
            body_radius = 2.5,
        )
        grid = FluidGrid(gcfg)

        sw = SVector{8, Float64}(1.0, -1.0, 0.0, 0.0, 0.0, 0.0, -0.1, 0.1)
        bs = SVector{8, Float64}(2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2)
        phys = MhdPhysics(
            MhdEq;
            gamma = 5.0 / 3.0,
            use_b0 = true,
            dipole_moment = (0.0, 0.0, -0.5),
            use_boris_simple = true,
            c_light = 10.0,
            body_state = bs,
            solar_wind = sw,
            rho_min = 1.0e-4,
            p_min = 1.0e-4,
        )
        bc = BCConfig(
            xlo = BC_FLOAT, xhi = BC_INFLOW,
            ylo = BC_FLOAT, yhi = BC_FLOAT,
            zlo = BC_FLOAT, zhi = BC_FLOAT,
        )
        scfg = SolverConfig(
            n_order = 2,
            flux = FLUX_LINDE,
            limiter = LIMITER_MC3,
            limiter_beta = 1.5,
            n_stage = 2,
            is_half_step = true,
            cfl = 0.8,
        )
        solver = FluidSolver(grid, phys; solver_cfg = scfg, bc_cfg = bc)
        init_state!(solver, (x, y, z) -> sw)
        dt = compute_dt(solver)

        # Warmup 1 step to exclude JIT compilation time
        t_jit = @elapsed advance!(solver, dt)
        AMReX.parallel_barrier()
        reset_timer!(solver)

        t0 = time_ns()
        for _ in 1:nsteps
            dt_step = compute_dt(solver)
            advance!(solver, dt_step)
        end
        AMReX.parallel_barrier()
        elapsed = (time_ns() - t0) * 1.0e-9

        ms_per_step = 1000.0 * elapsed / nsteps
        mcell_steps_s = (total_cells * nsteps) / (elapsed * 1.0e6)

        if rank == 0
            @printf(
                "LingXiaoFluid.jl mag_bench | ranks=%d | cells=%d (%dx%dx%d) | steps=%d | JIT=%.2fs | time=%.3fs | %.1f ms/step | %.2f Mcell-steps/s\n",
                nprocs, total_cells, n_cells[1], n_cells[2], n_cells[3], nsteps, t_jit, elapsed, ms_per_step, mcell_steps_s,
            )
            print_timer(solver; allocations = true)
        end
    finally
        GC.gc()
        AMReX.amrex_finalize()
    end
end

nsteps = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 30
nx = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 128
ny = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 64
nz = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 64
run_mag_bench(; nsteps = nsteps, n_cells = (nx, ny, nz))
