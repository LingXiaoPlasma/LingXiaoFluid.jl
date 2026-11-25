using BenchmarkTools
using AMReX
using LingXiaoFluid
using StaticArrays

if !AMReX.amrex_initialized()
    AMReX.amrex_init(false)
    atexit() do
        if AMReX.amrex_initialized()
            AMReX.amrex_finalize()
        end
    end
end

const SUITE = BenchmarkGroup()

SUITE["kernels"] = BenchmarkGroup(["limiters", "fluxes"])
let
    SUITE["kernels"]["reconstruct_mc3"] = @benchmarkable reconstruct(Mc3Limiter(), 1.0, 1.1, 1.3, 1.6, 1.2)
    phys = MhdPhysics(MhdEq)
    wL = SVector{8, Float64}(1.0, 0.2, -0.1, 0.0, 0.75, 1.0, 0.0, 1.0)
    wR = SVector{8, Float64}(0.5, -0.1, 0.2, 0.0, 0.75, -1.0, 0.0, 0.2)
    b0 = (0.0, 0.0, -0.5)
    SUITE["kernels"]["flux_rusanov"] = @benchmarkable face_flux($phys, RusanovFlux(), $wL, $wR, 1, $b0)
    SUITE["kernels"]["flux_linde"] = @benchmarkable face_flux($phys, LindeFlux(), $wL, $wR, 1, $b0)
    SUITE["kernels"]["flux_sokolov"] = @benchmarkable face_flux($phys, SokolovFlux(), $wL, $wR, 1, $b0)
    SUITE["kernels"]["flux_hlld"] = @benchmarkable face_flux($phys, HlldFlux(), $wL, $wR, 1, $b0)
end

SUITE["solvers"] = BenchmarkGroup(["mhd", "amr"])
let
    grid = FluidGrid(GridConfig(n_cells = (32, 32, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0), is_periodic = (true, true, true), max_grid_size = 16))
    phys = MhdPhysics(MhdEq)
    scfg = SolverConfig(n_order = 2, flux = FLUX_LINDE, limiter = LIMITER_MC3, n_stage = 2, is_half_step = true, cfl = 0.4)
    solver = FluidSolver(grid, phys; solver_cfg = scfg)
    init_state!(solver, OrszagTangIC())
    dt = compute_dt(solver)
    SUITE["solvers"]["mhd_ot_32x32_step"] = @benchmarkable advance!($solver, $dt)
end
