using LingXiaoTest

@testset "Code Quality & Hygiene (LingXiaoTest)" begin
    run_hygiene_checks(
        LingXiaoFluid;
        check_explicit_imports = false,
        piracies = false,
    )
    if !AMReX.amrex_initialized()
        AMReX.amrex_init(false)
    end
    outdir = mktempdir()
    outpath = joinpath(outdir, "hygiene_check.out")
    grid = FluidGrid(GridConfig(n_cells = (8, 8, 1), max_grid_size = 8))
    solver = FluidSolver(grid, MhdPhysics(MhdEq))
    init_state!(solver, (x, y, z) -> SVector{8, Float64}(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0))
    write_idl_out(solver, outpath; lev = 0)
    verify_batsrus_out(outpath; expected_ndim = 2, expected_dims = (8, 8))
    rm(outdir; recursive = true, force = true)
end
