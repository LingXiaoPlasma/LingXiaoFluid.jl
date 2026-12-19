# Multi-rank MPI verification script for LingXiaoFluid.jl
# Run with: julia --project=LingXiaoFluid.jl -e 'using AMReX; mpi = getfield(AMReX.jlamrex_jll, Symbol(AMReX.jlamrex_jll.MPIPreferences.binary)); run(`$(mpi.mpiexec()) -n 2 env -u LD_LIBRARY_PATH $(Base.julia_cmd()) --project=LingXiaoFluid.jl LingXiaoFluid.jl/test/test_mpi.jl`)'

using Test
using StaticArrays
using AMReX
using Krylov
using LingXiaoFluid

AMReX.amrex_init(false)
try
    rank = Int(AMReX.parallel_myproc())
    nprocs = Int(AMReX.parallel_nprocs())

    grid = FluidGrid(
        GridConfig(
            n_cells = (32, 32, 1),
            prob_lo = (0.0, 0.0, 0.0),
            prob_hi = (1.0, 1.0, 1.0),
            is_periodic = (true, true, true),
            max_grid_size = 8,
        )
    )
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

    # 2-rank MPI semi-implicit resistivity GMRES using MPIDistVector
    sgrid = FluidGrid(
        GridConfig(
            n_cells = (32, 1, 1),
            prob_lo = (0.0, 0.0, 0.0),
            prob_hi = (1.0, 1.0, 1.0),
            is_periodic = (true, true, true),
            max_grid_size = 8,
        )
    )
    sphys = MhdPhysics(MhdEq; eta_resist = 0.1)
    sscfg = SolverConfig(use_semi_implicit = true, semi_impl_coeff = 0.5, semi_tol = 1.0e-8)
    ssolver = FluidSolver(sgrid, sphys; solver_cfg = sscfg)
    init_state!(ssolver, (x, y, z) -> (1.0, 0.0, 0.0, 0.0, 0.0, sin(2π * x), 0.0, 1.0))
    st0 = compute_totals(ssolver)
    res = advance_semi_implicit_resistivity!(ssolver, 0.02)
    st1 = compute_totals(ssolver)
    if rank == 0
        @testset "MPI ($nprocs ranks) semi-implicit resistivity MPIDistVector" begin
            @test res.converged
            @test st1.b_energy < st0.b_energy
        end
    end
    AMReX.parallel_barrier()

    # Multi-rank SixMomentEq{2} regression test (anisotropic gyrotropic Maxwell + diagnostics)
    m6_grid = FluidGrid(
        GridConfig(
            n_cells = (16, 16, 1),
            prob_lo = (0.0, 0.0, 0.0),
            prob_hi = (1.0, 1.0, 1.0),
            is_periodic = (true, true, true),
            max_grid_size = 8,
        )
    )
    Eq6 = SixMomentEq{2}
    m6_phys = SixMomentPhysics(
        Eq6; q_over_m = (1.0, -25.0), c_light = 5.0,
        tau_global = (1.0, 1.0),
    )
    m6_scfg = SolverConfig(
        n_order = 2, flux = FLUX_LINDE, limiter = LIMITER_MC,
        n_stage = 2, is_half_step = true, cfl = 0.3,
    )
    m6_solver = FluidSolver(m6_grid, m6_phys; solver_cfg = m6_scfg)
    init_state!(
        m6_solver, (x, y, z) -> begin
            rho1 = 1.0 + 0.1 * sin(2π * x) * cos(2π * y)
            ux = 0.1 * cos(2π * y)
            uy = 0.1 * sin(2π * x)
            p1 = 0.3 + 0.05 * cos(2π * x)
            p2 = 0.2 + 0.04 * sin(2π * y)
            SVector{20, Float64}(
                rho1, ux, uy, 0.0, 1.2 * p1, p1,
                rho1 / 25.0, ux, uy, 0.0, 0.8 * p2, p2,
                0.5 + 0.1 * sin(2π * y), 0.2 + 0.1 * cos(2π * x), 0.1,
                0.0, 0.0, 0.0,
                0.0, 0.0,
            )
        end
    )
    correct_electron_fluid!(m6_solver; correct_efield = true)
    m6_t0 = compute_totals(m6_solver)
    run!(m6_solver; max_steps = 8)
    m6_t1 = compute_totals(m6_solver)

    m6_bad_local = 0.0
    AMReX.each_fab(m6_solver.state_new[1]) do _, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        for k in rz, j in ry, i in rx
            for f in 1:2
                rho = arr[i, j, k, iFluidRho(Eq6, f)]
                ppar = arr[i, j, k, iFluidPpar(Eq6, f)]
                p = arr[i, j, k, iFluidP(Eq6, f)]
                if !(isfinite(rho) && isfinite(ppar) && isfinite(p) && rho > 0.0 && p > 0.0 && ppar > 0.0 && ppar < 3.0 * p)
                    m6_bad_local += 1.0
                end
            end
        end
    end
    m6_bad_total = AMReX.parallel_reduce_sum_real(m6_bad_local)
    m6_db = compute_ground_mag(m6_solver, (0.5, 0.5, 0.5))
    m6_pts = trace_field_line(m6_solver, (0.25, 0.25, 0.5); ds = 0.05, max_steps = 6)
    if rank == 0
        @testset "MPI ($nprocs ranks) SixMomentEq{2} Conservation & Realizability" begin
            @test isapprox(m6_t1.mass, m6_t0.mass; rtol = 1.0e-11)
            @test isfinite(m6_t1.total_energy) && m6_t1.total_energy > 0.0
            @test isapprox(m6_t1.total_energy, m6_t0.total_energy; rtol = 5.0e-3)
            @test m6_bad_total == 0.0
            @test all(isfinite, m6_db) && hypot(m6_db[1], m6_db[2]) > 0.1
            @test length(m6_pts) == 7 && m6_pts[end][1] > 0.5
            println("MPI ($nprocs ranks) SixMomentEq{2} PASSED: mass=$(m6_t1.mass), E=$(m6_t1.total_energy)")
        end
    end
    AMReX.parallel_barrier()

    # Multi-rank TenMomentEq{2} regression test (full pressure tensor + Gkeyll k0 closure + diagnostics)
    m10_grid = FluidGrid(
        GridConfig(
            n_cells = (16, 16, 1),
            prob_lo = (0.0, 0.0, 0.0),
            prob_hi = (1.0, 1.0, 1.0),
            is_periodic = (true, true, true),
            max_grid_size = 8,
        )
    )
    Eq10 = TenMomentEq{2}
    m10_phys = TenMomentPhysics(
        Eq10; q_over_m = (1.0, -25.0), c_light = 5.0,
        k0 = (0.5, 2.0),
    )
    m10_scfg = SolverConfig(
        n_order = 2, flux = FLUX_LINDE, limiter = LIMITER_MINMOD,
        n_stage = 2, is_half_step = true, cfl = 0.3,
    )
    m10_solver = FluidSolver(m10_grid, m10_phys; solver_cfg = m10_scfg)
    init_state!(
        m10_solver, (x, y, z) -> begin
            rho1 = 1.0 + 0.1 * sin(2π * x) * cos(2π * y)
            ux = 0.1 * cos(2π * y)
            uy = 0.1 * sin(2π * x)
            p1 = 0.3 + 0.05 * cos(2π * x)
            p2 = 0.2 + 0.04 * sin(2π * y)
            SVector{28, Float64}(
                rho1, ux, uy, 0.0, 1.1 * p1, 0.03 * p1, 0.0, 0.9 * p1, 0.0, p1,
                rho1 / 25.0, ux, uy, 0.0, 0.9 * p2, -0.02 * p2, 0.0, 1.1 * p2, 0.0, p2,
                0.5 + 0.1 * sin(2π * y), 0.2 + 0.1 * cos(2π * x), 0.15,
                0.0, 0.0, 0.0,
                0.0, 0.0,
            )
        end
    )
    correct_electron_fluid!(m10_solver; correct_efield = true)
    m10_t0 = compute_totals(m10_solver)
    run!(m10_solver; max_steps = 8)
    m10_t1 = compute_totals(m10_solver)

    m10_bad_local = 0.0
    AMReX.each_fab(m10_solver.state_new[1]) do _, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        for k in rz, j in ry, i in rx
            for f in 1:2
                rho = arr[i, j, k, iFluidRho(Eq10, f)]
                pxx = arr[i, j, k, iFluidPxx(Eq10, f)]
                pxy = arr[i, j, k, iFluidPxy(Eq10, f)]
                pxz = arr[i, j, k, iFluidPxz(Eq10, f)]
                pyy = arr[i, j, k, iFluidPyy(Eq10, f)]
                pyz = arr[i, j, k, iFluidPyz(Eq10, f)]
                pzz = arr[i, j, k, iFluidPzz(Eq10, f)]
                if !(isfinite(rho) && rho > 0.0 && is_spd_pressure(pxx, pxy, pxz, pyy, pyz, pzz))
                    m10_bad_local += 1.0
                end
            end
        end
    end
    m10_bad_total = AMReX.parallel_reduce_sum_real(m10_bad_local)
    m10_db = compute_ground_mag(m10_solver, (0.5, 0.5, 0.5))
    m10_pts = trace_field_line(m10_solver, (0.25, 0.25, 0.5); ds = 0.05, max_steps = 6)
    if rank == 0
        @testset "MPI ($nprocs ranks) TenMomentEq{2} Conservation & SPD Realizability" begin
            @test isapprox(m10_t1.mass, m10_t0.mass; rtol = 1.0e-11)
            @test isfinite(m10_t1.total_energy) && m10_t1.total_energy > 0.0
            @test isapprox(m10_t1.total_energy, m10_t0.total_energy; rtol = 5.0e-3)
            @test m10_bad_total == 0.0
            @test all(isfinite, m10_db) && hypot(m10_db[1], m10_db[2]) > 0.1
            @test length(m10_pts) == 7 && m10_pts[end][1] > 0.5
            println("MPI ($nprocs ranks) TenMomentEq{2} PASSED: mass=$(m10_t1.mass), E=$(m10_t1.total_energy)")
        end
    end
    AMReX.parallel_barrier()

    # Multi-rank 2-level AMR subcycling regression test (YAFluxRegister refluxing + AMR diagnostics)
    amr_cfg = GridConfig(
        n_cells = (16, 16, 1),
        prob_lo = (-1.0, -1.0, 0.0),
        prob_hi = (1.0, 1.0, 1.0),
        is_periodic = (true, true, true),
        max_level = 1,
        max_grid_size = 8,
    )
    amr_shapes = AbstractGeoShape[BoxShape((-0.5, -0.5, -1.0), (0.5, 0.5, 2.0))]
    amr_scfg = SolverConfig(
        n_order = 2, flux = FLUX_LINDE, limiter = LIMITER_MINMOD,
        n_stage = 2, is_half_step = true, cfl = 0.25, use_subcycling = true,
    )

    m6_amr_grid = FluidGrid(amr_cfg; refine_shapes = amr_shapes)
    m6_amr_solver = FluidSolver(m6_amr_grid, m6_phys; solver_cfg = amr_scfg)
    init_state!(
        m6_amr_solver, (x, y, z) -> begin
            rho1 = 1.0 + 0.1 * sin(π * x) * cos(π * y)
            p1 = 0.3 + 0.05 * cos(π * x)
            p2 = 0.2 + 0.04 * sin(π * y)
            SVector{20, Float64}(
                rho1, 0.1 * cos(π * y), 0.1 * sin(π * x), 0.0, 1.2 * p1, p1,
                rho1 / 25.0, 0.1 * cos(π * y), 0.1 * sin(π * x), 0.0, 0.8 * p2, p2,
                0.5 + 0.1 * sin(π * y), 0.2 + 0.1 * cos(π * x), 0.1,
                0.0, 0.0, 0.0, 0.0, 0.0,
            )
        end
    )
    correct_electron_fluid!(m6_amr_solver; correct_efield = true)
    m6_amr_t0 = compute_totals(m6_amr_solver)
    run!(m6_amr_solver; max_steps = 4)
    m6_amr_t1 = compute_totals(m6_amr_solver)
    m6_amr_db = compute_ground_mag(m6_amr_solver, (0.0, 0.0, 0.5); r_min = 0.1)
    m6_amr_pts = trace_field_line(m6_amr_solver, (-0.7, -0.2, 0.5); ds = 0.1, max_steps = 12)

    m10_amr_grid = FluidGrid(amr_cfg; refine_shapes = amr_shapes)
    m10_amr_solver = FluidSolver(m10_amr_grid, m10_phys; solver_cfg = amr_scfg)
    init_state!(
        m10_amr_solver, (x, y, z) -> begin
            rho1 = 1.0 + 0.1 * sin(π * x) * cos(π * y)
            p1 = 0.3 + 0.05 * cos(π * x)
            p2 = 0.2 + 0.04 * sin(π * y)
            SVector{28, Float64}(
                rho1, 0.1 * cos(π * y), 0.1 * sin(π * x), 0.0, 1.1 * p1, 0.03 * p1, 0.0, 0.9 * p1, 0.0, p1,
                rho1 / 25.0, 0.1 * cos(π * y), 0.1 * sin(π * x), 0.0, 0.9 * p2, -0.02 * p2, 0.0, 1.1 * p2, 0.0, p2,
                0.5 + 0.1 * sin(π * y), 0.2 + 0.1 * cos(π * x), 0.15,
                0.0, 0.0, 0.0, 0.0, 0.0,
            )
        end
    )
    correct_electron_fluid!(m10_amr_solver; correct_efield = true)
    m10_amr_t0 = compute_totals(m10_amr_solver)
    run!(m10_amr_solver; max_steps = 4)
    m10_amr_t1 = compute_totals(m10_amr_solver)
    m10_amr_db = compute_ground_mag(m10_amr_solver, (0.0, 0.0, 0.5); r_min = 0.1)
    m10_amr_pts = trace_field_line(m10_amr_solver, (-0.7, -0.2, 0.5); ds = 0.1, max_steps = 12)

    if rank == 0
        @testset "MPI ($nprocs ranks) 2-Level AMR Subcycling (6- & 10-Moment)" begin
            @test n_levels(m6_amr_grid) == 2
            @test isapprox(m6_amr_t1.mass, m6_amr_t0.mass; rtol = 1.0e-11)
            @test isfinite(m6_amr_t1.total_energy) && m6_amr_t1.total_energy > 0.0
            @test all(isfinite, m6_amr_db) && hypot(m6_amr_db[1], m6_amr_db[2]) > 0.05
            @test length(m6_amr_pts) == 13 && m6_amr_pts[end][1] > 0.2

            @test n_levels(m10_amr_grid) == 2
            @test isapprox(m10_amr_t1.mass, m10_amr_t0.mass; rtol = 1.0e-11)
            @test isfinite(m10_amr_t1.total_energy) && m10_amr_t1.total_energy > 0.0
            @test all(isfinite, m10_amr_db) && hypot(m10_amr_db[1], m10_amr_db[2]) > 0.05
            @test length(m10_amr_pts) == 13 && m10_amr_pts[end][1] > 0.2
            println("MPI ($nprocs ranks) 2-Level AMR Subcycling PASSED: m6_E=$(m6_amr_t1.total_energy), m10_E=$(m10_amr_t1.total_energy)")
        end
    end

    # Multi-rank 3D 2-level AMR Constrained Transport (EdgeFluxRegister + FaceDivFree + div B = 0)
    ct_grid_cfg = GridConfig(
        n_cells = (8, 8, 8),
        prob_lo = (0.0, 0.0, 0.0),
        prob_hi = (1.0, 1.0, 1.0),
        is_periodic = (true, true, true),
        max_level = 1,
        max_grid_size = 4,
        blocking_factor = 4,
    )
    ct_rbox = AbstractGeoShape[BoxShape((0.25, 0.25, 0.25), (0.75, 0.75, 0.75))]
    ct_grid = FluidGrid(ct_grid_cfg; refine_shapes = ct_rbox)
    ct_scfg = SolverConfig(
        n_order = 2, limiter = LIMITER_MC, flux = FLUX_HLLD,
        n_stage = 2, is_half_step = true, cfl = 0.25,
        use_subcycling = true, use_ct = true,
    )
    ct_solver = FluidSolver(ct_grid, MhdPhysics(MhdEq); solver_cfg = ct_scfg)
    init_state!(
        ct_solver, (x, y, z) -> (
            1.0, 0.1 * cos(2π * y), -0.1 * sin(2π * x), 0.05 * sin(2π * z),
            0.0, 0.0, 0.0, 0.5,
        )
    )
    init_ct_from_potential!(
        ct_solver, (x, y, z) -> (
            0.0, 0.05 * cos(2π * x) * cos(2π * z), 0.05 * sin(2π * x) * sin(2π * y),
        )
    )
    ct_divb0 = compute_ct_divb_all(ct_solver)
    run!(ct_solver; max_steps = 4)
    ct_divb1 = compute_ct_divb_all(ct_solver)
    if rank == 0
        @testset "MPI ($nprocs ranks) 3D 2-Level AMR CT" begin
            @test n_levels(ct_grid) == 2
            @test ct_divb0 < 1.0e-13
            @test ct_divb1 < 1.0e-13
            println("MPI ($nprocs ranks) 3D 2-Level AMR CT PASSED: divB=$ct_divb1")
        end
    end
    AMReX.parallel_barrier()
finally
    GC.gc()
    AMReX.amrex_finalize()
end
