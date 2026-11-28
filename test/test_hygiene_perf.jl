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

function _count_warntype_boxes(f, tt)
    cis = Base.code_typed(f, tt; optimize = true)
    n_bad = 0
    for (ci, rt) in cis
        rt === Any && (n_bad += 1)
        for st in ci.ssavaluetypes
            if st === Core.Box || (st isa Core.PartialStruct && st.typ === Core.Box)
                n_bad += 1
            end
        end
        for st in ci.slottypes
            if st === Core.Box || (st isa Core.PartialStruct && st.typ === Core.Box)
                n_bad += 1
            end
        end
    end
    return n_bad
end

function _check_zero_alloc_solver(solver, dt)
    compute_dt(solver)
    advance!(solver, dt)
    a_dt = @allocated compute_dt(solver)
    a_adv = @allocated advance!(solver, dt)
    return (a_dt, a_adv)
end

@testset "Type Stability & Zero-Allocation Regression" begin
    if !AMReX.amrex_initialized()
        AMReX.amrex_init(false)
    end

    # 1. Zero heap allocations on periodic 2D MHD (Linde + HLLD)
    for flx in (FLUX_LINDE, FLUX_HLLD)
        g = FluidGrid(GridConfig(n_cells = (16, 16, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0), is_periodic = (true, true, true), max_grid_size = 8))
        s = FluidSolver(g, MhdPhysics(MhdEq); solver_cfg = SolverConfig(flux = flx, limiter = LIMITER_MC3, cfl = 0.4))
        init_state!(s, OrszagTangIC())
        dt = @inferred compute_dt(s)
        a_dt, a_adv = _check_zero_alloc_solver(s, dt)
        @test a_dt == 0
        @test a_adv == 0
        @test (@allocated fill_ghost_cells!(s, 0.0)) == 0
    end

    # 2. Zero heap allocations on non-periodic 3D MHD with split dipole B0 & body
    let
        g3 = FluidGrid(GridConfig(n_cells = (8, 8, 8), prob_lo = (-4.0, -4.0, -4.0), prob_hi = (4.0, 4.0, 4.0), is_periodic = (false, false, false), max_grid_size = 8, use_body = true, body_radius = 1.0))
        sw = SVector{8, Float64}(1.0, -1.0, 0.0, 0.0, 0.0, 0.0, -0.1, 0.1)
        bs = SVector{8, Float64}(2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2)
        p3 = MhdPhysics(MhdEq; use_b0 = true, dipole_moment = (0.0, 0.0, -0.5), use_boris_simple = true, c_light = 10.0, body_state = bs, solar_wind = sw)
        bc3 = BCConfig(xlo = BC_FLOAT, xhi = BC_INFLOW, ylo = BC_FLOAT, yhi = BC_FLOAT, zlo = BC_FLOAT, zhi = BC_FLOAT)
        s3 = FluidSolver(g3, p3; solver_cfg = SolverConfig(flux = FLUX_LINDE, limiter = LIMITER_MC3), bc_cfg = bc3)
        init_state!(s3, (x, y, z) -> sw)
        dt3 = @inferred compute_dt(s3)
        a_dt, a_adv = _check_zero_alloc_solver(s3, dt3)
        @test a_dt == 0
        @test a_adv == 0
        @test (@allocated fill_ghost_cells!(s3, 0.0)) == 0
        @inferred sample_point(s3, (1.5, 0.5, 0.5))
        @inferred compute_totals(s3)
        @test _count_warntype_boxes(LingXiaoFluid._sample_point_interior_typed, (typeof(s3), NTuple{3, Float64}, Val{8})) == 0
    end

    # 3. Zero heap allocations on non-periodic SixMomentEq{2} & TenMomentEq{2}
    let
        g1 = FluidGrid(GridConfig(n_cells = (16, 1, 1), prob_lo = (-0.5, 0.0, 0.0), prob_hi = (0.5, 1.0, 1.0), is_periodic = (false, true, true), max_grid_size = 16))
        bc1 = BCConfig(xlo = BC_FLOAT, xhi = BC_FLOAT)

        s6 = FluidSolver(g1, SixMomentPhysics(SixMomentEq{2}; tau_global = 1.0); solver_cfg = SolverConfig(flux = FLUX_LINDE, limiter = LIMITER_MC3, cfl = 0.4), bc_cfg = bc1)
        init_state!(s6, SixMomentShockTubeIC())
        dt6 = @inferred compute_dt(s6)
        a_dt6, a_adv6 = _check_zero_alloc_solver(s6, dt6)
        @test a_dt6 == 0
        @test a_adv6 == 0

        s10 = FluidSolver(g1, TenMomentPhysics(TenMomentEq{2}; k0 = 1.0); solver_cfg = SolverConfig(flux = FLUX_LINDE, limiter = LIMITER_MC3, cfl = 0.4), bc_cfg = bc1)
        init_state!(s10, TenMomentShockTubeIC())
        dt10 = @inferred compute_dt(s10)
        a_dt10, a_adv10 = _check_zero_alloc_solver(s10, dt10)
        @test a_dt10 == 0
        @test a_adv10 == 0
    end

    # 4. Zero Core.Box / ::Any in semi-implicit and implicit solvers
    let
        gsi = FluidGrid(GridConfig(n_cells = (8, 8, 1), is_periodic = (true, true, true), max_grid_size = 8))
        ssi = FluidSolver(gsi, MhdPhysics(MhdEq; eta_resist = 0.05); solver_cfg = SolverConfig(use_semi_implicit = true))
        @inferred advance_semi_implicit_resistivity!(ssi, 0.01)
        @test _count_warntype_boxes(advance_semi_implicit_resistivity!, (typeof(ssi), Float64)) == 0

        simp = FluidSolver(gsi, ScalarPhysics(); solver_cfg = SolverConfig(use_implicit = true, max_iter_newton = 1, impl_max_iter = 5))
        @test _count_warntype_boxes(advance_implicit!, (typeof(simp), Float64)) == 0
    end

    # 5. Analytical block-Schur solver numerical parity vs dense SMatrix \ SVector
    for (bx, by, bz, bdt) in ((0.75, -1.2, 0.4, 0.01), (0.75, -1.2, 0.4, 100.0), (0.0, 0.0, 0.0, 0.1))
        qm = SVector{2, Float64}(1.0, -100.0)
        rho = SVector{2, Float64}(1.0, 0.01)
        rmx = SVector{2, Float64}(0.12, -0.03)
        rmy = SVector{2, Float64}(-0.05, 0.02)
        rmz = SVector{2, Float64}(0.08, -0.01)
        rex, rey, rez = 0.3, -0.2, 0.1
        c2 = 100.0
        dmx, dmy, dmz, de = LingXiaoFluid._solve_lorentz_e_system(bx, by, bz, qm, rho, rmx, rmy, rmz, rex, rey, rez, bdt, c2)

        A = zeros(Float64, 9, 9)
        for i in 1:9
            A[i, i] = 1.0
        end
        rhs = Float64[rmx[1], rmy[1], rmz[1], rmx[2], rmy[2], rmz[2], rex, rey, rez]
        for f in 1:2
            off = 3 * (f - 1)
            a = bdt * qm[f]
            A[off + 1, off + 2] -= a * bz; A[off + 1, off + 3] += a * by
            A[off + 2, off + 1] += a * bz; A[off + 2, off + 3] -= a * bx
            A[off + 3, off + 1] -= a * by; A[off + 3, off + 2] += a * bx
            ae = a * rho[f]
            A[off + 1, 7] -= ae; A[off + 2, 8] -= ae; A[off + 3, 9] -= ae
            aj = bdt * c2 * qm[f]
            A[7, off + 1] += aj; A[8, off + 2] += aj; A[9, off + 3] += aj
        end
        ref = SMatrix{9, 9, Float64}(A) \ SVector{9, Float64}(rhs)
        got = SVector{9, Float64}(dmx[1], dmy[1], dmz[1], dmx[2], dmy[2], dmz[2], de[1], de[2], de[3])
        rel_err = maximum(abs.(ref .- got)) / max(1.0, maximum(abs.(ref)))
        @test rel_err < 1.0e-13
    end
end
