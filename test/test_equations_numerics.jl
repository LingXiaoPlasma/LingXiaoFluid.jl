@testset "Numerics: TVD Limiters, Riemann Fluxes & Zero-Allocation Kernels" begin
    @testset "TVD Limiters (FirstOrder, Minmod, MC, MC3)" begin
        # Linear profile w = [0, 1, 2, 3]: all 2nd-order limiters recover exact face value 1.5
        for lim in (MinmodLimiter(), McLimiter(), Mc3Limiter())
            l, r = @inferred reconstruct(lim, 0.0, 1.0, 2.0, 3.0, 1.5)
            @test isapprox(l, 1.5; atol = 1.0e-14)
            @test isapprox(r, 1.5; atol = 1.0e-14)
        end
        # Local extremum [0, 2, 1, 3]: slope must be zeroed (TVD)
        for lim in (MinmodLimiter(), McLimiter(), Mc3Limiter())
            l, r = reconstruct(lim, 0.0, 2.0, 1.0, 3.0, 1.5)
            @test l == 2.0
            @test r == 1.0
        end
        # Zero allocation check
        reconstruct(Mc3Limiter(), 0.0, 1.0, 2.0, 3.0, 1.2)
        @test @allocated(reconstruct(Mc3Limiter(), 0.0, 1.0, 2.0, 3.0, 1.2)) == 0
    end

    @testset "MHD Flux Schemes Consistency & Zero Allocation" begin
        phys = MhdPhysics(MhdEq)
        w_const = SVector{8, Float64}(1.2, 0.5, -0.3, 0.2, 0.75, 0.4, -0.2, 0.8)
        b0 = (0.1, -0.2, 0.3)
        f_phys, _ = physical_flux(phys, w_const, 1, b0)

        for scheme in (RusanovFlux(), LindeFlux(), SokolovFlux(), HlldFlux())
            fd = @inferred face_flux(phys, scheme, w_const, w_const, 1, b0)
            for n in 1:nflux(MhdEq)
                @test isapprox(fd[n], f_phys[n]; rtol = 1.0e-12, atol = 1.0e-13)
            end
            @test fd[icmax(phys)] > 0.0
            # Zero heap allocations
            @test @allocated(face_flux(phys, scheme, w_const, w_const, 1, b0)) == 0
        end
    end

    @testset "High-order Limiters (WENO3, WENOZ5, PPM) & Convergence" begin
        @test required_ghosts(FirstOrderLimiter()) == 2
        @test required_ghosts(Mc3Limiter()) == 2
        @test required_ghosts(Weno3Limiter()) == 2
        @test required_ghosts(WenoZ5Limiter()) == 3
        @test required_ghosts(PpmLimiter()) == 3
        @test make_limiter(LIMITER_WENO3, 2) isa Weno3Limiter
        @test make_limiter(LIMITER_WENOZ5, 2) isa WenoZ5Limiter
        @test make_limiter(LIMITER_PPM, 2) isa PpmLimiter

        ql3, qr3 = reconstruct(Weno3Limiter(), 2.5, 2.5, 2.5, 2.5, 1.5)
        @test ql3 ≈ 2.5 atol = 1.0e-13
        @test qr3 ≈ 2.5 atol = 1.0e-13
        for lim6 in (WenoZ5Limiter(), PpmLimiter())
            ql6, qr6 = reconstruct(lim6, 2.5, 2.5, 2.5, 2.5, 2.5, 2.5, 1.5)
            @test ql6 ≈ 2.5 atol = 1.0e-13
            @test qr6 ≈ 2.5 atol = 1.0e-13
            v0 = SVector{1, Float64}(2.5)
            vql, vqr = LingXiaoFluid._reconstruct_vec6(lim6, v0, v0, v0, v0, v0, v0, 1.5)
            @test vql[1] ≈ 2.5 atol = 1.0e-13
            @test vqr[1] ≈ 2.5 atol = 1.0e-13
        end

        @test_throws ArgumentError FluidSolver(
            FluidGrid(GridConfig(n_cells = (16, 1, 1), n_ghost = 2)),
            ScalarPhysics();
            solver_cfg = SolverConfig(limiter = LIMITER_WENOZ5),
        )
        @test_throws ArgumentError FluidSolver(
            FluidGrid(GridConfig(n_cells = (16, 1, 1), n_ghost = 2)),
            ScalarPhysics();
            solver_cfg = SolverConfig(limiter = LIMITER_PPM),
        )

        # WenoZ5 5th-order smooth spatial convergence on 1D periodic scalar advection
        errs = Float64[]
        for N in (16, 32)
            g = FluidGrid(
                GridConfig(
                    n_cells = (N, 1, 1),
                    prob_lo = (0.0, 0.0, 0.0),
                    prob_hi = (1.0, 1.0, 1.0),
                    is_periodic = (true, true, true),
                    n_ghost = 3,
                    max_grid_size = N,
                    blocking_factor = 4,
                )
            )
            scfg = SolverConfig(
                n_order = 2, limiter = LIMITER_WENOZ5,
                n_stage = 3, is_half_step = false, is_time_accurate = true,
            )
            s = FluidSolver(g, ScalarPhysics(; velocity = (1.0, 0.0, 0.0)); solver_cfg = scfg)
            ic = (x, y, z) -> (2.0 + sin(2π * x),)
            init_state!(s, ic)
            dt_step = 0.0005
            n_steps = 40 # T = 0.02 -> small temporal error, pure spatial error
            for _ in 1:n_steps
                step!(s; dt = dt_step)
            end
            t_end = n_steps * dt_step
            plo = AMReX.prob_lo(g, 0)
            dx = AMReX.cell_size(g, 0)
            max_err = 0.0
            AMReX.each_fab(s.state_new[1]; tiling = false) do _, vbx, arr
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    xc, _, _ = cell_center(plo, dx, i, j, k)
                    exact = 2.0 + sin(2π * (xc - t_end))
                    max_err = max(max_err, abs(arr[i, j, k, 1] - exact))
                end
            end
            push!(errs, max_err)
        end
        order = log2(errs[1] / errs[2])
        @test order >= 4.5
    end
end
