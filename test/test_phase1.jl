@testset "Phase 1: Bitmasks, Units, Equation Traits & FluidGrid" begin
    @testset "Bit status flags (FLEKS/FLX parity)" begin
        @test Bit.iLevBny_ == Int32(0)
        @test Bit.iDomainBny_ == Int32(1)
        @test Bit.iRefined_ == Int32(6)
        @test Bit.iBody_ == Int32(8)
        @test Bit.iPicActive_ == Int32(16)
        @test Bit.iPicBuffer_ == Int32(17)

        s = Bit.set_owner(Int32(0))
        @test Bit.is_leaf(s)
        @test Bit.is_true_leaf(s)
        @test !Bit.is_leaf(Bit.set_refined(s))
        @test !Bit.is_true_leaf(Bit.set_body(s))
        @test Bit.is_pic_active(Bit.set_pic_active(s))
    end

    @testset "Unit systems" begin
        nu = NormalizedUnits()
        @test to_code(nu, 2.5, :length) == 2.5
        @test_throws ArgumentError to_physical(nu, 2.5, :velocity)
        @test_throws ArgumentError to_code(nu, 1.0u"m", :length)

        pu = PlanetaryMhdUnits()
        @test isapprox(to_code(pu, 6371.0u"km", :length), 1.0; rtol = 1.0e-12)
        @test isapprox(to_code(pu, 100.0u"km/s", :velocity), 1.0; rtol = 1.0e-12)
        b_code = to_code(pu, 5.0u"nT", :magnetic)
        @test isapprox(to_physical(pu, b_code, :magnetic), 5.0e-9; rtol = 1.0e-12)
    end

    @testset "Compile-time equation traits" begin
        @test @inferred(nvar(ScalarEq)) == 1
        @test @inferred(nvar(MhdEq)) == 8
        @test @inferred(nflux(MhdEq)) == 9
        @test @inferred(nvar(MhdHypEq)) == 9
        @test @inferred(nvar(MhdPeEq)) == 9
        @test @inferred(nvar(MhdHypPeEq)) == 10
        @test @inferred(nvar(MhdAnisoPEq)) == 9
        @test @inferred(nvar(MhdHpOpEq)) == 10
        @test @inferred(nvar(MultiIon2Eq)) == 13
        @test @inferred(nvar(MultiIonPeEq)) == 14
        @test @inferred(nvar(ThreeIonFluidPeEq)) == 19
        @test @inferred(nvar(FiveMomentEq{2})) == 18
        @test @inferred(nvar(SixMomentEq{2})) == 20
        @test @inferred(nflux(SixMomentEq{2})) == 22
        @test @inferred(nvar(TenMomentEq{2})) == 28
        @test @inferred(nflux(TenMomentEq{2})) == 28
        @test @inferred(nfluid(SixMomentEq{2})) == 2
        @test @inferred(nfluid(TenMomentEq{2})) == 2
        @test use_aniso(SixMomentEq{2})
        @test use_aniso(TenMomentEq{2})
        @test use_hyp(SixMomentEq{2})
        @test use_hyp(TenMomentEq{2})

        @test length(var_names(MhdEq)) == nvar(MhdEq)
        @test length(var_names(MhdHypPeEq)) == nvar(MhdHypPeEq)
        @test length(var_names(ThreeIonFluidPeEq)) == nvar(ThreeIonFluidPeEq)
        @test length(var_names(SixMomentEq{2})) == nvar(SixMomentEq{2})
        @test length(var_names(TenMomentEq{2})) == nvar(TenMomentEq{2})
        @test iFluidPxx(TenMomentEq{2}, 2) == 15
        @test iFluidPzz(TenMomentEq{2}, 2) == 20
        @test iBx(TenMomentEq{2}) == 21
        @test iHypE(TenMomentEq{2}) == 28
    end

    @testset "FluidGrid 2D AMR & Body Mask" begin
        cfg = GridConfig(
            n_cells = (16, 16, 1),
            prob_lo = (-4.0, -4.0, 0.0),
            prob_hi = (4.0, 4.0, 1.0),
            is_periodic = (false, false, true),
            max_level = 1,
            max_grid_size = 8,
            use_body = true,
            body_center = (0.0, 0.0, 0.0),
            body_radius = 1.0,
        )
        shapes = AbstractGeoShape[BoxShape((-1.5, -1.5, -1.0), (1.5, 1.5, 2.0))]
        grid = FluidGrid(cfg; refine_shapes = shapes)
        @test grid.is_fake_2d
        @test grid.ndim == 2
        @test n_levels(grid) == 2
        @test AMReX.finest_level(grid) == 1

        mf_cell = allocate_cell_mf(grid, 0, nvar(MhdEq), 2)
        mf_fx = allocate_face_mf(grid, 0, 1, nflux(MhdEq), 0)
        mf_fy = allocate_face_mf(grid, 0, 2, nflux(MhdEq), 0)
        @test AMReX.n_comp(mf_cell) == 8
        @test AMReX.n_comp(mf_fx) == 9
        @test AMReX.n_comp(mf_fy) == 9

        # Verify refined cells on level 0 and body cells on level 1
        n_refined = 0
        AMReX.each_fab(grid.cell_status[1]) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx
                Bit.is_refined(arr[i, j, k, 1]) && (n_refined += 1)
            end
        end
        @test n_refined > 0

        n_body = 0
        AMReX.each_fab(grid.cell_status[2]) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx
                Bit.is_body(arr[i, j, k, 1]) && (n_body += 1)
            end
        end
        @test n_body > 0
    end

    @testset "FluidGrid ref_ratio = 4" begin
        cfg = GridConfig(n_cells = (16, 16, 1), max_level = 1, ref_ratio = 4)
        grid = FluidGrid(cfg; refine_shapes = AbstractGeoShape[BoxShape((0.3, 0.3, -1.0), (0.7, 0.7, 2.0))])
        @test n_levels(grid) == 2
        @test AMReX.ref_ratio_tuple(grid, 0) == (4, 4, 1)
        @test all(AMReX.cell_size(grid, 1)[1:2] .≈ AMReX.cell_size(grid, 0)[1:2] ./ 4)

        # Subcycling and refluxing take the ratio from the grid
        solver = FluidSolver(
            grid, ScalarPhysics(; velocity = (1.0, 0.5, 0.0));
            solver_cfg = SolverConfig(use_subcycling = true),
        )
        init_state!(solver, (x, y, z) -> 1.0 + 0.5 * sin(2π * x) * cos(2π * y))
        mass0 = compute_totals(solver).mass
        run!(solver; max_steps = 3)
        @test compute_totals(solver).mass ≈ mass0 rtol = 1.0e-13
    end
end
