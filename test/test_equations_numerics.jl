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
end
