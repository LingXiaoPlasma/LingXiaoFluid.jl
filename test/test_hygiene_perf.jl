using Aqua

@testset "Code Quality & Hygiene (Aqua.jl)" begin
    Aqua.test_all(
        LingXiaoFluid;
        ambiguities = false,
        piracies = false,
        stale_deps = false,
        persistent_tasks = false,
        deps_compat = (check_extras = false, ignore = [:AMReX, :LinearAlgebra, :Printf]),
    )
    own_piracies = filter(Aqua.Piracy.hunt(LingXiaoFluid)) do m
        !occursin("CxxWrap", string(m.sig))
    end
    @test isempty(own_piracies)
end
