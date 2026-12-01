using Test
using LinearAlgebra
using StaticArrays
using TimerOutputs
using AMReX
using LingXiaoFluid
using Unitful

function parse_test_args(args::Vector{String})
    filters = String[]
    include_expensive = false
    for a in args
        if a == "--include-expensive" || a == "--all"
            include_expensive = true
        elseif startswith(a, "--test=")
            push!(filters, lowercase(split(a, '='; limit = 2)[2]))
        elseif !startswith(a, "-")
            push!(filters, lowercase(a))
        end
    end
    return filters, include_expensive
end

const TEST_SUITES = [
    ("hygiene_perf", "test_hygiene_perf.jl", ["hygiene", "aqua", "perf"]),
    ("phase1", "test_phase1.jl", ["phase1", "bit", "units", "equations", "grid"]),
    ("equations_numerics", "test_equations_numerics.jl", ["numerics", "limiters", "fluxes"]),
    ("scalar_advection", "test_scalar_advection.jl", ["scalar", "advection", "amr"]),
    ("mhd_physics", "test_mhd_physics.jl", ["mhd", "shock", "alfven", "ot", "blast", "subcycling", "io"]),
    ("phase3", "test_phase3.jl", ["phase3", "multiion", "fivemoment", "implicit", "semi_implicit", "param", "diagnostics", "fleks"]),
    ("sixmoment", "test_sixmoment.jl", ["sixmoment", "6moment", "aniso"]),
    ("tenmoment", "test_tenmoment.jl", ["tenmoment", "10moment", "gkeyll"]),
    ("space_weather", "test_space_weather.jl", ["space_weather", "ionosphere", "exosphere"]),
    ("gpu_backend", "test_gpu_backend.jl", ["gpu", "cuda"]),
]

function should_run_suite(name::String, aliases::Vector{String}, filters::Vector{String})
    isempty(filters) && return true
    candidates = vcat([lowercase(name)], aliases)
    return any(f -> any(c -> occursin(f, c), candidates), filters)
end

const (TEST_FILTERS, INCLUDE_EXPENSIVE) = parse_test_args(ARGS)

try
    @testset "LingXiaoFluid.jl Test Suite" begin
        for (suite_name, filename, aliases) in TEST_SUITES
            if should_run_suite(suite_name, aliases, TEST_FILTERS)
                if suite_name != "hygiene_perf" && !AMReX.amrex_initialized()
                    AMReX.amrex_init(false)
                end
                include(filename)
            end
        end
    end
finally
    GC.gc()
    if AMReX.amrex_initialized()
        AMReX.amrex_finalize()
    end
end
