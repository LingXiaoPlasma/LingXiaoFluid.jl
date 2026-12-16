using Documenter
using DocumenterVitepress
using AMReX
using LingXiaoFluid

!AMReX.amrex_initialized() && AMReX.amrex_init(false)

DocMeta.setdocmeta!(LingXiaoFluid, :DocTestSetup, :(using AMReX, LingXiaoFluid); recursive = true)

try
    makedocs(;
        modules = [LingXiaoFluid],
        authors = "Hongyang Zhou <hyzhou@umich.edu>",
        repo = Remotes.GitHub("LingXiaoPlasma", "LingXiaoFluid.jl"),
        sitename = "LingXiaoFluid.jl",
        format = DocumenterVitepress.MarkdownVitepress(
            repo = "github.com/LingXiaoPlasma/LingXiaoFluid.jl",
            devbranch = "main",
            devurl = "dev",
            build_vitepress = get(ENV, "BUILD_VITEPRESS", "true") == "true",
        ),
        pages = [
            "Home" => "index.md",
            "Equations & Physics" => "equations_physics.md",
            "Numerics, CT & AMR" => "numerics_amr.md",
            "Semi-Implicit & Implicit Solvers" => "implicit_solvers.md",
            "Space Weather & PARAM.in" => "space_weather_param.md",
            "API Reference" => "api.md",
        ],
        checkdocs = :none,
        warnonly = true,
    )
finally
    GC.gc()
    if AMReX.amrex_initialized()
        AMReX.amrex_finalize()
    end
end
