using Documenter
using AMReX
using LingXiaoFluid

!AMReX.amrex_initialized() && AMReX.amrex_init(false)

DocMeta.setdocmeta!(LingXiaoFluid, :DocTestSetup, :(using AMReX, LingXiaoFluid); recursive = true)

try
    makedocs(;
        modules = [LingXiaoFluid],
        authors = "Hongyang Zhou <hyzhou@umich.edu>",
        sitename = "LingXiaoFluid.jl",
        pages = [
            "Home" => "index.md",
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
