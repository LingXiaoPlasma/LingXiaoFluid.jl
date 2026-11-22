using Documenter
using AMReX
using FLX

!AMReX.amrex_initialized() && AMReX.amrex_init(false)

DocMeta.setdocmeta!(FLX, :DocTestSetup, :(using AMReX, FLX); recursive = true)

try
    makedocs(;
        modules = [FLX],
        authors = "Hongyang Zhou <hyzhou@umich.edu>",
        sitename = "FLX.jl",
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
