# FluidGrid wrapping AMReX.JlAmrCore and managing cell_status bitmasks
# Mirrors LingXiaoPIC.jl/src/grid.jl and FLX/src/core/Grid.cpp so LingXiaoFluid.jl and LingXiaoPIC.jl can share a grid.

"""
    FluidGrid(cfg::GridConfig; refine_shapes=AbstractGeoShape[])
    FluidGrid(amr::AMReX.JlAmrCoreAllocated, cfg::GridConfig; refine_shapes=AbstractGeoShape[])

Multi-level block-structured Cartesian AMR grid wrapping `AMReX.JlAmrCoreAllocated` and
maintaining cell-centered `cell_status` (`iMultiFab`) bitmasks across `0:finest_level(grid)`.
Supports 1D (`ny == 1 && nz == 1`), fake-2D (`nz == 1`), and full 3D grids, as well as
wrapping an existing `AMReX.AmrCore` for native shared-grid coupling with `LingXiaoPIC.jl`.
"""
mutable struct FluidGrid <: AbstractAMReXGrid{3}
    config::GridConfig
    amr::AMReX.JlAmrCoreAllocated
    geoms::Vector{AMReX.JlGeometryAllocated}
    domain_lo::Vector{NTuple{3, Int}}
    domain_hi::Vector{NTuple{3, Int}}
    cell_status::Vector{AMReX.JliMultiFabAllocated}
    is_fake_1d::Bool
    is_fake_2d::Bool
    ndim::Int
    active_dirs::NTuple{3, Bool}
    refine_shapes::Vector{AbstractGeoShape}
end

function _cache_domain_bounds(geoms::Vector{AMReX.JlGeometryAllocated})
    nlev = length(geoms)
    dlo = Vector{NTuple{3, Int}}(undef, nlev)
    dhi = Vector{NTuple{3, Int}}(undef, nlev)
    @inbounds for l in 1:nlev
        dom = AMReX.domain(geoms[l])
        rx, ry, rz = AMReX.bounds(dom)
        dlo[l] = (first(rx), first(ry), first(rz))
        dhi[l] = (last(rx), last(ry), last(rz))
    end
    return dlo, dhi
end

function FluidGrid(cfg::GridConfig; refine_shapes::Vector{AbstractGeoShape} = AbstractGeoShape[])
    nx, ny, nz = cfg.n_cells
    is_fake_2d = (nz == 1)
    is_fake_1d = (ny == 1 && nz == 1)
    ndim = is_fake_1d ? 1 : (is_fake_2d ? 2 : 3)
    active_dirs = (nx > 1, ny > 1, nz > 1)

    amr = build_amrcore(
        cfg.n_cells, cfg.prob_lo, cfg.prob_hi;
        max_level = cfg.max_level,
        coord = 0,
        is_periodic = cfg.is_periodic,
        max_grid_size = cfg.max_grid_size,
        blocking_factor = cfg.blocking_factor,
        init = false,
    )

    _register_static_refine_shapes!(amr, refine_shapes)
    AMReX.init_from_scratch!(amr, 0.0)

    nlev = Int(AMReX.finest_level(amr)) + 1
    geoms = cache_level_geometries(amr)
    dlo, dhi = _cache_domain_bounds(geoms)
    cell_status = Vector{AMReX.JliMultiFabAllocated}(undef, nlev)
    grid = FluidGrid(cfg, amr, geoms, dlo, dhi, cell_status, is_fake_1d, is_fake_2d, ndim, active_dirs, copy(refine_shapes))
    rebuild_status_masks!(grid)
    return grid
end

function FluidGrid(amr::AMReX.JlAmrCoreAllocated, cfg::GridConfig; refine_shapes::Vector{AbstractGeoShape} = AbstractGeoShape[])
    nx, ny, nz = cfg.n_cells
    is_fake_2d = (nz == 1)
    is_fake_1d = (ny == 1 && nz == 1)
    ndim = is_fake_1d ? 1 : (is_fake_2d ? 2 : 3)
    active_dirs = (nx > 1, ny > 1, nz > 1)
    nlev = Int(AMReX.finest_level(amr)) + 1
    geoms = cache_level_geometries(amr)
    dlo, dhi = _cache_domain_bounds(geoms)
    cell_status = Vector{AMReX.JliMultiFabAllocated}(undef, nlev)
    grid = FluidGrid(cfg, amr, geoms, dlo, dhi, cell_status, is_fake_1d, is_fake_2d, ndim, active_dirs, copy(refine_shapes))
    rebuild_status_masks!(grid)
    return grid
end

function _register_static_refine_shapes!(amr::AMReX.JlAmrCore, shapes::Vector{AbstractGeoShape})
    for s in shapes
        register_refine_shape!(amr, s)
    end
    return nothing
end

@inline LingXiaoBase.is_fake_1d(g::FluidGrid) = g.is_fake_1d
@inline LingXiaoBase.is_fake_2d(g::FluidGrid) = g.is_fake_2d

function allocate_cell_mf(
        g::FluidGrid, lev::Integer, ncomp::Integer,
        nghost::Union{Integer, NTuple{3, Integer}} = g.config.n_ghost;
        init_val::Float64 = 0.0,
    )::AMReX.JlMultiFabAllocated
    return AMReX.allocate_cell_mf(g.amr, lev, ncomp, nghost; init_val = init_val)
end

function allocate_face_mf(
        g::FluidGrid, lev::Integer, dir::Integer, ncomp::Integer,
        nghost::Union{Integer, NTuple{3, Integer}} = 0;
        init_val::Float64 = 0.0,
    )::AMReX.JlMultiFabAllocated
    return AMReX.allocate_face_mf(g.amr, lev, dir, ncomp, nghost; init_val = init_val)
end

function allocate_cell_imf(
        g::FluidGrid, lev::Integer, ncomp::Integer,
        nghost::Union{Integer, NTuple{3, Integer}} = g.config.n_ghost;
        init_val::Int32 = Int32(0),
    )::AMReX.JliMultiFabAllocated
    return AMReX.allocate_cell_imf(g.amr, lev, ncomp, nghost; init_val = init_val)
end

function rebuild_status_masks!(g::FluidGrid)
    nlev = n_levels(g)
    g.geoms = cache_level_geometries(g.amr)
    g.domain_lo, g.domain_hi = _cache_domain_bounds(g.geoms)
    resize!(g.cell_status, nlev)
    ng = g.config.n_ghost
    for lev in 0:(nlev - 1)
        g.cell_status[lev + 1] = allocate_cell_imf(g, lev, 1, ng)
        update_cell_status!(g, lev)
    end
    if nlev > 1
        mark_refined_cells!(g)
    end
    return nothing
end

function update_cell_status!(g::FluidGrid, lev::Int)
    LingXiaoBase.update_cell_status!(
        g.cell_status[lev + 1],
        AMReX.geometry(g, lev),
        g.config.is_periodic;
        is_fake_2d = g.is_fake_2d,
        use_body = g.config.use_body,
        body_center = g.config.body_center,
        body_radius = g.config.body_radius,
        mark_edges_and_new = false,
    )
    return nothing
end

function mark_refined_cells!(g::FluidGrid)
    LingXiaoBase.mark_refined_cells!(g.cell_status, g; mark_neighbours = false)
    return nothing
end
