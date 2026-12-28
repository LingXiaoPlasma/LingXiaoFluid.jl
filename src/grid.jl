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
    const config::GridConfig
    const amr::AMReX.JlAmrCoreAllocated
    const geoms::Vector{AMReX.JlGeometryAllocated}
    const domain_lo::Vector{NTuple{3, Int}}
    const domain_hi::Vector{NTuple{3, Int}}
    const cell_status::Vector{AMReX.JliMultiFabAllocated}
    const is_fake_1d::Bool
    const is_fake_2d::Bool
    const ndim::Int
    const active_dirs::NTuple{3, Bool}
    const is_gpu::Bool
    const refine_shapes::Vector{AbstractGeoShape}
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
        ref_ratio = cfg.ref_ratio,
        init = false,
    )

    _register_static_refine_shapes!(amr, refine_shapes)
    AMReX.init_from_scratch!(amr, 0.0)

    nlev = Int(AMReX.finest_level(amr)) + 1
    geoms = cache_level_geometries(amr)
    dlo, dhi = _cache_domain_bounds(geoms)
    cell_status = Vector{AMReX.JliMultiFabAllocated}(undef, nlev)
    grid = FluidGrid(cfg, amr, geoms, dlo, dhi, cell_status, is_fake_1d, is_fake_2d, ndim, active_dirs, AMReX.is_gpu_build(), copy(refine_shapes))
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
    grid = FluidGrid(cfg, amr, geoms, dlo, dhi, cell_status, is_fake_1d, is_fake_2d, ndim, active_dirs, AMReX.is_gpu_build(), copy(refine_shapes))
    rebuild_status_masks!(grid)
    return grid
end

@inline _is_gpu(g::FluidGrid)::Bool = g.is_gpu
@inline _is_gpu_mf(mf::Union{AMReX.JlMultiFab, AMReX.JliMultiFab})::Bool =
    AMReX.is_gpu_build() && !AMReX.is_host_accessible(mf)

function _register_static_refine_shapes!(amr::AMReX.JlAmrCore, shapes::Vector{AbstractGeoShape})
    for s in shapes
        register_refine_shape!(amr, s)
    end
    return nothing
end

@inline LingXiaoBase.is_fake_1d(g::FluidGrid) = g.is_fake_1d
@inline LingXiaoBase.is_fake_2d(g::FluidGrid) = g.is_fake_2d
@inline LingXiaoBase.ndim_spatial(g::FluidGrid) = g.ndim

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

function allocate_edge_mf(
        g::FluidGrid, lev::Integer, dir::Integer, ncomp::Integer,
        nghost::Union{Integer, NTuple{3, Integer}} = 0;
        init_val::Float64 = 0.0,
    )::AMReX.JlMultiFabAllocated
    return AMReX.allocate_edge_mf(g.amr, lev, dir, ncomp, nghost; init_val = init_val)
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
    copy!(g.geoms, cache_level_geometries(g.amr))
    dlo, dhi = _cache_domain_bounds(g.geoms)
    copy!(g.domain_lo, dlo)
    copy!(g.domain_hi, dhi)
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

const _TileEntry = Tuple{AMReX.TileHandle, AMReX.Array4View{AMReX.AMREX_REAL_TYPE}}

function _collect_tiles!(tile_buf::Vector{_TileEntry}, mf::AMReX.JlMultiFab, tiling::Bool)
    empty!(tile_buf)
    AMReX.each_fab(mf; tiling = tiling) do mfi, vbx, arr
        push!(tile_buf, (AMReX.TileHandle(AMReX.index(mfi), AMReX.local_tile_index(mfi), vbx), arr))
    end
    return tile_buf
end

@noinline function _run_tiles_threaded(f::F, tbuf::Vector{_TileEntry}, ntiles::Int) where {F}
    Threads.@threads :static for idx in 1:ntiles
        entry = @inbounds tbuf[idx]
        f(entry[1], entry[1].vbx, entry[2])
    end
    return nothing
end

@noinline function _each_fab_threaded(
        f::F, mf::AMReX.JlMultiFab,
        tile_buf::Union{Nothing, Vector{_TileEntry}}, allow_tiling::Bool,
    ) where {F}
    nloc = Int(AMReX.local_size(mf))
    nloc == 0 && return nothing
    if !allow_tiling && nloc <= 1
        return AMReX.each_fab(f, mf; tiling = false)
    end
    do_tile = allow_tiling && (nloc < Threads.nthreads())
    tbuf = tile_buf === nothing ? _TileEntry[] : tile_buf
    _collect_tiles!(tbuf, mf, do_tile)
    ntiles = length(tbuf)
    ntiles == 0 && return nothing
    if ntiles == 1
        entry1 = @inbounds tbuf[1]
        return f(entry1[1], entry1[1].vbx, entry1[2])
    end
    return _run_tiles_threaded(f, tbuf, ntiles)
end

@inline function _each_fab(
        f::F, mf::AMReX.JlMultiFab, use_threading::Bool,
        tile_buf::Union{Nothing, Vector{_TileEntry}} = nothing;
        allow_tiling::Bool = true,
    ) where {F}
    if !use_threading || Threads.nthreads() <= 1
        return AMReX.each_fab(f, mf; tiling = false)
    end
    return _each_fab_threaded(f, mf, tile_buf, allow_tiling)
end
