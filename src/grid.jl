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
mutable struct FluidGrid
    config::GridConfig
    amr::AMReX.JlAmrCoreAllocated
    cell_status::Vector{AMReX.JliMultiFabAllocated}
    is_fake_1d::Bool
    is_fake_2d::Bool
    ndim::Int
    active_dirs::NTuple{3, Bool}
    refine_shapes::Vector{AbstractGeoShape}
end

function FluidGrid(cfg::GridConfig; refine_shapes::Vector{AbstractGeoShape} = AbstractGeoShape[])
    nx, ny, nz = cfg.n_cells
    is_fake_2d = (nz == 1)
    is_fake_1d = (ny == 1 && nz == 1)
    ndim = is_fake_1d ? 1 : (is_fake_2d ? 2 : 3)
    active_dirs = (nx > 1, ny > 1, nz > 1)

    rb = AMReX.RealBox(
        cfg.prob_lo[1], cfg.prob_lo[2], cfg.prob_lo[3],
        cfg.prob_hi[1], cfg.prob_hi[2], cfg.prob_hi[3],
    )
    mgs = (
        cfg.max_grid_size,
        is_fake_1d ? 1 : cfg.max_grid_size,
        is_fake_2d ? 1 : cfg.max_grid_size,
    )
    bf = cfg.blocking_factor
    bfx = min(bf, max(1, gcd(nx, bf)))
    bfy = is_fake_1d ? 1 : min(bf, max(1, gcd(ny, bf)))
    bfz = is_fake_2d ? 1 : min(bf, max(1, gcd(nz, bf)))

    amr = AMReX.AmrCore(
        rb, cfg.n_cells;
        max_level = cfg.max_level,
        coord = 0,
        is_periodic = cfg.is_periodic,
        max_grid_size = mgs,
        blocking_factor = (bfx, bfy, bfz),
    )

    _register_static_refine_shapes!(amr, refine_shapes)
    AMReX.init_from_scratch!(amr, 0.0)

    nlev = Int(AMReX.finest_level(amr)) + 1
    cell_status = Vector{AMReX.JliMultiFabAllocated}(undef, nlev)
    grid = FluidGrid(cfg, amr, cell_status, is_fake_1d, is_fake_2d, ndim, active_dirs, copy(refine_shapes))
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
    cell_status = Vector{AMReX.JliMultiFabAllocated}(undef, nlev)
    grid = FluidGrid(cfg, amr, cell_status, is_fake_1d, is_fake_2d, ndim, active_dirs, copy(refine_shapes))
    rebuild_status_masks!(grid)
    return grid
end

function _register_static_refine_shapes!(amr::AMReX.JlAmrCore, shapes::Vector{AbstractGeoShape})
    for s in shapes
        if s isa BoxShape
            AMReX.add_tag_box!(amr, s.lo[1], s.lo[2], s.lo[3], s.hi[1], s.hi[2], s.hi[3])
        elseif s isa SphereShape
            r = s.radius
            AMReX.add_tag_box!(
                amr, s.center[1] - r, s.center[2] - r, s.center[3] - r,
                s.center[1] + r, s.center[2] + r, s.center[3] + r,
            )
        elseif s isa ShellShape
            r = s.r_outer
            AMReX.add_tag_box!(
                amr, s.center[1] - r, s.center[2] - r, s.center[3] - r,
                s.center[1] + r, s.center[2] + r, s.center[3] + r,
            )
        end
    end
    return nothing
end

# Grid accessors (matching LingXiaoPIC.jl naming)
@inline AMReX.finest_level(g::FluidGrid)::Int = Int(AMReX.finest_level(g.amr))
@inline AMReX.max_level(g::FluidGrid)::Int = Int(AMReX.max_level(g.amr))
@inline n_levels(g::FluidGrid)::Int = AMReX.finest_level(g) + 1
@inline AMReX.geometry(g::FluidGrid, lev::Int = 0) = AMReX.geometry(g.amr, Int32(lev))
@inline AMReX.box_array(g::FluidGrid, lev::Int = 0) = AMReX.box_array(g.amr, Int32(lev))
@inline AMReX.dist_map(g::FluidGrid, lev::Int = 0) = AMReX.dist_map(g.amr, Int32(lev))
@inline AMReX.cell_size(g::FluidGrid, lev::Int = 0) = AMReX.cell_sizes(AMReX.geometry(g, lev))
@inline AMReX.inv_cell_size(g::FluidGrid, lev::Int = 0) = AMReX.inv_cell_sizes(AMReX.geometry(g, lev))
@inline AMReX.prob_lo(g::FluidGrid, lev::Int = 0) = AMReX.prob_lo_tuple(AMReX.geometry(g, lev))
@inline AMReX.prob_hi(g::FluidGrid, lev::Int = 0) = AMReX.prob_hi_tuple(AMReX.geometry(g, lev))
@inline AMReX.ref_ratio_tuple(g::FluidGrid, lev::Int = 0) = AMReX.ref_ratio_tuple(g.amr, Int32(lev))

"""
    face_box_array(g::FluidGrid, lev::Int, dir::Int) -> JlBoxArrayAllocated

Return the face-centered `BoxArray` for level `lev` and direction `dir ∈ (1, 2, 3)`.
"""
@inline function face_box_array(g::FluidGrid, lev::Int, dir::Int)
    dirs = (dir == 1, dir == 2, dir == 3)
    return AMReX.nodal_box_array(AMReX.box_array(g, lev); dirs = dirs)
end

@inline function cell_volume(g::FluidGrid, lev::Int = 0)::Float64
    dx = AMReX.cell_size(g, lev)
    g.is_fake_1d && return dx[1]
    g.is_fake_2d && return dx[1] * dx[2]
    return dx[1] * dx[2] * dx[3]
end

@inline inv_cell_volume(g::FluidGrid, lev::Int = 0)::Float64 = 1.0 / cell_volume(g, lev)

@inline function cell_center(plo::NTuple{3, Float64}, dx::NTuple{3, Float64}, i::Int, j::Int, k::Int)::NTuple{3, Float64}
    return (
        plo[1] + (i + 0.5) * dx[1],
        plo[2] + (j + 0.5) * dx[2],
        plo[3] + (k + 0.5) * dx[3],
    )
end

function allocate_cell_mf(
        g::FluidGrid, lev::Int, ncomp::Int, nghost::Int = g.config.n_ghost;
        init_val::Float64 = 0.0,
    )::AMReX.JlMultiFabAllocated
    mf = AMReX.MultiFab(AMReX.box_array(g, lev), AMReX.dist_map(g, lev), ncomp, nghost)
    AMReX.set_val!(mf, init_val)
    return mf
end

function allocate_face_mf(
        g::FluidGrid, lev::Int, dir::Int, ncomp::Int, nghost::Int = 0;
        init_val::Float64 = 0.0,
    )::AMReX.JlMultiFabAllocated
    fba = face_box_array(g, lev, dir)
    mf = AMReX.MultiFab(fba, AMReX.dist_map(g, lev), ncomp, nghost)
    AMReX.set_val!(mf, init_val)
    return mf
end

function allocate_cell_imf(
        g::FluidGrid, lev::Int, ncomp::Int, nghost::Int = g.config.n_ghost;
        init_val::Int32 = Int32(0),
    )::AMReX.JliMultiFabAllocated
    imf = AMReX.iMultiFab(AMReX.box_array(g, lev), AMReX.dist_map(g, lev), ncomp, nghost)
    AMReX.set_val!(imf, init_val)
    return imf
end

function rebuild_status_masks!(g::FluidGrid)
    nlev = n_levels(g)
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
    cs = g.cell_status[lev + 1]
    geom = AMReX.geometry(g, lev)
    dom = AMReX.domain(geom)
    rx_dom, ry_dom, rz_dom = AMReX.bounds(dom)
    dlo = (first(rx_dom), first(ry_dom), first(rz_dom))
    dhi = (last(rx_dom), last(ry_dom), last(rz_dom))
    is_per = g.config.is_periodic
    plo = AMReX.prob_lo(g, lev)
    dx = AMReX.cell_size(g, lev)
    use_body = g.config.use_body
    bcenter = g.config.body_center
    brad2 = g.config.body_radius * g.config.body_radius

    init_ghost = Bit.set_lev_boundary(Int32(0))
    AMReX.set_val!(cs, init_ghost)

    init_valid = Bit.set_owner(Int32(0))
    AMReX.each_fab(cs) do _, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            arr[i, j, k, 1] = init_valid
        end
    end

    AMReX.fill_boundary!(cs, geom)

    AMReX.each_fab(cs) do _, _, arr
        ax, ay, az = axes(arr, 1), axes(arr, 2), axes(arr, 3)
        @inbounds for k in az, j in ay, i in ax
            s = arr[i, j, k, 1]
            out_x = !is_per[1] && (i < dlo[1] || i > dhi[1])
            out_y = !is_per[2] && (j < dlo[2] || j > dhi[2])
            out_z = !is_per[3] && (k < dlo[3] || k > dhi[3])
            if out_x || out_y || out_z
                s = Bit.set_domain_boundary(s)
            end
            if use_body
                xc, yc, zc = cell_center(plo, dx, i, j, k)
                ddx = xc - bcenter[1]
                ddy = yc - bcenter[2]
                ddz = g.is_fake_2d ? 0.0 : (zc - bcenter[3])
                if ddx * ddx + ddy * ddy + ddz * ddz <= brad2
                    s = Bit.set_body(s)
                end
            end
            arr[i, j, k, 1] = s
        end
    end
    return nothing
end

function mark_refined_cells!(g::FluidGrid)
    nlev = n_levels(g)
    for lev in 0:(nlev - 2)
        cs = g.cell_status[lev + 1]
        fba = AMReX.box_array(g, lev + 1)
        rr = AMReX.ref_ratio_tuple(g, lev)
        rrx, rry, rrz = Int(rr[1]), Int(rr[2]), Int(rr[3])
        AMReX.each_fab(cs) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                fi = i * rrx
                fj = j * rry
                fk = g.is_fake_2d ? k : k * rrz
                if AMReX.contains_cell(fba, Int32(fi), Int32(fj), Int32(fk))
                    arr[i, j, k, 1] = Bit.set_refined(arr[i, j, k, 1])
                end
            end
        end
        AMReX.fill_boundary!(cs, AMReX.geometry(g, lev))
    end
    return nothing
end
