# GPU Semi-Implicit Resistivity (MLMG / Matrix-Free GMRES) and Full/Part-Implicit Newton-Krylov + Block-Jacobi

@inline _gvec_data(v::AMReX.GenericMPIDistVector) = v.data
@inline _gvec_data(v::AbstractVector) = v

# ------------------------------------------------------------------------------
# 1. Cell Resistivity & Shared Semi-Implicit Operators
# ------------------------------------------------------------------------------

@kernel function _compute_cell_eta_kernel!(
        e_entries, @Const(u_entries),
        @Const(max_nz::Int), @Const(ix::FT), @Const(iy::FT), @Const(iz::FT),
        @Const(tiny::FT), @Const(active::NTuple{3, Bool}),
        @Const(irho::Int), @Const(ip::Int), @Const(ibx::Int),
        rmodel,
    ) where {FT <: AbstractFloat}
    tx, ty, zf = @index(Global, NTuple)
    fab_idx = (zf - 1) ÷ max_nz + 1
    tz = (zf - 1) % max_nz + 1
    ee = @inbounds e_entries[fab_idx]
    if tx <= Int(ee.valid_dims[1]) && ty <= Int(ee.valid_dims[2]) && tz <= Int(ee.valid_dims[3])
        i = Int(ee.valid_lo[1]) + tx - 1; j = Int(ee.valid_lo[2]) + ty - 1; k = Int(ee.valid_lo[3]) + tz - 1

        u_arr = @inbounds u_entries[fab_idx].arr
        z0 = zero(FT)
        @inbounds begin
            rho = max(tiny, u_arr[i, j, k, irho])
            p = max(tiny, u_arr[i, j, k, ip])
            dBz_dy = active[2] ? (u_arr[i, j + 1, k, ibx + 2] - u_arr[i, j - 1, k, ibx + 2]) * iy : z0
            dBy_dz = active[3] ? (u_arr[i, j, k + 1, ibx + 1] - u_arr[i, j, k - 1, ibx + 1]) * iz : z0
            dBx_dz = active[3] ? (u_arr[i, j, k + 1, ibx] - u_arr[i, j, k - 1, ibx]) * iz : z0
            dBz_dx = active[1] ? (u_arr[i + 1, j, k, ibx + 2] - u_arr[i - 1, j, k, ibx + 2]) * ix : z0
            dBy_dx = active[1] ? (u_arr[i + 1, j, k, ibx + 1] - u_arr[i - 1, j, k, ibx + 1]) * ix : z0
            dBx_dy = active[2] ? (u_arr[i, j + 1, k, ibx] - u_arr[i, j - 1, k, ibx]) * iy : z0
            jmag = hypot(dBz_dy - dBy_dz, dBx_dz - dBz_dx, dBy_dx - dBx_dy)
            ee.arr[i, j, k, 1] = LF.eval_resistivity(rmodel, rho, p, jmag)
        end
    end
end

function _gpu_compute_cell_eta_level!(
        eta_mf::AMReX.JlMultiFab, u_desc::AMReX.BatchedMFDescriptor,
        grid::LF.FluidGrid, lev::Int, phys::LF.MhdPhysics{Eq}, backend,
    ) where {Eq}
    geom = AMReX.geometry(grid, lev)
    active = grid.active_dirs
    inv_dx = _AMREX_FT.(AMReX.inv_cell_size(grid, lev))
    half = _AMREX_FT(0.5)
    z0 = zero(_AMREX_FT)
    tiny = _AMREX_FT === Float64 ? 1.0e-30 : _AMREX_FT(1.0e-20)
    ix = active[1] ? half * inv_dx[1] : z0
    iy = active[2] ? half * inv_dx[2] : z0
    iz = active[3] ? half * inv_dx[3] : z0

    e_desc = _get_desc(eta_mf)
    n_fabs = e_desc.n_fabs
    if n_fabs > 0
        mx, my, mz = Int.(e_desc.max_valid_dims)
        if mx > 0 && my > 0 && mz > 0
            mzf = mz * n_fabs
            wg = _choose_wg(mx, my, mzf; max_threads = 256)
            _compute_cell_eta_kernel!(backend)(
                e_desc.entries, u_desc.entries, mz, ix, iy, iz, tiny, active,
                LF.iRho(Eq), LF.iP(Eq), LF.iBx(Eq),
                LF._to_precision(_AMREX_FT, phys.resistivity_model);
                ndrange = (mx, my, mzf), workgroupsize = wg,
            )
        end
    end
    AMReX.fill_boundary!(eta_mf, geom)

    p1, p2, p3 = grid.config.is_periodic
    if !(p1 && p2 && p3) && n_fabs > 0
        mx, my, mz = Int.(e_desc.max_valid_dims)
        if mx > 0 && my > 0 && mz > 0
            dlo = grid.domain_lo[lev + 1]
            dhi = grid.domain_hi[lev + 1]
            lo1 = p1 ? typemin(Int) : dlo[1]; hi1 = p1 ? typemax(Int) : dhi[1]
            lo2 = p2 ? typemin(Int) : dlo[2]; hi2 = p2 ? typemax(Int) : dhi[2]
            lo3 = p3 ? typemin(Int) : dlo[3]; hi3 = p3 ? typemax(Int) : dhi[3]
            gx = mx + 2; gy = my + 2; gz = mz + 2
            gzf = gz * n_fabs
            wg = _choose_wg(gx, gy, gzf; max_threads = 256)
            _ct_clamp_ghosts_kernel!(backend)(
                e_desc.entries, gz, lo1, hi1, lo2, hi2, lo3, hi3;
                ndrange = (gx, gy, gzf), workgroupsize = wg,
            )
        end
    end
    return nothing
end

@kernel function _semi_face_beta_kernel!(
        bf_entries, @Const(e_entries), @Const(max_nz::Int),
        @Const(di::Int), @Const(dj::Int), @Const(dk::Int), @Const(half::FT),
    ) where {FT <: AbstractFloat}
    tx, ty, zf = @index(Global, NTuple)
    fab_idx = (zf - 1) ÷ max_nz + 1
    tz = (zf - 1) % max_nz + 1
    be = @inbounds bf_entries[fab_idx]
    if tx <= Int(be.valid_dims[1]) && ty <= Int(be.valid_dims[2]) && tz <= Int(be.valid_dims[3])
        i = Int(be.valid_lo[1]) + tx - 1; j = Int(be.valid_lo[2]) + ty - 1; k = Int(be.valid_lo[3]) + tz - 1
        e_arr = @inbounds e_entries[fab_idx].arr
        @inbounds be.arr[i, j, k, 1] = half * (e_arr[i - di, j - dj, k - dk, 1] + e_arr[i, j, k, 1])
    end
end

@kernel function _semi_mlmg_rhs_kernel!(
        r_entries, @Const(u_entries), @Const(e_entries),
        @Const(max_nz::Int), @Const(bcomp::Int),
        @Const(active::NTuple{3, Bool}), @Const(inv_dx2::NTuple{3, FT}), @Const(dt::FT),
    ) where {FT <: AbstractFloat}
    tx, ty, zf = @index(Global, NTuple)
    fab_idx = (zf - 1) ÷ max_nz + 1
    tz = (zf - 1) % max_nz + 1
    re = @inbounds r_entries[fab_idx]
    if tx <= Int(re.valid_dims[1]) && ty <= Int(re.valid_dims[2]) && tz <= Int(re.valid_dims[3])
        i = Int(re.valid_lo[1]) + tx - 1; j = Int(re.valid_lo[2]) + ty - 1; k = Int(re.valid_lo[3]) + tz - 1

        u_arr = @inbounds u_entries[fab_idx].arr
        e_arr = @inbounds e_entries[fab_idx].arr
        ax1, ax2, ax3 = active
        half = FT(0.5)
        @inbounds begin
            ec = e_arr[i, j, k, 1]
            bc_v = u_arr[i, j, k, bcomp]
            divf = zero(FT)
            if ax1
                ep = half * (ec + e_arr[i + 1, j, k, 1]) * inv_dx2[1]
                em = half * (ec + e_arr[i - 1, j, k, 1]) * inv_dx2[1]
                divf += ep * (u_arr[i + 1, j, k, bcomp] - bc_v) - em * (bc_v - u_arr[i - 1, j, k, bcomp])
            end
            if ax2
                ep = half * (ec + e_arr[i, j + 1, k, 1]) * inv_dx2[2]
                em = half * (ec + e_arr[i, j - 1, k, 1]) * inv_dx2[2]
                divf += ep * (u_arr[i, j + 1, k, bcomp] - bc_v) - em * (bc_v - u_arr[i, j - 1, k, bcomp])
            end
            if ax3
                ep = half * (ec + e_arr[i, j, k + 1, 1]) * inv_dx2[3]
                em = half * (ec + e_arr[i, j, k - 1, 1]) * inv_dx2[3]
                divf += ep * (u_arr[i, j, k + 1, bcomp] - bc_v) - em * (bc_v - u_arr[i, j, k - 1, bcomp])
            end
            re.arr[i, j, k, 1] = dt * divf
        end
    end
end

@kernel function _semi_mlmg_ohmic_kernel!(
        u_entries, @Const(e_entries),
        @Const(max_nz::Int), @Const(ibx::Int), @Const(ip::Int),
        @Const(active::NTuple{3, Bool}), @Const(ix::FT), @Const(iy::FT), @Const(iz::FT),
        @Const(gm1_dt::FT),
    ) where {FT <: AbstractFloat}
    tx, ty, zf = @index(Global, NTuple)
    fab_idx = (zf - 1) ÷ max_nz + 1
    tz = (zf - 1) % max_nz + 1
    ue = @inbounds u_entries[fab_idx]
    if tx <= Int(ue.valid_dims[1]) && ty <= Int(ue.valid_dims[2]) && tz <= Int(ue.valid_dims[3])
        i = Int(ue.valid_lo[1]) + tx - 1; j = Int(ue.valid_lo[2]) + ty - 1; k = Int(ue.valid_lo[3]) + tz - 1

        u_arr = ue.arr
        e_arr = @inbounds e_entries[fab_idx].arr
        z0 = zero(FT)
        @inbounds begin
            dBz_dy = active[2] ? (u_arr[i, j + 1, k, ibx + 2] - u_arr[i, j - 1, k, ibx + 2]) * iy : z0
            dBy_dz = active[3] ? (u_arr[i, j, k + 1, ibx + 1] - u_arr[i, j, k - 1, ibx + 1]) * iz : z0
            dBx_dz = active[3] ? (u_arr[i, j, k + 1, ibx] - u_arr[i, j, k - 1, ibx]) * iz : z0
            dBz_dx = active[1] ? (u_arr[i + 1, j, k, ibx + 2] - u_arr[i - 1, j, k, ibx + 2]) * ix : z0
            dBy_dx = active[1] ? (u_arr[i + 1, j, k, ibx + 1] - u_arr[i - 1, j, k, ibx + 1]) * ix : z0
            dBx_dy = active[2] ? (u_arr[i, j + 1, k, ibx] - u_arr[i, j - 1, k, ibx]) * iy : z0
            jx = dBz_dy - dBy_dz; jy = dBx_dz - dBz_dx; jz = dBy_dx - dBx_dy
            j2 = jx * jx + jy * jy + jz * jz
            u_arr[i, j, k, ip] += gm1_dt * e_arr[i, j, k, 1] * j2
        end
    end
end

@kernel function _semi_mlmg_add_db_kernel!(
        u_entries, @Const(d_entries), @Const(max_nz::Int), @Const(ibx::Int),
    )
    tx, ty, zf = @index(Global, NTuple)
    fab_idx = (zf - 1) ÷ max_nz + 1
    tz = (zf - 1) % max_nz + 1
    ue = @inbounds u_entries[fab_idx]
    if tx <= Int(ue.valid_dims[1]) && ty <= Int(ue.valid_dims[2]) && tz <= Int(ue.valid_dims[3])
        i = Int(ue.valid_lo[1]) + tx - 1; j = Int(ue.valid_lo[2]) + ty - 1; k = Int(ue.valid_lo[3]) + tz - 1
        u_arr = ue.arr
        d_arr = @inbounds d_entries[fab_idx].arr
        @inbounds begin
            u_arr[i, j, k, ibx] += d_arr[i, j, k, 1]
            u_arr[i, j, k, ibx + 1] += d_arr[i, j, k, 2]
            u_arr[i, j, k, ibx + 2] += d_arr[i, j, k, 3]
        end
    end
end

function LF._gpu_semi_implicit_mlmg!(solver::LF.FluidSolver{Eq}, dt::Float64)::NamedTuple{(:iters, :converged), Tuple{Int, Bool}} where {Eq}
    cache = _get_gpu_cache(solver)
    grid = solver.grid
    nlev = LF.n_levels(grid)
    theta = solver.solver_cfg.semi_impl_coeff
    tol = _AMREX_FT === Float32 ? max(solver.solver_cfg.semi_tol, 1.0e-5) : solver.solver_cfg.semi_tol
    abstol = _AMREX_FT === Float32 ? 1.0e-6 : 1.0e-14
    max_iter = solver.solver_cfg.semi_max_iter
    active = grid.active_dirs
    ibx = LF.iBx(Eq)
    ip = LF.iP(Eq)
    gm1_dt = _AMREX_FT(solver.phys.gamma_m1 * dt)
    dt_ft = _AMREX_FT(dt)
    half_ft = _AMREX_FT(0.5)
    z0_ft = zero(_AMREX_FT)

    LF.fill_ghost_cells!(solver, solver.time)

    eta_mfs = AMReX.JlMultiFabAllocated[]
    beta_faces = NTuple{3, AMReX.JlMultiFabAllocated}[]
    sol_mfs = AMReX.JlMultiFabAllocated[]
    rhs_mfs = AMReX.JlMultiFabAllocated[]
    db_mfs = AMReX.JlMultiFabAllocated[]

    for lev in 0:(nlev - 1)
        u_desc = cache.u_new[lev + 1]
        eta_mf = LF.allocate_cell_mf(grid, lev, 1, 1; init_val = 0.0)
        _gpu_compute_cell_eta_level!(eta_mf, u_desc, grid, lev, solver.phys, cache.backend)
        push!(eta_mfs, eta_mf)
        e_desc = _get_desc(eta_mf)

        bfx = LF.allocate_face_mf(grid, lev, 1, 1, 0; init_val = 0.0)
        bfy = LF.allocate_face_mf(grid, lev, 2, 1, 0; init_val = 0.0)
        bfz = LF.allocate_face_mf(grid, lev, 3, 1, 0; init_val = 0.0)
        for (d, bmf, (di, dj, dk)) in ((1, bfx, (1, 0, 0)), (2, bfy, (0, 1, 0)), (3, bfz, (0, 0, 1)))
            active[d] || continue
            bd = _get_desc(bmf)
            bd.n_fabs == 0 && continue
            mx, my, mz = Int.(bd.max_valid_dims)
            (mx == 0 || my == 0 || mz == 0) && continue
            mzf = mz * bd.n_fabs
            _semi_face_beta_kernel!(cache.backend)(
                bd.entries, e_desc.entries, mz, di, dj, dk, half_ft;
                ndrange = (mx, my, mzf), workgroupsize = _choose_wg(mx, my, mzf; max_threads = 256),
            )
        end
        push!(beta_faces, (bfx, bfy, bfz))
        push!(sol_mfs, LF.allocate_cell_mf(grid, lev, 1, 1; init_val = 0.0))
        push!(rhs_mfs, LF.allocate_cell_mf(grid, lev, 1, 0; init_val = 0.0))
        push!(db_mfs, LF.allocate_cell_mf(grid, lev, 3, 0; init_val = 0.0))
    end

    bc = solver.bc_cfg
    p1, p2, p3 = grid.config.is_periodic
    lo_bc = (
        p1 ? AMReX.LOPeriodic : LF._bc_to_linop(bc.xlo),
        p2 ? AMReX.LOPeriodic : LF._bc_to_linop(bc.ylo),
        p3 ? AMReX.LOPeriodic : LF._bc_to_linop(bc.zlo),
    )
    hi_bc = (
        p1 ? AMReX.LOPeriodic : LF._bc_to_linop(bc.xhi),
        p2 ? AMReX.LOPeriodic : LF._bc_to_linop(bc.yhi),
        p3 ? AMReX.LOPeriodic : LF._bc_to_linop(bc.zhi),
    )

    op = AMReX.MLABecLaplacian(grid.amr; ncomp = 1)
    AMReX.set_domain_bc!(op, lo_bc, hi_bc)
    AMReX.set_scalars!(op, 1.0, theta * dt)
    for lev in 0:(nlev - 1)
        AMReX.set_a_coeffs!(op, lev, 1.0)
        AMReX.set_b_coeffs!(op, lev, beta_faces[lev + 1])
        AMReX.set_level_bc!(op, lev, nothing)
    end
    mlmg = AMReX.MLMG(op; verbose = 0, max_iter = max_iter)

    all_conv = true
    GC.@preserve op eta_mfs beta_faces sol_mfs rhs_mfs db_mfs begin
        for c in 0:2
            for lev in 0:(nlev - 1)
                l = lev + 1
                AMReX.set_val!(sol_mfs[l], 0.0)
                u_desc = cache.u_new[l]
                e_desc = _get_desc(eta_mfs[l])
                r_desc = _get_desc(rhs_mfs[l])
                r_desc.n_fabs == 0 && continue
                mx, my, mz = Int.(r_desc.max_valid_dims)
                (mx == 0 || my == 0 || mz == 0) && continue
                inv_dx = _AMREX_FT.(AMReX.inv_cell_size(grid, lev))
                inv_dx2 = (active[1] ? inv_dx[1]^2 : z0_ft, active[2] ? inv_dx[2]^2 : z0_ft, active[3] ? inv_dx[3]^2 : z0_ft)
                mzf = mz * r_desc.n_fabs
                _semi_mlmg_rhs_kernel!(cache.backend)(
                    r_desc.entries, u_desc.entries, e_desc.entries, mz, ibx + c, active, inv_dx2, dt_ft;
                    ndrange = (mx, my, mzf), workgroupsize = _choose_wg(mx, my, mzf; max_threads = 256),
                )
            end
            res_norm = AMReX.solve!(mlmg, sol_mfs, rhs_mfs; reltol = tol, abstol = abstol)
            all_conv &= isfinite(res_norm)
            for lev in 0:(nlev - 1)
                AMReX.copy_from!(db_mfs[lev + 1], sol_mfs[lev + 1], 0, c, 1, 0)
            end
        end

        for lev in 0:(nlev - 1)
            l = lev + 1
            u_desc = cache.u_new[l]
            u_desc.n_fabs == 0 && continue
            mx, my, mz = Int.(u_desc.max_valid_dims)
            (mx == 0 || my == 0 || mz == 0) && continue
            e_desc = _get_desc(eta_mfs[l])
            d_desc = _get_desc(db_mfs[l])
            inv_dx = _AMREX_FT.(AMReX.inv_cell_size(grid, lev))
            ix = active[1] ? half_ft * inv_dx[1] : z0_ft
            iy = active[2] ? half_ft * inv_dx[2] : z0_ft
            iz = active[3] ? half_ft * inv_dx[3] : z0_ft
            mzf = mz * u_desc.n_fabs
            _semi_mlmg_ohmic_kernel!(cache.backend)(
                u_desc.entries, e_desc.entries, mz, ibx, ip, active, ix, iy, iz, gm1_dt;
                ndrange = (mx, my, mzf), workgroupsize = _choose_wg(mx, my, mzf; max_threads = 256),
            )
            _semi_mlmg_add_db_kernel!(cache.backend)(
                u_desc.entries, d_desc.entries, mz, ibx;
                ndrange = (mx, my, mzf), workgroupsize = _choose_wg(mx, my, mzf; max_threads = 256),
            )
        end
        AMReX.sync_julia_stream!()
    end

    LF.average_down!(solver)
    return (iters = 3, converged = all_conv)
end

# ------------------------------------------------------------------------------
# 2. Matrix-Free GPU GMRES Semi-Implicit Resistivity
# ------------------------------------------------------------------------------

@kernel function _assign_true_leaf_dof_kernel!(
        dof_entries, @Const(cs_entries), d_cnt, @Const(max_nz::Int),
    )
    tx, ty, zf = @index(Global, NTuple)
    fab_idx = (zf - 1) ÷ max_nz + 1
    tz = (zf - 1) % max_nz + 1
    de = @inbounds dof_entries[fab_idx]
    if tx <= Int(de.valid_dims[1]) && ty <= Int(de.valid_dims[2]) && tz <= Int(de.valid_dims[3])
        i = Int(de.valid_lo[1]) + tx - 1; j = Int(de.valid_lo[2]) + ty - 1; k = Int(de.valid_lo[3]) + tz - 1
        if Bit.is_true_leaf(@inbounds cs_entries[fab_idx].arr[i, j, k, 1])
            cid = (Atomix.@atomic d_cnt[1] += Int32(1)) - Int32(1)
            @inbounds de.arr[i, j, k, 1] = cid
        end
    end
end

@kernel function _semi_gmres_rhs_diag_kernel!(
        rhs_data, inv_diag_data,
        @Const(u_entries), @Const(e_entries), @Const(dof_entries),
        @Const(max_nz::Int), @Const(ibx::Int), @Const(active::NTuple{3, Bool}),
        @Const(inv_dx2::NTuple{3, FT}), @Const(dt::FT), @Const(theta_dt::FT),
    ) where {FT <: AbstractFloat}
    tx, ty, zf = @index(Global, NTuple)
    fab_idx = (zf - 1) ÷ max_nz + 1
    tz = (zf - 1) % max_nz + 1
    de = @inbounds dof_entries[fab_idx]
    if tx <= Int(de.valid_dims[1]) && ty <= Int(de.valid_dims[2]) && tz <= Int(de.valid_dims[3])
        i = Int(de.valid_lo[1]) + tx - 1; j = Int(de.valid_lo[2]) + ty - 1; k = Int(de.valid_lo[3]) + tz - 1
        cid = Int(@inbounds de.arr[i, j, k, 1])
        if cid >= 0
            base = 3 * cid

            u_arr = @inbounds u_entries[fab_idx].arr
            e_arr = @inbounds e_entries[fab_idx].arr
            ax1, ax2, ax3 = active
            half = FT(0.5)
            z0 = zero(FT)
            @inbounds begin
                ec = e_arr[i, j, k, 1]
                ex_p = ax1 ? half * (ec + e_arr[i + 1, j, k, 1]) * inv_dx2[1] : z0
                ex_m = ax1 ? half * (ec + e_arr[i - 1, j, k, 1]) * inv_dx2[1] : z0
                ey_p = ax2 ? half * (ec + e_arr[i, j + 1, k, 1]) * inv_dx2[2] : z0
                ey_m = ax2 ? half * (ec + e_arr[i, j - 1, k, 1]) * inv_dx2[2] : z0
                ez_p = ax3 ? half * (ec + e_arr[i, j, k + 1, 1]) * inv_dx2[3] : z0
                ez_m = ax3 ? half * (ec + e_arr[i, j, k - 1, 1]) * inv_dx2[3] : z0
                d_inv = one(FT) / (one(FT) + theta_dt * (ex_p + ex_m + ey_p + ey_m + ez_p + ez_m))
                for c in 0:2
                    bc = u_arr[i, j, k, ibx + c]
                    divf = z0
                    ax1 && (divf += ex_p * (u_arr[i + 1, j, k, ibx + c] - bc) - ex_m * (bc - u_arr[i - 1, j, k, ibx + c]))
                    ax2 && (divf += ey_p * (u_arr[i, j + 1, k, ibx + c] - bc) - ey_m * (bc - u_arr[i, j - 1, k, ibx + c]))
                    ax3 && (divf += ez_p * (u_arr[i, j, k + 1, ibx + c] - bc) - ez_m * (bc - u_arr[i, j, k - 1, ibx + c]))
                    rhs_data[base + c + 1] = dt * divf
                    inv_diag_data[base + c + 1] = d_inv
                end
            end
        end
    end
end

@kernel function _semi_gmres_unpack_kernel!(
        d_entries, @Const(dof_entries), @Const(vdata), @Const(max_nz::Int),
    )
    tx, ty, zf = @index(Global, NTuple)
    fab_idx = (zf - 1) ÷ max_nz + 1
    tz = (zf - 1) % max_nz + 1
    de = @inbounds dof_entries[fab_idx]
    if tx <= Int(de.valid_dims[1]) && ty <= Int(de.valid_dims[2]) && tz <= Int(de.valid_dims[3])
        i = Int(de.valid_lo[1]) + tx - 1; j = Int(de.valid_lo[2]) + ty - 1; k = Int(de.valid_lo[3]) + tz - 1
        cid = Int(@inbounds de.arr[i, j, k, 1])
        if cid >= 0
            base = 3 * cid
            d_arr = @inbounds d_entries[fab_idx].arr
            @inbounds begin
                d_arr[i, j, k, 1] = vdata[base + 1]
                d_arr[i, j, k, 2] = vdata[base + 2]
                d_arr[i, j, k, 3] = vdata[base + 3]
            end
        end
    end
end

@kernel function _semi_gmres_matvec_kernel!(
        y_data, @Const(d_entries), @Const(e_entries), @Const(dof_entries),
        @Const(max_nz::Int), @Const(active::NTuple{3, Bool}),
        @Const(inv_dx2::NTuple{3, FT}), @Const(theta_dt::FT),
    ) where {FT <: AbstractFloat}
    tx, ty, zf = @index(Global, NTuple)
    fab_idx = (zf - 1) ÷ max_nz + 1
    tz = (zf - 1) % max_nz + 1
    de = @inbounds dof_entries[fab_idx]
    if tx <= Int(de.valid_dims[1]) && ty <= Int(de.valid_dims[2]) && tz <= Int(de.valid_dims[3])
        i = Int(de.valid_lo[1]) + tx - 1; j = Int(de.valid_lo[2]) + ty - 1; k = Int(de.valid_lo[3]) + tz - 1
        cid = Int(@inbounds de.arr[i, j, k, 1])
        if cid >= 0
            base = 3 * cid
            d_arr = @inbounds d_entries[fab_idx].arr
            e_arr = @inbounds e_entries[fab_idx].arr
            ax1, ax2, ax3 = active
            half = FT(0.5)
            z0 = zero(FT)
            @inbounds begin
                ec = e_arr[i, j, k, 1]
                ex_p = ax1 ? half * (ec + e_arr[i + 1, j, k, 1]) * inv_dx2[1] : z0
                ex_m = ax1 ? half * (ec + e_arr[i - 1, j, k, 1]) * inv_dx2[1] : z0
                ey_p = ax2 ? half * (ec + e_arr[i, j + 1, k, 1]) * inv_dx2[2] : z0
                ey_m = ax2 ? half * (ec + e_arr[i, j - 1, k, 1]) * inv_dx2[2] : z0
                ez_p = ax3 ? half * (ec + e_arr[i, j, k + 1, 1]) * inv_dx2[3] : z0
                ez_m = ax3 ? half * (ec + e_arr[i, j, k - 1, 1]) * inv_dx2[3] : z0
                for c in 1:3
                    vc = d_arr[i, j, k, c]
                    divf = z0
                    ax1 && (divf += ex_p * (d_arr[i + 1, j, k, c] - vc) - ex_m * (vc - d_arr[i - 1, j, k, c]))
                    ax2 && (divf += ey_p * (d_arr[i, j + 1, k, c] - vc) - ey_m * (vc - d_arr[i, j - 1, k, c]))
                    ax3 && (divf += ez_p * (d_arr[i, j, k + 1, c] - vc) - ez_m * (vc - d_arr[i, j, k - 1, c]))
                    y_data[base + c] = vc - theta_dt * divf
                end
            end
        end
    end
end

@kernel function _semi_gmres_ohmic_kernel!(
        u_entries, @Const(e_entries), @Const(dof_entries),
        @Const(max_nz::Int), @Const(ibx::Int), @Const(ip::Int),
        @Const(active::NTuple{3, Bool}), @Const(ix::FT), @Const(iy::FT), @Const(iz::FT),
        @Const(gm1_dt::FT),
    ) where {FT <: AbstractFloat}
    tx, ty, zf = @index(Global, NTuple)
    fab_idx = (zf - 1) ÷ max_nz + 1
    tz = (zf - 1) % max_nz + 1
    de = @inbounds dof_entries[fab_idx]
    if tx <= Int(de.valid_dims[1]) && ty <= Int(de.valid_dims[2]) && tz <= Int(de.valid_dims[3])
        i = Int(de.valid_lo[1]) + tx - 1; j = Int(de.valid_lo[2]) + ty - 1; k = Int(de.valid_lo[3]) + tz - 1
        cid = Int(@inbounds de.arr[i, j, k, 1])
        if cid >= 0
            u_arr = @inbounds u_entries[fab_idx].arr
            e_arr = @inbounds e_entries[fab_idx].arr
            z0 = zero(FT)
            @inbounds begin
                dBz_dy = active[2] ? (u_arr[i, j + 1, k, ibx + 2] - u_arr[i, j - 1, k, ibx + 2]) * iy : z0
                dBy_dz = active[3] ? (u_arr[i, j, k + 1, ibx + 1] - u_arr[i, j, k - 1, ibx + 1]) * iz : z0
                dBx_dz = active[3] ? (u_arr[i, j, k + 1, ibx] - u_arr[i, j, k - 1, ibx]) * iz : z0
                dBz_dx = active[1] ? (u_arr[i + 1, j, k, ibx + 2] - u_arr[i - 1, j, k, ibx + 2]) * ix : z0
                dBy_dx = active[1] ? (u_arr[i + 1, j, k, ibx + 1] - u_arr[i - 1, j, k, ibx + 1]) * ix : z0
                dBx_dy = active[2] ? (u_arr[i, j + 1, k, ibx] - u_arr[i, j - 1, k, ibx]) * iy : z0
                jx = dBz_dy - dBy_dz; jy = dBx_dz - dBz_dx; jz = dBy_dx - dBx_dy
                j2 = jx * jx + jy * jy + jz * jz
                u_arr[i, j, k, ip] += gm1_dt * e_arr[i, j, k, 1] * j2
            end
        end
    end
end

@kernel function _semi_gmres_add_db_kernel!(
        u_entries, @Const(dof_entries), @Const(sol_data),
        @Const(max_nz::Int), @Const(ibx::Int),
    )
    tx, ty, zf = @index(Global, NTuple)
    fab_idx = (zf - 1) ÷ max_nz + 1
    tz = (zf - 1) % max_nz + 1
    de = @inbounds dof_entries[fab_idx]
    if tx <= Int(de.valid_dims[1]) && ty <= Int(de.valid_dims[2]) && tz <= Int(de.valid_dims[3])
        i = Int(de.valid_lo[1]) + tx - 1; j = Int(de.valid_lo[2]) + ty - 1; k = Int(de.valid_lo[3]) + tz - 1
        cid = Int(@inbounds de.arr[i, j, k, 1])
        if cid >= 0
            base = 3 * cid
            u_arr = @inbounds u_entries[fab_idx].arr
            @inbounds begin
                u_arr[i, j, k, ibx] += sol_data[base + 1]
                u_arr[i, j, k, ibx + 1] += sol_data[base + 2]
                u_arr[i, j, k, ibx + 2] += sol_data[base + 3]
            end
        end
    end
end

function LF._gpu_semi_implicit_gmres!(solver::LF.FluidSolver{Eq}, dt::Float64)::NamedTuple{(:iters, :converged), Tuple{Int, Bool}} where {Eq}
    cache = _get_gpu_cache(solver)
    grid = solver.grid
    backend = cache.backend
    theta = solver.solver_cfg.semi_impl_coeff
    tol = _AMREX_FT === Float32 ? max(solver.solver_cfg.semi_tol, 1.0e-5) : solver.solver_cfg.semi_tol
    abstol = _AMREX_FT === Float32 ? 1.0e-6 : 1.0e-14
    max_iter = solver.solver_cfg.semi_max_iter
    active = grid.active_dirs
    ibx = LF.iBx(Eq)
    ip = LF.iP(Eq)
    theta_dt = _AMREX_FT(theta * dt)
    dt_ft = _AMREX_FT(dt)
    gm1_dt = _AMREX_FT(solver.phys.gamma_m1 * dt)
    half_ft = _AMREX_FT(0.5)
    z0_ft = zero(_AMREX_FT)

    total_iters = 0
    all_conv = true

    for lev in 0:(LF.n_levels(grid) - 1)
        l = lev + 1
        u_desc = cache.u_new[l]
        cs_desc = cache.cs[l]
        geom = AMReX.geometry(grid, lev)
        inv_dx = _AMREX_FT.(AMReX.inv_cell_size(grid, lev))
        inv_dx2 = (active[1] ? inv_dx[1]^2 : z0_ft, active[2] ? inv_dx[2]^2 : z0_ft, active[3] ? inv_dx[3]^2 : z0_ft)

        dof_mf = LF.allocate_cell_imf(grid, lev, 1, 0; init_val = Int32(-1))
        lev_iters, lev_conv = GC.@preserve dof_mf begin
            dof_desc = _get_desc(dof_mf)
            d_cnt = cache.d_nbad
            fill!(d_cnt, Int32(0))
            n_cells = 0
            if dof_desc.n_fabs > 0
                mx, my, mz = Int.(dof_desc.max_valid_dims)
                if mx > 0 && my > 0 && mz > 0
                    mzf = mz * dof_desc.n_fabs
                    _assign_true_leaf_dof_kernel!(backend)(
                        dof_desc.entries, cs_desc.entries, d_cnt, mz;
                        ndrange = (mx, my, mzf), workgroupsize = _choose_wg(mx, my, mzf; max_threads = 256),
                    )
                    AMReX.sync_julia_stream!()
                    n_cells = Int(Array(d_cnt)[1])
                end
            end

            n_cells_global = Int64(AMReX.parallel_reduce_sum_long(Int64(n_cells)))
            if n_cells_global == 0
                (0, true)
            else
                n_dof = 3 * n_cells
                mx, my, mz = Int.(dof_desc.max_valid_dims)
                mzf = mz * dof_desc.n_fabs
                wg = _choose_wg(mx, my, mzf; max_threads = 256)

                LF.with_scratch_mf!(solver.scratch_pool, grid, lev, 1, 1; init_val = 0.0) do eta_mf
                    LF.fill_ghost_cells_level!(solver, lev, solver.time)
                    _gpu_compute_cell_eta_level!(eta_mf, u_desc, grid, lev, solver.phys, backend)
                    e_desc = _get_desc(eta_mf)

                    LF.with_scratch_mf!(solver.scratch_pool, grid, lev, 3, 1; init_val = 0.0) do db_mf
                        d_desc = _get_desc(db_mf)
                        d_rhs = KA.zeros(backend, Float64, n_dof)
                        d_inv_diag = KA.zeros(backend, Float64, n_dof)
                        rhs = AMReX.GenericMPIDistVector(d_rhs)

                        if n_cells > 0
                            _semi_gmres_rhs_diag_kernel!(backend)(
                                d_rhs, d_inv_diag, u_desc.entries, e_desc.entries, dof_desc.entries,
                                mz, ibx, active, inv_dx2, dt_ft, theta_dt;
                                ndrange = (mx, my, mzf), workgroupsize = wg,
                            )
                        end

                        function matvec!(y::AbstractVector{Float64}, x::AbstractVector{Float64})
                            AMReX.set_val!(db_mf, 0.0)
                            xdata = _gvec_data(x)
                            ydata = _gvec_data(y)
                            if n_cells > 0
                                _semi_gmres_unpack_kernel!(backend)(
                                    d_desc.entries, dof_desc.entries, xdata, mz;
                                    ndrange = (mx, my, mzf), workgroupsize = wg,
                                )
                            end
                            AMReX.fill_boundary!(db_mf, geom)
                            if n_cells > 0
                                _semi_gmres_matvec_kernel!(backend)(
                                    ydata, d_desc.entries, e_desc.entries, dof_desc.entries,
                                    mz, active, inv_dx2, theta_dt;
                                    ndrange = (mx, my, mzf), workgroupsize = wg,
                                )
                            end
                            return y
                        end

                        M_op = LinearOperator(
                            Float64, n_dof, n_dof, true, true,
                            (y, x) -> begin
                                ydata = _gvec_data(y)
                                xdata = _gvec_data(x)
                                @. ydata = d_inv_diag * xdata
                                return y
                            end,
                        )
                        A_op = LinearOperator(Float64, n_dof, n_dof, true, true, matvec!)

                        sol, stats = Krylov.gmres(A_op, rhs; M = M_op, rtol = tol, atol = abstol, itmax = max_iter)
                        sol_data = _gvec_data(sol)

                        if n_cells > 0
                            ix = active[1] ? half_ft * inv_dx[1] : z0_ft
                            iy = active[2] ? half_ft * inv_dx[2] : z0_ft
                            iz = active[3] ? half_ft * inv_dx[3] : z0_ft
                            _semi_gmres_ohmic_kernel!(backend)(
                                u_desc.entries, e_desc.entries, dof_desc.entries,
                                mz, ibx, ip, active, ix, iy, iz, gm1_dt;
                                ndrange = (mx, my, mzf), workgroupsize = wg,
                            )
                            _semi_gmres_add_db_kernel!(backend)(
                                u_desc.entries, dof_desc.entries, sol_data, mz, ibx;
                                ndrange = (mx, my, mzf), workgroupsize = wg,
                            )
                            AMReX.sync_julia_stream!()
                        end
                        return (stats.niter, stats.solved)
                    end
                end
            end
        end
        total_iters += lev_iters
        all_conv &= lev_conv
    end

    LF.average_down!(solver)
    return (iters = total_iters, converged = all_conv)
end

# ------------------------------------------------------------------------------
# 3. Implicit / Part-Implicit Newton-Krylov (BDF1/BDF2 + GPU Block-Jacobi)
# ------------------------------------------------------------------------------

@kernel function _build_part_mask_kernel!(
        m_entries,
        @Const(u_entries),
        @Const(cs_entries),
        @Const(b0_entries),
        d_counts, # [n_impl, n_total]
        @Const(max_nz::Int),
        @Const(plo::NTuple{3, FT}),
        @Const(dx::NTuple{3, FT}),
        @Const(inv_dx::NTuple{3, FT}),
        @Const(active::NTuple{3, Bool}),
        @Const(dt::FT),
        @Const(cfl_lim::FT),
        @Const(use_part::Bool),
        phys,
        imp_fn,
        ::Val{NV},
    ) where {FT <: AbstractFloat, NV}
    tx, ty, zf = @index(Global, NTuple)
    fab_idx = (zf - 1) ÷ max_nz + 1
    tz = (zf - 1) % max_nz + 1
    me = @inbounds m_entries[fab_idx]
    if tx <= Int(me.valid_dims[1]) && ty <= Int(me.valid_dims[2]) && tz <= Int(me.valid_dims[3])
        i = Int(me.valid_lo[1]) + tx - 1; j = Int(me.valid_lo[2]) + ty - 1; k = Int(me.valid_lo[3]) + tz - 1

        if Bit.is_true_leaf(@inbounds cs_entries[fab_idx].arr[i, j, k, 1])
            Atomix.@atomic d_counts[2] += Int32(1)
            is_imp = if !use_part
                true
            elseif imp_fn !== nothing
                xc, yc, zc = LF.cell_center(plo, dx, i, j, k)
                Bool(imp_fn(xc, yc, zc))
            else
                uc = @inbounds LF._load_svec(u_entries[fab_idx].arr, i, j, k, Val(NV))
                phys_cell = if b0_entries !== nothing
                    b0_arr = @inbounds b0_entries[fab_idx].arr
                    _with_b0_field(phys, _PreTabB0(@inbounds (b0_arr[i, j, k, 1], b0_arr[i, j, k, 2], b0_arr[i, j, k, 3])))
                else
                    phys
                end
                LF._cell_wave_rate(phys_cell, uc, plo, dx, inv_dx, active, i, j, k) * dt > cfl_lim
            end
            if is_imp
                @inbounds me.arr[i, j, k, 1] = Int32(1)
                Atomix.@atomic d_counts[1] += Int32(1)
            end
        end
    end
end

function _gpu_build_part_implicit_masks(solver::LF.FluidSolver{Eq}, dt::Float64, backend) where {Eq}
    cache = _get_gpu_cache(solver)
    grid = solver.grid
    nlev = LF.n_levels(grid)
    nv = LF.nvar(Eq)
    active = grid.active_dirs
    cfl_lim = _AMREX_FT(solver.solver_cfg.cfl)
    dt_ft = _AMREX_FT(dt)
    imp_fn = solver.solver_cfg.implicit_fn
    use_part = solver.solver_cfg.use_part_implicit
    phys = solver.phys
    tab_b0 = _needs_tabulated_b0(phys)

    mask_mfs = Vector{AMReX.JliMultiFabAllocated}(undef, nlev)
    d_counts = KA.zeros(backend, Int32, 2)
    fill!(d_counts, Int32(0))

    host_imp_fn = use_part && imp_fn !== nothing && !isbitstype(typeof(imp_fn))

    for lev in 0:(nlev - 1)
        l = lev + 1
        m_mf = LF.allocate_cell_imf(grid, lev, 1, 0; init_val = Int32(0))
        mask_mfs[l] = m_mf
        plo = AMReX.prob_lo(grid, lev)
        dx = AMReX.cell_size(grid, lev)
        inv_dx = AMReX.inv_cell_size(grid, lev)
        u_desc = cache.u_new[l]
        cs_desc = cache.cs[l]

        if host_imp_fn
            AMReX.sync_julia_stream!()
            hm = AMReX.pinned_imultifab(m_mf)
            hcs = AMReX.pinned_imultifab(grid.cell_status[l])
            AMReX.copy_mf_to_host!(hcs, grid.cell_status[l]; nghost = Int32(0))
            n_imp_h = Int32(0); n_tot_h = Int32(0)
            AMReX.each_fab(hm; tiling = false) do mfi, vbx, marr
                cs_arr = AMReX.iarray4(hcs, mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                @inbounds for k in rz, j in ry, i in rx
                    Bit.is_true_leaf(cs_arr[i, j, k, 1]) || continue
                    n_tot_h += Int32(1)
                    xc, yc, zc = LF.cell_center(plo, dx, i, j, k)
                    if Bool(imp_fn(xc, yc, zc))
                        marr[i, j, k, 1] = Int32(1)
                        n_imp_h += Int32(1)
                    else
                        marr[i, j, k, 1] = Int32(0)
                    end
                end
            end
            AMReX.copy_mf_to_device!(m_mf, hm; nghost = Int32(0))
            d_counts .+= Adapt.adapt(backend, Int32[n_imp_h, n_tot_h])
        else
            m_desc = _get_desc(m_mf)
            m_desc.n_fabs == 0 && continue
            mx, my, mz = Int.(m_desc.max_valid_dims)
            (mx == 0 || my == 0 || mz == 0) && continue
            b0_entries = tab_b0 ? cache.b0_cell_descs[l].entries : nothing
            mzf = mz * m_desc.n_fabs
            _build_part_mask_kernel!(backend)(
                m_desc.entries, u_desc.entries, cs_desc.entries, b0_entries, d_counts,
                mz, _AMREX_FT.(plo), _AMREX_FT.(dx), _AMREX_FT.(inv_dx), active,
                dt_ft, cfl_lim, use_part, cache.phys_dev, imp_fn, Val(nv);
                ndrange = (mx, my, mzf), workgroupsize = _choose_wg(mx, my, mzf; max_threads = 256),
            )
        end
    end

    AMReX.sync_julia_stream!()
    hc = Array(d_counts)
    n_impl_global = Int(AMReX.parallel_reduce_sum_long(Int64(hc[1])))
    n_total_global = Int(AMReX.parallel_reduce_sum_long(Int64(hc[2])))
    return mask_mfs, n_impl_global, n_total_global
end

@kernel function _update_unmasked_cells_kernel!(
        @Const(u0_entries), u_entries, @Const(cs_entries), @Const(m_entries),
        @Const(fx_entries), @Const(fy_entries), @Const(fz_entries), @Const(b0_entries),
        @Const(max_nz::Int), @Const(plo::NTuple{3, FT}), @Const(dx::NTuple{3, FT}), @Const(inv_dx::NTuple{3, FT}),
        @Const(dt_stage::FT), @Const(cfl::FT), @Const(stage::LF.StageInfo), phys,
        @Const(active::NTuple{3, Bool}), ::Val{NV}, ::Val{NF}, ::Val{NFC},
    ) where {FT <: AbstractFloat, NV, NF, NFC}
    tx, ty, zf = @index(Global, NTuple)
    fab_idx = (zf - 1) ÷ max_nz + 1
    tz = (zf - 1) % max_nz + 1
    ue = @inbounds u_entries[fab_idx]
    if tx <= Int(ue.valid_dims[1]) && ty <= Int(ue.valid_dims[2]) && tz <= Int(ue.valid_dims[3])
        i = Int(ue.valid_lo[1]) + tx - 1; j = Int(ue.valid_lo[2]) + ty - 1; k = Int(ue.valid_lo[3]) + tz - 1

        if Bit.is_true_leaf(@inbounds cs_entries[fab_idx].arr[i, j, k, 1]) && @inbounds(m_entries[fab_idx].arr[i, j, k, 1]) == Int32(0)
            ax1, ax2, ax3 = active
            z0 = zero(FT)
            ix = ax1 ? inv_dx[1] : z0
            iy = ax2 ? inv_dx[2] : z0
            iz = ax3 ? inv_dx[3] : z0
            u_arr = ue.arr
            u0_arr = @inbounds u0_entries[fab_idx].arr
            fx_arr = @inbounds fx_entries[fab_idx].arr
            fy_arr = @inbounds fy_entries[fab_idx].arr
            fz_arr = @inbounds fz_entries[fab_idx].arr

            u0 = @inbounds LF._load_svec(u0_arr, i, j, k, Val(NV))
            uc = @inbounds LF._load_svec(u_arr, i, j, k, Val(NV))
            z_face = zero(SVector{NFC, FT})
            fx_lo = ax1 ? @inbounds(LF._load_svec(fx_arr, i, j, k, Val(NFC))) : z_face
            fx_hi = ax1 ? @inbounds(LF._load_svec(fx_arr, i + 1, j, k, Val(NFC))) : z_face
            fy_lo = ax2 ? @inbounds(LF._load_svec(fy_arr, i, j, k, Val(NFC))) : z_face
            fy_hi = ax2 ? @inbounds(LF._load_svec(fy_arr, i, j + 1, k, Val(NFC))) : z_face
            fz_lo = ax3 ? @inbounds(LF._load_svec(fz_arr, i, j, k, Val(NFC))) : z_face
            fz_hi = ax3 ? @inbounds(LF._load_svec(fz_arr, i, j, k + 1, Val(NFC))) : z_face

            R = SVector{NF, FT}(
                ntuple(
                    n -> -(@inbounds(fx_hi[n]) - @inbounds(fx_lo[n])) * ix -
                        (@inbounds(fy_hi[n]) - @inbounds(fy_lo[n])) * iy -
                        (@inbounds(fz_hi[n]) - @inbounds(fz_lo[n])) * iz,
                    Val(NF),
                )
            )
            dt_cell = dt_stage
            if !stage.is_time_accurate
                icm = LF.icmax(phys)
                inv_dt_loc = z0
                ax1 && (inv_dt_loc += max(@inbounds(fx_lo[icm]), @inbounds(fx_hi[icm])) * ix)
                ax2 && (inv_dt_loc += max(@inbounds(fy_lo[icm]), @inbounds(fy_hi[icm])) * iy)
                ax3 && (inv_dt_loc += max(@inbounds(fz_lo[icm]), @inbounds(fz_hi[icm])) * iz)
                dt_cell = inv_dt_loc > z0 ? (cfl / inv_dt_loc) : dt_stage
                if stage.is_half_step && stage.n_stage == 2 && stage.i_stage == 1
                    dt_cell *= FT(0.5)
                end
            end
            phys_cell = if b0_entries !== nothing
                b0_arr = @inbounds b0_entries[fab_idx].arr
                _with_b0_field(phys, _PreTabB0(@inbounds (b0_arr[i, j, k, 1], b0_arr[i, j, k, 2], b0_arr[i, j, k, 3])))
            else
                phys
            end
            xyz = LF.cell_center(plo, dx, i, j, k)
            u_new, _ = LF.update_cell(
                phys_cell, u0, uc, R,
                (fx_lo, fy_lo, fz_lo), (fx_hi, fy_hi, fz_hi),
                (ix, iy, iz), xyz, dt_cell, stage,
            )
            @inbounds for n in 1:NV
                u_arr[i, j, k, n] = u_new[n]
            end
        end
    end
end

function _gpu_explicit_step_unmasked!(
        solver::LF.FluidSolver{Eq}, mask_mfs::Vector{AMReX.JliMultiFabAllocated}, dt::Float64,
    ) where {Eq}
    cache = _get_gpu_cache(solver)
    nlev = LF.n_levels(solver.grid)
    nv = LF.nvar(Eq)
    nf = LF.nflux(Eq)
    nfc = LF.nface_comp(solver.phys)
    n_stage = solver.solver_cfg.n_stage
    is_half = solver.solver_cfg.is_half_step
    is_ta = solver.solver_cfg.is_time_accurate
    phys = solver.phys
    tab_b0 = _needs_tabulated_b0(phys)
    active = solver.grid.active_dirs
    cfl = _AMREX_FT(solver.solver_cfg.cfl)

    for lev in 0:(nlev - 1)
        AMReX.copy_from!(solver.state_old[lev + 1], solver.state_new[lev + 1], 0, 0, nv, 0)
    end

    for i_stage in 1:n_stage
        stage = LF.StageInfo(i_stage, n_stage, is_half, is_ta)
        t_stage = solver.time
        if is_half && n_stage == 2 && i_stage == 2
            t_stage = solver.time + 0.5 * dt
        elseif !is_half && i_stage == 2
            t_stage = solver.time + dt
        elseif !is_half && n_stage == 3 && i_stage == 3
            t_stage = solver.time + 0.5 * dt
        end
        dt_stage = _AMREX_FT((is_half && n_stage == 2 && i_stage == 1) ? (0.5 * dt) : dt)

        LF.fill_ghost_cells!(solver, t_stage)
        LF.compute_fluxes!(solver)
        LF.replace_coarse_fluxes!(solver)

        for lev in 0:(nlev - 1)
            l = lev + 1
            u_desc = cache.u_new[l]
            u_desc.n_fabs == 0 && continue
            mx, my, mz = Int.(u_desc.max_valid_dims)
            (mx == 0 || my == 0 || mz == 0) && continue
            u0_desc = cache.u_old[l]
            cs_desc = cache.cs[l]
            m_desc = _get_desc(mask_mfs[l])
            fx_d, fy_d, fz_d = cache.fluxes[l]
            b0_entries = tab_b0 ? cache.b0_cell_descs[l].entries : nothing
            plo = _AMREX_FT.(AMReX.prob_lo(solver.grid, lev))
            dx = _AMREX_FT.(AMReX.cell_size(solver.grid, lev))
            inv_dx = _AMREX_FT.(AMReX.inv_cell_size(solver.grid, lev))
            mzf = mz * u_desc.n_fabs
            _update_unmasked_cells_kernel!(cache.backend)(
                u0_desc.entries, u_desc.entries, cs_desc.entries, m_desc.entries,
                fx_d.entries, fy_d.entries, fz_d.entries, b0_entries,
                mz, plo, dx, inv_dx, dt_stage, cfl, stage, cache.phys_dev, active,
                Val(nv), Val(nf), Val(nfc);
                ndrange = (mx, my, mzf), workgroupsize = _choose_wg(mx, my, mzf; max_threads = 128),
            )
        end
        LF.average_down!(solver)
    end
    return nothing
end

@kernel function _assign_masked_dof_kernel!(
        dof_entries, @Const(cs_entries), @Const(m_entries), d_cnt, @Const(max_nz::Int),
    )
    tx, ty, zf = @index(Global, NTuple)
    fab_idx = (zf - 1) ÷ max_nz + 1
    tz = (zf - 1) % max_nz + 1
    de = @inbounds dof_entries[fab_idx]
    if tx <= Int(de.valid_dims[1]) && ty <= Int(de.valid_dims[2]) && tz <= Int(de.valid_dims[3])
        i = Int(de.valid_lo[1]) + tx - 1; j = Int(de.valid_lo[2]) + ty - 1; k = Int(de.valid_lo[3]) + tz - 1
        if Bit.is_true_leaf(@inbounds cs_entries[fab_idx].arr[i, j, k, 1]) && @inbounds(m_entries[fab_idx].arr[i, j, k, 1]) != Int32(0)
            cid = (Atomix.@atomic d_cnt[1] += Int32(1)) - Int32(1)
            @inbounds de.arr[i, j, k, 1] = cid
        end
    end
end

@kernel function _pack_state_dof_kernel!(
        vdata, @Const(u_entries), @Const(dof_entries), @Const(max_nz::Int), ::Val{NV},
    ) where {NV}
    tx, ty, zf = @index(Global, NTuple)
    fab_idx = (zf - 1) ÷ max_nz + 1
    tz = (zf - 1) % max_nz + 1
    de = @inbounds dof_entries[fab_idx]
    if tx <= Int(de.valid_dims[1]) && ty <= Int(de.valid_dims[2]) && tz <= Int(de.valid_dims[3])
        i = Int(de.valid_lo[1]) + tx - 1; j = Int(de.valid_lo[2]) + ty - 1; k = Int(de.valid_lo[3]) + tz - 1
        cid = Int(@inbounds de.arr[i, j, k, 1])
        if cid >= 0
            base = cid * NV
            u_arr = @inbounds u_entries[fab_idx].arr
            @inbounds for n in 1:NV
                vdata[base + n] = u_arr[i, j, k, n]
            end
        end
    end
end

@kernel function _unpack_state_dof_kernel!(
        u_entries, @Const(dof_entries), @Const(vdata), @Const(max_nz::Int), ::Val{NV},
    ) where {NV}
    tx, ty, zf = @index(Global, NTuple)
    fab_idx = (zf - 1) ÷ max_nz + 1
    tz = (zf - 1) % max_nz + 1
    de = @inbounds dof_entries[fab_idx]
    if tx <= Int(de.valid_dims[1]) && ty <= Int(de.valid_dims[2]) && tz <= Int(de.valid_dims[3])
        i = Int(de.valid_lo[1]) + tx - 1; j = Int(de.valid_lo[2]) + ty - 1; k = Int(de.valid_lo[3]) + tz - 1
        cid = Int(@inbounds de.arr[i, j, k, 1])
        if cid >= 0
            base = cid * NV
            u_arr = @inbounds u_entries[fab_idx].arr
            @inbounds for n in 1:NV
                u_arr[i, j, k, n] = vdata[base + n]
            end
        end
    end
end

# GPU cell-diagonal Block-Jacobi preconditioner: computes exact 1st-order Rusanov
# cell-diagonal block I - eff_dt * dR_i/dU_i per masked cell and inverts in-place
# via partial-pivoted Gauss-Jordan elimination (1 cell = 1 GPU thread).
@inline function _accum_face_jac_col!(
        invD, cid1::Int,
        phys, uL::SVector{NV, FT}, uR::SVector{NV, FT},
        ::Val{Dir}, b0::NTuple{3, FT}, sc::FT,
        perturb_left::Bool, ::Val{Eq}, ::Val{NV},
    ) where {FT <: AbstractFloat, Dir, Eq, NV}
    wL = LF.cons_to_prim(phys, uL)
    wR = LF.cons_to_prim(phys, uR)
    f0 = LF.face_flux(phys, LF.RusanovFlux(), wL, wR, Val(Dir), b0)
    is_mhd_cons = (phys isa LF.MhdPhysics) && !phys.use_non_conservative && (LF.iEnergy(Eq) != LF.iP(Eq))
    sgn = perturb_left ? sc : -sc
    eps_rel = FT === Float64 ? 1.0e-6 : FT(5.0e-4)
    half = FT(0.5)

    return @inbounds for col in 1:NV
        if perturb_left
            eps_v = eps_rel * max(one(FT), abs(uL[col]))
            uLp = Base.setindex(uL, uL[col] + eps_v, col)
            wLp = LF.cons_to_prim(phys, uLp)
            fp = LF.face_flux(phys, LF.RusanovFlux(), wLp, wR, Val(Dir), b0)
        else
            eps_v = eps_rel * max(one(FT), abs(uR[col]))
            uRp = Base.setindex(uR, uR[col] + eps_v, col)
            wRp = LF.cons_to_prim(phys, uRp)
            fp = LF.face_flux(phys, LF.RusanovFlux(), wL, wRp, Val(Dir), b0)
        end
        inv_e = one(FT) / eps_v

        if is_mhd_cons
            ip = LF.iP(Eq); ien = LF.iEnergy(Eq); gm1 = phys.gamma_m1
            ir = LF.iRho(Eq); imx = LF.iRhoUx(Eq); imy = LF.iRhoUy(Eq); imz = LF.iRhoUz(Eq)
            ibx = LF.iBx(Eq); iby = LF.iBy(Eq); ibz = LF.iBz(Eq)
            wRef = perturb_left ? wL : wR
            uRef = perturb_left ? uL : uR
            vx = wRef[imx]; vy = wRef[imy]; vz = wRef[imz]
            v2 = vx * vx + vy * vy + vz * vz
            d_ir = (fp[ir] - f0[ir]) * inv_e
            d_imx = (fp[imx] - f0[imx]) * inv_e
            d_imy = (fp[imy] - f0[imy]) * inv_e
            d_imz = (fp[imz] - f0[imz]) * inv_e
            d_ibx = (fp[ibx] - f0[ibx]) * inv_e
            d_iby = (fp[iby] - f0[iby]) * inv_e
            d_ibz = (fp[ibz] - f0[ibz]) * inv_e
            d_ien = (fp[ien] - f0[ien]) * inv_e
            for row in 1:NV
                jrc = row == ip ? gm1 * (
                        d_ien - vx * d_imx - vy * d_imy - vz * d_imz +
                        half * v2 * d_ir -
                        uRef[ibx] * d_ibx - uRef[iby] * d_iby - uRef[ibz] * d_ibz
                    ) : (fp[row] - f0[row]) * inv_e
                invD[row, col, cid1] += Float64(sgn * jrc)
            end
        else
            for row in 1:NV
                jrc = (fp[row] - f0[row]) * inv_e
                invD[row, col, cid1] += Float64(sgn * jrc)
            end
        end
    end
end

@kernel function _build_block_jacobi_kernel!(
        invD,
        @Const(u_entries),
        @Const(dof_entries),
        @Const(b0_entries),
        @Const(max_nz::Int),
        @Const(plo::NTuple{3, FT}),
        @Const(dx::NTuple{3, FT}),
        @Const(inv_dx::NTuple{3, FT}),
        @Const(active::NTuple{3, Bool}),
        @Const(eff_dt::FT),
        phys,
        ::Val{Eq},
        ::Val{NV},
    ) where {FT <: AbstractFloat, Eq, NV}
    tx, ty, zf = @index(Global, NTuple)
    fab_idx = (zf - 1) ÷ max_nz + 1
    tz = (zf - 1) % max_nz + 1
    de = @inbounds dof_entries[fab_idx]
    if tx <= Int(de.valid_dims[1]) && ty <= Int(de.valid_dims[2]) && tz <= Int(de.valid_dims[3])
        i = Int(de.valid_lo[1]) + tx - 1; j = Int(de.valid_lo[2]) + ty - 1; k = Int(de.valid_lo[3]) + tz - 1

        cid0 = Int(@inbounds de.arr[i, j, k, 1])
        if cid0 >= 0
            cid1 = cid0 + 1

            @inbounds for c in 1:NV, r in 1:NV
                invD[r, c, cid1] = (r == c) ? 1.0 : 0.0
            end

            u_arr = @inbounds u_entries[fab_idx].arr
            uC = @inbounds LF._load_svec(u_arr, i, j, k, Val(NV))
            xc, yc, zc = LF.cell_center(plo, dx, i, j, k)
            has_b = LF.has_b0(phys)
            half = FT(0.5)
            z0 = zero(FT)
            zb0 = (z0, z0, z0)

            if active[1]
                sc = eff_dt * inv_dx[1]
                uP = @inbounds LF._load_svec(u_arr, i + 1, j, k, Val(NV))
                b0p = b0_entries !== nothing ? @inbounds((b0_entries[1][fab_idx].arr[i + 1, j, k, 1], b0_entries[1][fab_idx].arr[i + 1, j, k, 2], b0_entries[1][fab_idx].arr[i + 1, j, k, 3])) : (has_b ? LF.eval_b0(phys, xc + half * dx[1], yc, zc) : zb0)
                _accum_face_jac_col!(invD, cid1, phys, uC, uP, Val(1), b0p, sc, true, Val(Eq), Val(NV))

                uM = @inbounds LF._load_svec(u_arr, i - 1, j, k, Val(NV))
                b0m = b0_entries !== nothing ? @inbounds((b0_entries[1][fab_idx].arr[i, j, k, 1], b0_entries[1][fab_idx].arr[i, j, k, 2], b0_entries[1][fab_idx].arr[i, j, k, 3])) : (has_b ? LF.eval_b0(phys, xc - half * dx[1], yc, zc) : zb0)
                _accum_face_jac_col!(invD, cid1, phys, uM, uC, Val(1), b0m, sc, false, Val(Eq), Val(NV))
            end
            if active[2]
                sc = eff_dt * inv_dx[2]
                uP = @inbounds LF._load_svec(u_arr, i, j + 1, k, Val(NV))
                b0p = b0_entries !== nothing ? @inbounds((b0_entries[2][fab_idx].arr[i, j + 1, k, 1], b0_entries[2][fab_idx].arr[i, j + 1, k, 2], b0_entries[2][fab_idx].arr[i, j + 1, k, 3])) : (has_b ? LF.eval_b0(phys, xc, yc + half * dx[2], zc) : zb0)
                _accum_face_jac_col!(invD, cid1, phys, uC, uP, Val(2), b0p, sc, true, Val(Eq), Val(NV))

                uM = @inbounds LF._load_svec(u_arr, i, j - 1, k, Val(NV))
                b0m = b0_entries !== nothing ? @inbounds((b0_entries[2][fab_idx].arr[i, j, k, 1], b0_entries[2][fab_idx].arr[i, j, k, 2], b0_entries[2][fab_idx].arr[i, j, k, 3])) : (has_b ? LF.eval_b0(phys, xc, yc - half * dx[2], zc) : zb0)
                _accum_face_jac_col!(invD, cid1, phys, uM, uC, Val(2), b0m, sc, false, Val(Eq), Val(NV))
            end
            if active[3]
                sc = eff_dt * inv_dx[3]
                uP = @inbounds LF._load_svec(u_arr, i, j, k + 1, Val(NV))
                b0p = b0_entries !== nothing ? @inbounds((b0_entries[3][fab_idx].arr[i, j, k + 1, 1], b0_entries[3][fab_idx].arr[i, j, k + 1, 2], b0_entries[3][fab_idx].arr[i, j, k + 1, 3])) : (has_b ? LF.eval_b0(phys, xc, yc, zc + half * dx[3]) : zb0)
                _accum_face_jac_col!(invD, cid1, phys, uC, uP, Val(3), b0p, sc, true, Val(Eq), Val(NV))

                uM = @inbounds LF._load_svec(u_arr, i, j, k - 1, Val(NV))
                b0m = b0_entries !== nothing ? @inbounds((b0_entries[3][fab_idx].arr[i, j, k, 1], b0_entries[3][fab_idx].arr[i, j, k, 2], b0_entries[3][fab_idx].arr[i, j, k, 3])) : (has_b ? LF.eval_b0(phys, xc, yc, zc - half * dx[3]) : zb0)
                _accum_face_jac_col!(invD, cid1, phys, uM, uC, Val(3), b0m, sc, false, Val(Eq), Val(NV))
            end

            # In-place Gauss-Jordan inversion with partial pivoting
            ipiv = MVector{NV, Int}(undef)
            @inbounds for kcol in 1:NV
                piv = kcol
                maxv = abs(invD[kcol, kcol, cid1])
                for r in (kcol + 1):NV
                    av = abs(invD[r, kcol, cid1])
                    if av > maxv
                        maxv = av
                        piv = r
                    end
                end
                ipiv[kcol] = piv
                if piv != kcol
                    for c in 1:NV
                        tmp = invD[kcol, c, cid1]
                        invD[kcol, c, cid1] = invD[piv, c, cid1]
                        invD[piv, c, cid1] = tmp
                    end
                end
                diag_v = invD[kcol, kcol, cid1]
                abs(diag_v) < 1.0e-14 && (diag_v = diag_v >= 0.0 ? 1.0e-14 : -1.0e-14)
                inv_akk = 1.0 / diag_v
                invD[kcol, kcol, cid1] = 1.0
                for c in 1:NV
                    invD[kcol, c, cid1] *= inv_akk
                end
                for r in 1:NV
                    r == kcol && continue
                    f = invD[r, kcol, cid1]
                    invD[r, kcol, cid1] = 0.0
                    for c in 1:NV
                        invD[r, c, cid1] -= f * invD[kcol, c, cid1]
                    end
                end
            end
            @inbounds for kcol in NV:-1:1
                piv = ipiv[kcol]
                if piv != kcol
                    for r in 1:NV
                        tmp = invD[r, kcol, cid1]
                        invD[r, kcol, cid1] = invD[r, piv, cid1]
                        invD[r, piv, cid1] = tmp
                    end
                end
            end
        end
    end
end

@kernel function _apply_block_jacobi_kernel!(
        ydata, @Const(xdata), @Const(invD), @Const(n_cells::Int), ::Val{NV},
    ) where {NV}
    cid1 = @index(Global, Linear)
    if cid1 <= n_cells
        base = (cid1 - 1) * NV
        @inbounds for r in 1:NV
            acc = 0.0
            for c in 1:NV
                acc += invD[r, c, cid1] * xdata[base + c]
            end
            ydata[base + r] = acc
        end
    end
end

function LF._gpu_advance_implicit!(
        solver::LF.FluidSolver{Eq}, dt::Float64,
    )::NamedTuple{(:gmres_iters, :converged, :n_impl_cells), Tuple{Int, Bool, Int}} where {Eq}
    cache = _get_gpu_cache(solver)
    backend = cache.backend
    nlev = LF.n_levels(solver.grid)
    nv = LF.nvar(Eq)
    nv_val = Val(nv)
    ng = solver.grid.config.n_ghost
    theta = solver.solver_cfg.impl_coeff
    tol = _AMREX_FT === Float32 ? max(solver.solver_cfg.impl_tol, 1.0e-4) : solver.solver_cfg.impl_tol
    max_gmres = solver.solver_cfg.impl_max_iter
    max_newton = max(1, solver.solver_cfg.max_iter_newton)
    eps_fd = _AMREX_FT === Float32 ? 1.0e-3 : 1.0e-7
    gnorm_tol = _AMREX_FT === Float32 ? 1.0e-6 : 1.0e-12

    mask_mfs, n_impl_global, n_total_global = _gpu_build_part_implicit_masks(solver, dt, backend)
    is_partial = n_impl_global < n_total_global

    if n_impl_global == 0
        GC.@preserve mask_mfs begin
            for lev in 0:(nlev - 1)
                AMReX.copy_from!(solver.state_old[lev + 1], solver.state_new[lev + 1], 0, 0, nv, 0)
            end
            _gpu_explicit_step_unmasked!(solver, mask_mfs, dt)
            AMReX.sync_julia_stream!()
        end
        LF.after_step!(solver, dt)
        if solver.solver_cfg.use_bdf2
            if length(solver.state_prev) != nlev
                resize!(solver.state_prev, nlev)
                for lev in 0:(nlev - 1)
                    solver.state_prev[lev + 1] = LF.allocate_cell_mf(solver.grid, lev, nv, ng)
                end
            end
            for lev in 0:(nlev - 1)
                AMReX.copy_from!(solver.state_prev[lev + 1], solver.state_old[lev + 1], 0, 0, nv, 0)
            end
            solver.dt_prev = dt
        end
        if solver.solver_cfg.is_time_accurate
            solver.time += dt
        end
        solver.step += 1
        return (gmres_iters = 0, converged = true, n_impl_cells = 0)
    end

    for lev in 0:(nlev - 1)
        AMReX.copy_from!(solver.state_old[lev + 1], solver.state_new[lev + 1], 0, 0, nv, 0)
    end

    # Assign contiguous 0-based masked cell DOFs across all AMR levels on this rank
    dof_mfs = Vector{AMReX.JliMultiFabAllocated}(undef, nlev)
    dof_descs = Vector{AMReX.BatchedMFDescriptor}(undef, nlev)
    d_cnt = cache.d_nbad
    fill!(d_cnt, Int32(0))
    GC.@preserve mask_mfs dof_mfs begin
        for lev in 0:(nlev - 1)
            l = lev + 1
            dmf = LF.allocate_cell_imf(solver.grid, lev, 1, 0; init_val = Int32(-1))
            ddesc = _get_desc(dmf)
            dof_mfs[l] = dmf
            dof_descs[l] = ddesc
            if ddesc.n_fabs > 0
                mx, my, mz = Int.(ddesc.max_valid_dims)
                if mx > 0 && my > 0 && mz > 0
                    mzf = mz * ddesc.n_fabs
                    _assign_masked_dof_kernel!(backend)(
                        ddesc.entries, cache.cs[l].entries, _get_desc(mask_mfs[l]).entries, d_cnt, mz;
                        ndrange = (mx, my, mzf), workgroupsize = _choose_wg(mx, my, mzf; max_threads = 256),
                    )
                end
            end
        end
        AMReX.sync_julia_stream!()
        n_cells = Int(Array(d_cnt)[1])
        n_dof = n_cells * nv

        function pack_state!(vec::AbstractVector{Float64}, mfs)
            vdata = _gvec_data(vec)
            if n_cells > 0
                for lev in 0:(nlev - 1)
                    l = lev + 1
                    ddesc = dof_descs[l]
                    ddesc.n_fabs == 0 && continue
                    mx, my, mz = Int.(ddesc.max_valid_dims)
                    (mx == 0 || my == 0 || mz == 0) && continue
                    mzf = mz * ddesc.n_fabs
                    _pack_state_dof_kernel!(backend)(
                        vdata, _get_desc(mfs[l]).entries, ddesc.entries, mz, nv_val;
                        ndrange = (mx, my, mzf), workgroupsize = _choose_wg(mx, my, mzf; max_threads = 256),
                    )
                end
            end
            return vec
        end

        function unpack_state!(mfs, vec::AbstractVector{Float64})
            vdata = _gvec_data(vec)
            if n_cells > 0
                for lev in 0:(nlev - 1)
                    l = lev + 1
                    ddesc = dof_descs[l]
                    ddesc.n_fabs == 0 && continue
                    mx, my, mz = Int.(ddesc.max_valid_dims)
                    (mx == 0 || my == 0 || mz == 0) && continue
                    mzf = mz * ddesc.n_fabs
                    _unpack_state_dof_kernel!(backend)(
                        _get_desc(mfs[l]).entries, ddesc.entries, vdata, mz, nv_val;
                        ndrange = (mx, my, mzf), workgroupsize = _choose_wg(mx, my, mzf; max_threads = 256),
                    )
                end
            end
            LF.average_down!(solver)
            return nothing
        end

        d_u_old = KA.zeros(backend, Float64, n_dof)
        u_old_vec = AMReX.GenericMPIDistVector(d_u_old)
        pack_state!(u_old_vec, solver.state_old)

        use_bdf2_step = solver.solver_cfg.use_bdf2 &&
            length(solver.state_prev) == nlev &&
            solver.dt_prev > 0.0
        eff_dt, u_hist = if use_bdf2_step
            r = dt / solver.dt_prev
            a0 = (1.0 + 2.0 * r) / (1.0 + r)
            a1 = -(1.0 + r)
            a2 = (r * r) / (1.0 + r)
            u_prev_vec = AMReX.GenericMPIDistVector(KA.zeros(backend, Float64, n_dof))
            pack_state!(u_prev_vec, solver.state_prev)
            uh = AMReX.GenericMPIDistVector(KA.zeros(backend, Float64, n_dof))
            @. uh.data = -(a1 / a0) * u_old_vec.data - (a2 / a0) * u_prev_vec.data
            (dt / a0, uh)
        else
            (theta * dt, copy(u_old_vec))
        end

        if is_partial
            _gpu_explicit_step_unmasked!(solver, mask_mfs, dt)
        end

        base_explicit_mfs = is_partial ?
            [LF.allocate_cell_mf(solver.grid, l, nv, ng) for l in 0:(nlev - 1)] :
            solver.state_old
        if is_partial
            for lev in 0:(nlev - 1)
                AMReX.copy_from!(base_explicit_mfs[lev + 1], solver.state_new[lev + 1], 0, 0, nv, 0)
            end
        end

        dt_probe = _AMREX_FT === Float32 ? 1.0e-3 : 1.0e-5
        stage1 = LF.StageInfo(1, 1, true, true)
        u_probe = AMReX.GenericMPIDistVector(KA.zeros(backend, Float64, n_dof))
        u_restore_tmp = is_partial ? [LF.allocate_cell_mf(solver.grid, l, nv, ng) for l in 0:(nlev - 1)] : AMReX.JlMultiFabAllocated[]

        function eval_rhs!(rhs_out::AbstractVector{Float64}, u_vec::AbstractVector{Float64})
            unpack_state!(solver.state_new, u_vec)
            for lev in 0:(nlev - 1)
                AMReX.copy_from!(solver.state_old[lev + 1], solver.state_new[lev + 1], 0, 0, nv, 0)
                if is_partial
                    AMReX.copy_from!(u_restore_tmp[lev + 1], solver.state_new[lev + 1], 0, 0, nv, 0)
                end
            end
            LF.fill_ghost_cells!(solver, solver.time + dt)
            LF.compute_fluxes!(solver)
            LF.replace_coarse_fluxes!(solver)
            LF.update_cells!(solver, dt_probe, stage1)
            pack_state!(u_probe, solver.state_new)
            rdata = _gvec_data(rhs_out)
            pdata = _gvec_data(u_probe)
            udata = _gvec_data(u_vec)
            @. rdata = (pdata - Float64(_AMREX_FT(udata))) / dt_probe
            if is_partial
                for lev in 0:(nlev - 1)
                    AMReX.copy_from!(solver.state_new[lev + 1], u_restore_tmp[lev + 1], 0, 0, nv, 0)
                end
            end
            return rhs_out
        end

        u_cur = copy(u_old_vec)
        r_cur = AMReX.GenericMPIDistVector(KA.zeros(backend, Float64, n_dof))
        r_pert = AMReX.GenericMPIDistVector(KA.zeros(backend, Float64, n_dof))
        u_pert = AMReX.GenericMPIDistVector(KA.zeros(backend, Float64, n_dof))
        g_vec = AMReX.GenericMPIDistVector(KA.zeros(backend, Float64, n_dof))

        invD_dev = solver.solver_cfg.use_bilu ? KA.zeros(backend, Float64, nv, nv, max(1, n_cells)) : nothing
        du = similar(g_vec)
        gmres_ws = LF._krylov_gmres_workspace(n_dof, g_vec)
        lin_rtol = 0.01 * tol
        lin_atol = min(gnorm_tol, lin_rtol)
        tab_b0 = _needs_tabulated_b0(solver.phys)

        total_gmres = 0
        converged = true

        GC.@preserve base_explicit_mfs u_restore_tmp begin
            for _ in 1:max_newton
                eval_rhs!(r_cur, u_cur)
                @. g_vec.data = -(u_cur.data - u_hist.data - eff_dt * r_cur.data)
                gnorm = norm(g_vec)
                gnorm < gnorm_tol && break

                u_cur_scale = max(1.0, norm(u_cur))
                niter, solved = let u_cur_scale = u_cur_scale, eff_dt = eff_dt,
                        u_cur = u_cur, r_cur = r_cur, u_pert = u_pert, r_pert = r_pert
                    function jv!(y::AbstractVector{Float64}, v::AbstractVector{Float64})
                        vnorm = norm(v)
                        if vnorm == 0.0
                            fill!(_gvec_data(y), 0.0)
                            return y
                        end
                        eps_s = eps_fd * u_cur_scale / vnorm
                        vdata = _gvec_data(v)
                        ydata = _gvec_data(y)
                        @. u_pert.data = u_cur.data + eps_s * vdata
                        eval_rhs!(r_pert, u_pert)
                        @. ydata = vdata - eff_dt * (r_pert.data - r_cur.data) / eps_s
                        return y
                    end

                    J_op = LF._MatrixFreeOp(n_dof, jv!)
                    if solver.solver_cfg.use_bilu
                        unpack_state!(solver.state_new, u_cur)
                        LF.fill_ghost_cells!(solver, solver.time + dt)
                        if n_cells > 0
                            for lev in 0:(nlev - 1)
                                l = lev + 1
                                ddesc = dof_descs[l]
                                ddesc.n_fabs == 0 && continue
                                mx, my, mz = Int.(ddesc.max_valid_dims)
                                (mx == 0 || my == 0 || mz == 0) && continue
                                plo = _AMREX_FT.(AMReX.prob_lo(solver.grid, lev))
                                dx = _AMREX_FT.(AMReX.cell_size(solver.grid, lev))
                                inv_dx = _AMREX_FT.(AMReX.inv_cell_size(solver.grid, lev))
                                b0_f = tab_b0 ? (
                                        cache.b0_face_descs[l][1].entries,
                                        cache.b0_face_descs[l][2].entries,
                                        cache.b0_face_descs[l][3].entries,
                                    ) : nothing
                                mzf = mz * ddesc.n_fabs
                                _build_block_jacobi_kernel!(backend)(
                                    invD_dev, cache.u_new[l].entries, ddesc.entries, b0_f,
                                    mz, plo, dx, inv_dx, solver.grid.active_dirs, _AMREX_FT(eff_dt),
                                    cache.phys_dev, Val(Eq), nv_val;
                                    ndrange = (mx, my, mzf), workgroupsize = _choose_wg(mx, my, mzf; max_threads = 64),
                                )
                            end
                        end
                        M_op = LF._MatrixFreeOp(
                            n_dof,
                            (y, x) -> begin
                                if n_cells > 0
                                    _apply_block_jacobi_kernel!(backend)(
                                        _gvec_data(y), _gvec_data(x), invD_dev, n_cells, nv_val;
                                        ndrange = n_cells, workgroupsize = min(n_cells, 128),
                                    )
                                end
                                return y
                            end,
                        )
                        LF._krylov_gmres_solve!(
                            du, J_op, g_vec;
                            ws = gmres_ws, N = M_op, rtol = lin_rtol, atol = lin_atol, itmax = max_gmres,
                        )
                    else
                        LF._krylov_gmres_solve!(
                            du, J_op, g_vec;
                            ws = gmres_ws, rtol = lin_rtol, atol = lin_atol, itmax = max_gmres,
                        )
                    end
                end
                total_gmres += niter
                converged &= solved
                du_data = _gvec_data(du)
                @. u_cur.data += du_data
                norm(du) / max(1.0, norm(u_cur)) < tol && break
            end

            if is_partial
                for lev in 0:(nlev - 1)
                    AMReX.copy_from!(solver.state_new[lev + 1], base_explicit_mfs[lev + 1], 0, 0, nv, 0)
                end
            end
            unpack_state!(solver.state_new, u_cur)
            for lev in 0:(nlev - 1)
                if !is_partial
                    AMReX.copy_from!(solver.state_old[lev + 1], solver.state_new[lev + 1], 0, 0, nv, 0)
                end
            end
            unpack_state!(solver.state_old, u_old_vec)
            AMReX.sync_julia_stream!()
        end
    end
    if solver.solver_cfg.use_bdf2
        if length(solver.state_prev) != nlev
            resize!(solver.state_prev, nlev)
            for lev in 0:(nlev - 1)
                solver.state_prev[lev + 1] = LF.allocate_cell_mf(solver.grid, lev, nv, ng)
            end
        end
        for lev in 0:(nlev - 1)
            AMReX.copy_from!(solver.state_prev[lev + 1], solver.state_old[lev + 1], 0, 0, nv, 0)
        end
        solver.dt_prev = dt
    end
    if solver.solver_cfg.is_time_accurate
        solver.time += dt
    end
    solver.step += 1
    return (gmres_iters = total_gmres, converged = converged, n_impl_cells = n_impl_global)
end
