# Finite-volume GPU kernels: directional fluxes, cell updates, after-step, dt & resistivity reductions

@kernel function _fv_flux_dir_kernel!(
        @Const(u_entries),
        f_entries,
        @Const(b0_entries),
        @Const(max_nz::Int),
        @Const(plo::NTuple{3, FT}),
        @Const(dx::NTuple{3, FT}),
        phys,
        lim,
        flx,
        @Const(beta::FT),
        ::Val{Dir},
        ::Val{NV},
        ::Val{NFC},
    ) where {FT <: AbstractFloat, Dir, NV, NFC}
    tx, ty, zf = @index(Global, NTuple)
    fab_idx = (zf - 1) ÷ max_nz + 1
    tz = (zf - 1) % max_nz + 1

    fe = @inbounds f_entries[fab_idx]
    vx = Int(fe.valid_dims[1])
    vy = Int(fe.valid_dims[2])
    vz = Int(fe.valid_dims[3])
    if tx <= vx && ty <= vy && tz <= vz
        i = Int(fe.valid_lo[1]) + tx - 1
        j = Int(fe.valid_lo[2]) + ty - 1
        k = Int(fe.valid_lo[3]) + tz - 1

        di = Dir == 1 ? 1 : 0
        dj = Dir == 2 ? 1 : 0
        dk = Dir == 3 ? 1 : 0

        u_arr = @inbounds u_entries[fab_idx].arr
        f_arr = fe.arr

        u2 = @inbounds LF._load_svec(u_arr, i - di, j - dj, k - dk, Val(NV))
        u3 = @inbounds LF._load_svec(u_arr, i, j, k, Val(NV))
        w2 = LF.cons_to_prim(phys, u2)
        w3 = LF.cons_to_prim(phys, u3)

        wL, wR = if lim isa LF.FirstOrderLimiter
            (w2, w3)
        elseif lim isa Union{LF.WenoZ5Limiter, LF.PpmLimiter}
            w0 = LF.cons_to_prim(phys, @inbounds LF._load_svec(u_arr, i - 3 * di, j - 3 * dj, k - 3 * dk, Val(NV)))
            w1 = LF.cons_to_prim(phys, @inbounds LF._load_svec(u_arr, i - 2 * di, j - 2 * dj, k - 2 * dk, Val(NV)))
            w4 = LF.cons_to_prim(phys, @inbounds LF._load_svec(u_arr, i + di, j + dj, k + dk, Val(NV)))
            w5 = LF.cons_to_prim(phys, @inbounds LF._load_svec(u_arr, i + 2 * di, j + 2 * dj, k + 2 * dk, Val(NV)))
            LF._reconstruct_vec6(lim, w0, w1, w2, w3, w4, w5, beta)
        else
            w1 = LF.cons_to_prim(phys, @inbounds LF._load_svec(u_arr, i - 2 * di, j - 2 * dj, k - 2 * dk, Val(NV)))
            w4 = LF.cons_to_prim(phys, @inbounds LF._load_svec(u_arr, i + di, j + dj, k + dk, Val(NV)))
            LF._reconstruct_vec(lim, w1, w2, w3, w4, beta)
        end

        b0 = if b0_entries !== nothing
            b0_arr = @inbounds b0_entries[fab_idx].arr
            @inbounds (b0_arr[i, j, k, 1], b0_arr[i, j, k, 2], b0_arr[i, j, k, 3])
        elseif LF.has_b0(phys)
            half = FT(0.5)
            xf = plo[1] + (Dir == 1 ? FT(i) : FT(i) + half) * dx[1]
            yf = plo[2] + (Dir == 2 ? FT(j) : FT(j) + half) * dx[2]
            zf_p = plo[3] + (Dir == 3 ? FT(k) : FT(k) + half) * dx[3]
            LF.eval_b0(phys, xf, yf, zf_p)
        else
            z0 = zero(FT)
            (z0, z0, z0)
        end

        fdata = LF.face_flux(phys, flx, wL, wR, Val(Dir), b0)
        @inbounds for c in 1:NFC
            f_arr[i, j, k, c] = fdata[c]
        end
    end
end

function _launch_flux_dir!(
        backend, u_desc, f_desc, b0_entries,
        plo::NTuple{3, FT}, dx::NTuple{3, FT},
        phys, lim, flx, beta::FT,
        vdir::Val{Dir}, vnv::Val{NV}, vnfc::Val{NFC},
    )::Nothing where {FT <: AbstractFloat, Dir, NV, NFC}
    n_fabs = f_desc.n_fabs
    n_fabs == 0 && return nothing
    mx, my, mz = Int.(f_desc.max_valid_dims)
    (mx == 0 || my == 0 || mz == 0) && return nothing
    mzf = mz * n_fabs
    wg = _choose_wg(mx, my, mzf; max_threads = 128)
    _fv_flux_dir_kernel!(backend)(
        u_desc.entries, f_desc.entries, b0_entries,
        mz, plo, dx, phys, lim, flx, beta,
        vdir, vnv, vnfc;
        ndrange = (mx, my, mzf), workgroupsize = wg,
    )
    return nothing
end

function LF._gpu_compute_fluxes_dir_level!(
        solver::LF.FluidSolver{Eq}, lev::Int, lim_use, flx_use, ::Val{Dir},
    )::Nothing where {Eq, Dir}
    cache = _get_gpu_cache(solver)
    l = lev + 1
    u_desc = cache.u_new[l]
    f_desc = cache.fluxes[l][Dir]
    plo = _AMREX_FT.(AMReX.prob_lo(solver.grid, lev))
    dx = _AMREX_FT.(AMReX.cell_size(solver.grid, lev))
    b0_entries = _needs_tabulated_b0(solver.phys) ? cache.b0_face_descs[l][Dir].entries : nothing
    return _launch_flux_dir!(
        cache.backend, u_desc, f_desc, b0_entries,
        plo, dx, cache.phys_dev, lim_use, flx_use,
        _AMREX_FT(solver.solver_cfg.limiter_beta),
        Val(Dir), Val(LF.nvar(Eq)), Val(LF.nface_comp(solver.phys)),
    )
end

@kernel function _fv_update_cells_kernel!(
        @Const(u0_entries),
        u_entries,
        @Const(cs_entries),
        @Const(fx_entries),
        @Const(fy_entries),
        @Const(fz_entries),
        @Const(b0_entries),
        d_nbad,
        @Const(check_bad::Bool),
        @Const(max_nz::Int),
        @Const(plo::NTuple{3, FT}),
        @Const(dx::NTuple{3, FT}),
        @Const(inv_dx::NTuple{3, FT}),
        @Const(dt::FT),
        @Const(cfl::FT),
        @Const(stage::LF.StageInfo),
        phys,
        decay,
        @Const(body_fix_b::Bool),
        @Const(iblo::Int),
        @Const(ibhi::Int),
        ::Val{ActiveDirs},
        ::Val{NV},
        ::Val{NF},
        ::Val{NFC},
    ) where {FT <: AbstractFloat, ActiveDirs, NV, NF, NFC}
    tx, ty, zf = @index(Global, NTuple)
    fab_idx = (zf - 1) ÷ max_nz + 1
    tz = (zf - 1) % max_nz + 1

    ue = @inbounds u_entries[fab_idx]
    vx = Int(ue.valid_dims[1])
    vy = Int(ue.valid_dims[2])
    vz = Int(ue.valid_dims[3])
    if tx <= vx && ty <= vy && tz <= vz
        i = Int(ue.valid_lo[1]) + tx - 1
        j = Int(ue.valid_lo[2]) + ty - 1
        k = Int(ue.valid_lo[3]) + tz - 1

        cs_arr = @inbounds cs_entries[fab_idx].arr
        s = @inbounds cs_arr[i, j, k, 1]
        if Bit.is_true_leaf(s)
            ax1, ax2, ax3 = ActiveDirs
            z0 = zero(FT)
            ix = ax1 ? inv_dx[1] : z0
            iy = ax2 ? inv_dx[2] : z0
            iz = ax3 ? inv_dx[3] : z0
            inv_dx_eff = (ix, iy, iz)

            u0_arr = @inbounds u0_entries[fab_idx].arr
            u_arr = ue.arr
            fx_arr = @inbounds fx_entries[fab_idx].arr
            fy_arr = @inbounds fy_entries[fab_idx].arr
            fz_arr = @inbounds fz_entries[fab_idx].arr

            u0 = @inbounds LF._load_svec(u0_arr, i, j, k, Val(NV))
            uc = @inbounds LF._load_svec(u_arr, i, j, k, Val(NV))

            z_face = zero(SVector{NFC, FT})
            phys_cell = if b0_entries !== nothing
                b0_arr = @inbounds b0_entries[fab_idx].arr
                _with_b0_field(phys, _PreTabB0(@inbounds (b0_arr[i, j, k, 1], b0_arr[i, j, k, 2], b0_arr[i, j, k, 3])))
            else
                phys
            end
            xyz = LF.cell_center(plo, dx, i, j, k)

            u_new, is_bad = if LF.needs_face_aux(phys)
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

                dt_cell = dt
                if !stage.is_time_accurate
                    icm = LF.icmax(phys)
                    inv_dt_loc = zero(FT)
                    ax1 && (inv_dt_loc += max(@inbounds(fx_lo[icm]), @inbounds(fx_hi[icm])) * ix)
                    ax2 && (inv_dt_loc += max(@inbounds(fy_lo[icm]), @inbounds(fy_hi[icm])) * iy)
                    ax3 && (inv_dt_loc += max(@inbounds(fz_lo[icm]), @inbounds(fz_hi[icm])) * iz)
                    dt_cell = inv_dt_loc > z0 ? (cfl / inv_dt_loc) : dt
                    if stage.is_half_step && stage.n_stage == 2 && stage.i_stage == 1
                        dt_cell *= FT(0.5)
                    end
                end

                decay === nothing ?
                    LF.update_cell(phys_cell, u0, uc, R, (fx_lo, fy_lo, fz_lo), (fx_hi, fy_hi, fz_hi), inv_dx_eff, xyz, dt_cell, stage) :
                    LF.update_cell(phys_cell, u0, uc, R, (fx_lo, fy_lo, fz_lo), (fx_hi, fy_hi, fz_hi), inv_dx_eff, xyz, dt_cell, stage, decay)
            else
                R = SVector{NF, FT}(
                    ntuple(
                        n -> -(ax1 ? (@inbounds(fx_arr[i + 1, j, k, n]) - @inbounds(fx_arr[i, j, k, n])) * ix : z0) -
                            (ax2 ? (@inbounds(fy_arr[i, j + 1, k, n]) - @inbounds(fy_arr[i, j, k, n])) * iy : z0) -
                            (ax3 ? (@inbounds(fz_arr[i, j, k + 1, n]) - @inbounds(fz_arr[i, j, k, n])) * iz : z0),
                        Val(NF),
                    ),
                )

                dt_cell = dt
                if !stage.is_time_accurate
                    icm = LF.icmax(phys)
                    inv_dt_loc = zero(FT)
                    ax1 && (inv_dt_loc += max(@inbounds(fx_arr[i, j, k, icm]), @inbounds(fx_arr[i + 1, j, k, icm])) * ix)
                    ax2 && (inv_dt_loc += max(@inbounds(fy_arr[i, j, k, icm]), @inbounds(fy_arr[i, j + 1, k, icm])) * iy)
                    ax3 && (inv_dt_loc += max(@inbounds(fz_arr[i, j, k, icm]), @inbounds(fz_arr[i, j, k + 1, icm])) * iz)
                    dt_cell = inv_dt_loc > z0 ? (cfl / inv_dt_loc) : dt
                    if stage.is_half_step && stage.n_stage == 2 && stage.i_stage == 1
                        dt_cell *= FT(0.5)
                    end
                end

                z3 = (z_face, z_face, z_face)
                decay === nothing ?
                    LF.update_cell(phys_cell, u0, uc, R, z3, z3, inv_dx_eff, xyz, dt_cell, stage) :
                    LF.update_cell(phys_cell, u0, uc, R, z3, z3, inv_dx_eff, xyz, dt_cell, stage, decay)
            end
            @inbounds for n in 1:NV
                u_arr[i, j, k, n] = u_new[n]
            end
            if check_bad && is_bad
                Atomix.@atomic d_nbad[1] += Int32(1)
            end
        elseif !body_fix_b && Bit.is_leaf(s) && iblo <= ibhi
            ax1, ax2, ax3 = ActiveDirs
            z0 = zero(FT)
            ix = ax1 ? inv_dx[1] : z0
            iy = ax2 ? inv_dx[2] : z0
            iz = ax3 ? inv_dx[3] : z0
            u0_arr = @inbounds u0_entries[fab_idx].arr
            u_arr = ue.arr
            fx_arr = @inbounds fx_entries[fab_idx].arr
            fy_arr = @inbounds fy_entries[fab_idx].arr
            fz_arr = @inbounds fz_entries[fab_idx].arr
            add_old = LF.add_to_old_state(stage)
            c1 = (!add_old && stage.i_stage > 1) ? LF.rk_old_weight(FT, stage) : z0
            c2 = one(FT) - c1
            @inbounds for n in iblo:ibhi
                rn = z0
                ax1 && (rn -= (fx_arr[i + 1, j, k, n] - fx_arr[i, j, k, n]) * ix)
                ax2 && (rn -= (fy_arr[i, j + 1, k, n] - fy_arr[i, j, k, n]) * iy)
                ax3 && (rn -= (fz_arr[i, j, k + 1, n] - fz_arr[i, j, k, n]) * iz)
                base_n = add_old ? u0_arr[i, j, k, n] : u_arr[i, j, k, n]
                bn = base_n + dt * rn
                if !add_old && stage.i_stage > 1
                    bn = c1 * u0_arr[i, j, k, n] + c2 * bn
                end
                u_arr[i, j, k, n] = bn
            end
        end
    end
end

function _launch_update_cells!(
        backend, u0_desc, u_desc, cs_desc, fx_desc, fy_desc, fz_desc, b0_entries,
        d_nbad, check_bad::Bool,
        plo::NTuple{3, FT}, dx::NTuple{3, FT}, inv_dx::NTuple{3, FT},
        dt_stage::FT, cfl::FT, stage::LF.StageInfo, phys,
        vad::Val{ActiveDirs}, vnv::Val{NV}, vnf::Val{NF}, vnfc::Val{NFC},
        body_fix_b::Bool = true, iblo::Int = 0, ibhi::Int = -1,
    )::Int where {FT <: AbstractFloat, ActiveDirs, NV, NF, NFC}
    n_fabs = u_desc.n_fabs
    n_fabs == 0 && return 0
    mx, my, mz = Int.(u_desc.max_valid_dims)
    (mx == 0 || my == 0 || mz == 0) && return 0
    if check_bad
        fill!(d_nbad, Int32(0))
    end
    mzf = mz * n_fabs
    wg = _choose_wg(mx, my, mzf; max_threads = 128)
    decay = LF._stage_decay_factors(phys, dt_stage, stage)
    _fv_update_cells_kernel!(backend)(
        u0_desc.entries, u_desc.entries, cs_desc.entries,
        fx_desc.entries, fy_desc.entries, fz_desc.entries,
        b0_entries, d_nbad, check_bad, mz,
        plo, dx, inv_dx, dt_stage, cfl, stage, phys, decay,
        body_fix_b, iblo, ibhi,
        vad, vnv, vnf, vnfc;
        ndrange = (mx, my, mzf), workgroupsize = wg,
    )
    if check_bad
        AMReX.sync_julia_stream!()
        return Int(Array(d_nbad)[1])
    end
    return 0
end

function LF._gpu_update_cells_level!(
        solver::LF.FluidSolver{Eq}, lev::Int, dt_stage::Float64, stage::LF.StageInfo, ::Val{ActiveDirs},
    )::Int where {Eq, ActiveDirs}
    cache = _get_gpu_cache(solver)
    l = lev + 1
    u0_desc = cache.u_old[l]
    u_desc = cache.u_new[l]
    cs_desc = cache.cs[l]
    fx_desc, fy_desc, fz_desc = cache.fluxes[l]
    tab_b0 = _needs_tabulated_b0(solver.phys)
    b0_entries = tab_b0 ? cache.b0_cell_descs[l].entries : nothing
    plo = _AMREX_FT.(AMReX.prob_lo(solver.grid, lev))
    dx = _AMREX_FT.(AMReX.cell_size(solver.grid, lev))
    inv_dx = _AMREX_FT.(AMReX.inv_cell_size(solver.grid, lev))
    check_bad = solver.solver_cfg.use_fofc && solver.solver_cfg.n_order > 1
    iblo, ibhi = LF._body_b_bounds(Eq)
    return _launch_update_cells!(
        cache.backend, u0_desc, u_desc, cs_desc, fx_desc, fy_desc, fz_desc, b0_entries,
        cache.d_nbad, check_bad,
        plo, dx, inv_dx, _AMREX_FT(dt_stage), _AMREX_FT(solver.solver_cfg.cfl),
        stage, cache.phys_dev,
        Val(ActiveDirs), Val(LF.nvar(Eq)), Val(LF.nflux(Eq)), Val(LF.nface_comp(solver.phys)),
        solver.grid.config.body_fix_b, iblo, ibhi,
    )
end

@kernel function _after_step_kernel!(
        u_entries,
        @Const(cs_entries),
        @Const(b0_entries),
        @Const(max_nz::Int),
        @Const(plo::NTuple{3, FT}),
        @Const(dx::NTuple{3, FT}),
        @Const(dt::FT),
        phys,
        ::Val{NV},
    ) where {FT <: AbstractFloat, NV}
    tx, ty, zf = @index(Global, NTuple)
    fab_idx = (zf - 1) ÷ max_nz + 1
    tz = (zf - 1) % max_nz + 1

    ue = @inbounds u_entries[fab_idx]
    vx = Int(ue.valid_dims[1])
    vy = Int(ue.valid_dims[2])
    vz = Int(ue.valid_dims[3])
    if tx <= vx && ty <= vy && tz <= vz
        i = Int(ue.valid_lo[1]) + tx - 1
        j = Int(ue.valid_lo[2]) + ty - 1
        k = Int(ue.valid_lo[3]) + tz - 1

        cs_arr = @inbounds cs_entries[fab_idx].arr
        if Bit.is_true_leaf(@inbounds cs_arr[i, j, k, 1])
            u_arr = ue.arr
            uc = @inbounds LF._load_svec(u_arr, i, j, k, Val(NV))
            un = if b0_entries !== nothing
                b0_arr = @inbounds b0_entries[fab_idx].arr
                b0 = @inbounds (b0_arr[i, j, k, 1], b0_arr[i, j, k, 2], b0_arr[i, j, k, 3])
                LF.after_step_cell(phys, uc, dt, b0)
            elseif LF.has_b0(phys)
                xc, yc, zc = LF.cell_center(plo, dx, i, j, k)
                b0 = LF.eval_b0(phys, xc, yc, zc)
                LF.after_step_cell(phys, uc, dt, b0)
            else
                LF.after_step_cell(phys, uc, dt)
            end
            @inbounds for n in 1:NV
                u_arr[i, j, k, n] = un[n]
            end
        end
    end
end

function LF._gpu_after_step_level!(
        solver::LF.FluidSolver{Eq}, lev::Int, dt::Float64, ::Val{NV},
    )::Nothing where {Eq, NV}
    cache = _get_gpu_cache(solver)
    l = lev + 1
    u_desc = cache.u_new[l]
    cs_desc = cache.cs[l]
    n_fabs = u_desc.n_fabs
    n_fabs == 0 && return nothing
    mx, my, mz = Int.(u_desc.max_valid_dims)
    (mx == 0 || my == 0 || mz == 0) && return nothing
    tab_b0 = _needs_tabulated_b0(solver.phys)
    b0_entries = tab_b0 ? cache.b0_cell_descs[l].entries : nothing
    plo = _AMREX_FT.(AMReX.prob_lo(solver.grid, lev))
    dx = _AMREX_FT.(AMReX.cell_size(solver.grid, lev))
    mzf = mz * n_fabs
    wg = _choose_wg(mx, my, mzf; max_threads = 128)
    _after_step_kernel!(cache.backend)(
        u_desc.entries, cs_desc.entries, b0_entries, mz, plo, dx, _AMREX_FT(dt), cache.phys_dev, Val(NV);
        ndrange = (mx, my, mzf), workgroupsize = wg,
    )
    return nothing
end

@kernel function _dt_reduce_pass1_kernel!(
        out,
        @Const(u_entries),
        @Const(cs_entries),
        @Const(b0_entries),
        @Const(max_nx::Int),
        @Const(max_ny::Int),
        @Const(max_nz::Int),
        @Const(n_tot::Int),
        @Const(stride::Int),
        @Const(plo::NTuple{3, FT}),
        @Const(dx::NTuple{3, FT}),
        @Const(inv_dx::NTuple{3, FT}),
        @Const(active::NTuple{3, Bool}),
        phys,
        ::Val{NV},
    ) where {FT <: AbstractFloat, NV}
    lid = @index(Local, Linear)
    gid = @index(Group, Linear)
    smem = @localmem Float64 (256,)

    local_max = 0.0
    idx = (gid - 1) * 256 + lid
    @inbounds while idx <= n_tot
        tx0, ty0, tz0, fab_idx = _decode_linear_cell(idx - 1, max_nx, max_ny, max_nz)
        ue = u_entries[fab_idx]
        if tx0 < Int(ue.valid_dims[1]) && ty0 < Int(ue.valid_dims[2]) && tz0 < Int(ue.valid_dims[3])
            i = Int(ue.valid_lo[1]) + tx0
            j = Int(ue.valid_lo[2]) + ty0
            k = Int(ue.valid_lo[3]) + tz0
            cs_arr = cs_entries[fab_idx].arr
            if Bit.is_true_leaf(cs_arr[i, j, k, 1])
                uc = LF._load_svec(ue.arr, i, j, k, Val(NV))
                phys_cell = if b0_entries !== nothing
                    b0_arr = b0_entries[fab_idx].arr
                    _with_b0_field(phys, _PreTabB0((b0_arr[i, j, k, 1], b0_arr[i, j, k, 2], b0_arr[i, j, k, 3])))
                else
                    phys
                end
                r = Float64(LF._cell_wave_rate(phys_cell, uc, plo, dx, inv_dx, active, i, j, k))
                r > local_max && (local_max = r)
            end
        end
        idx += stride
    end

    @inbounds smem[lid] = local_max
    @synchronize()
    s = 128
    @inbounds while s >= 1
        if lid <= s
            other = smem[lid + s]
            other > smem[lid] && (smem[lid] = other)
        end
        @synchronize()
        s >>= 1
    end
    @inbounds if lid == 1
        out[gid] = smem[1]
    end
end

function LF._gpu_compute_level_dt(solver::LF.FluidSolver{Eq}, lev::Int)::Float64 where {Eq}
    cache = _get_gpu_cache(solver)
    l = lev + 1
    u_desc = cache.u_new[l]
    cs_desc = cache.cs[l]
    n_fabs = u_desc.n_fabs
    max_local = 0.0
    if n_fabs > 0
        mx, my, mz = Int.(u_desc.max_valid_dims)
        n_tot = mx * my * mz * n_fabs
        if n_tot > 0
            ngroups = clamp(cld(n_tot, 256), 1, _RED_MAX_GROUPS)
            stride = ngroups * 256
            plo = _AMREX_FT.(AMReX.prob_lo(solver.grid, lev))
            dx = _AMREX_FT.(AMReX.cell_size(solver.grid, lev))
            inv_dx = _AMREX_FT.(AMReX.inv_cell_size(solver.grid, lev))
            active = solver.grid.active_dirs
            tab_b0 = _needs_tabulated_b0(solver.phys)
            b0_entries = tab_b0 ? cache.b0_cell_descs[l].entries : nothing
            _dt_reduce_pass1_kernel!(cache.backend)(
                cache.d_red, u_desc.entries, cs_desc.entries, b0_entries,
                mx, my, mz, n_tot, stride, plo, dx, inv_dx, active, cache.phys_dev, Val(LF.nvar(Eq));
                ndrange = stride, workgroupsize = 256,
            )
            if ngroups > 1
                _red_max_pass2_kernel!(cache.backend)(
                    cache.d_red, ngroups;
                    ndrange = 256, workgroupsize = 256,
                )
            end
            AMReX.sync_julia_stream!()
            max_local = Float64(Array(@view cache.d_red[1:1])[1])
        end
    end
    max_rate = AMReX.parallel_reduce_max_real(max_local)
    return max_rate > 0.0 ? (solver.solver_cfg.cfl / max_rate) : 1.0e30
end

@kernel function _max_resist_pass1_kernel!(
        out,
        @Const(u_entries),
        @Const(cs_entries),
        @Const(max_nx::Int),
        @Const(max_ny::Int),
        @Const(max_nz::Int),
        @Const(n_tot::Int),
        @Const(stride::Int),
        @Const(irho::Int),
        @Const(ip::Int),
        rmodel,
    )
    lid = @index(Local, Linear)
    gid = @index(Group, Linear)
    smem = @localmem Float64 (256,)

    local_max = 0.0
    idx = (gid - 1) * 256 + lid
    @inbounds while idx <= n_tot
        tx0, ty0, tz0, fab_idx = _decode_linear_cell(idx - 1, max_nx, max_ny, max_nz)
        ue = u_entries[fab_idx]
        if tx0 < Int(ue.valid_dims[1]) && ty0 < Int(ue.valid_dims[2]) && tz0 < Int(ue.valid_dims[3])
            i = Int(ue.valid_lo[1]) + tx0
            j = Int(ue.valid_lo[2]) + ty0
            k = Int(ue.valid_lo[3]) + tz0
            cs_arr = cs_entries[fab_idx].arr
            if Bit.is_true_leaf(cs_arr[i, j, k, 1])
                u_arr = ue.arr
                ee = Float64(LF.max_resistivity_estimate(rmodel, u_arr[i, j, k, irho], u_arr[i, j, k, ip]))
                ee > local_max && (local_max = ee)
            end
        end
        idx += stride
    end

    @inbounds smem[lid] = local_max
    @synchronize()
    s = 128
    @inbounds while s >= 1
        if lid <= s
            other = smem[lid + s]
            other > smem[lid] && (smem[lid] = other)
        end
        @synchronize()
        s >>= 1
    end
    @inbounds if lid == 1
        out[gid] = smem[1]
    end
end

function LF._gpu_max_resistivity_level(solver::LF.FluidSolver{Eq}, lev::Int, rmodel)::Float64 where {Eq}
    cache = _get_gpu_cache(solver)
    l = lev + 1
    u_desc = cache.u_new[l]
    cs_desc = cache.cs[l]
    n_fabs = u_desc.n_fabs
    max_local = 0.0
    if n_fabs > 0
        mx, my, mz = Int.(u_desc.max_valid_dims)
        n_tot = mx * my * mz * n_fabs
        if n_tot > 0
            ngroups = clamp(cld(n_tot, 256), 1, _RED_MAX_GROUPS)
            stride = ngroups * 256
            _max_resist_pass1_kernel!(cache.backend)(
                cache.d_red, u_desc.entries, cs_desc.entries,
                mx, my, mz, n_tot, stride, LF.iRho(Eq), LF.iP(Eq),
                LF._to_precision(_AMREX_FT, rmodel);
                ndrange = stride, workgroupsize = 256,
            )
            if ngroups > 1
                _red_max_pass2_kernel!(cache.backend)(
                    cache.d_red, ngroups;
                    ndrange = 256, workgroupsize = 256,
                )
            end
            AMReX.sync_julia_stream!()
            max_local = Float64(Array(@view cache.d_red[1:1])[1])
        end
    end
    return AMReX.parallel_reduce_max_real(max_local)
end
