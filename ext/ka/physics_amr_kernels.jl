# Non-ideal Hall/resistive fluxes, SixMoment electron correction, AMR refluxing & tagging GPU kernels

@kernel function _hall_resist_dir_kernel!(
        f_entries,
        @Const(u_entries),
        @Const(b0_entries),
        @Const(max_nz::Int),
        @Const(plo::NTuple{3, FT}),
        @Const(dx::NTuple{3, FT}),
        @Const(inv_dx::NTuple{3, FT}),
        @Const(active::NTuple{3, Bool}),
        phys::LF.MhdPhysics{Eq, NV, UseB0, BF, RM, FT},
        @Const(add_hall::Bool),
        @Const(add_resist::Bool),
        ::Val{Dir},
    ) where {FT <: AbstractFloat, Eq, NV, UseB0, BF, RM, Dir}
    tx, ty, zf = @index(Global, NTuple)
    fab_idx = (zf - 1) ÷ max_nz + 1
    tz = (zf - 1) % max_nz + 1

    fe = @inbounds f_entries[fab_idx]
    if tx <= Int(fe.valid_dims[1]) && ty <= Int(fe.valid_dims[2]) && tz <= Int(fe.valid_dims[3])
        i = Int(fe.valid_lo[1]) + tx - 1
        j = Int(fe.valid_lo[2]) + ty - 1
        k = Int(fe.valid_lo[3]) + tz - 1

        f_arr = fe.arr
        u_arr = @inbounds u_entries[fab_idx].arr

        ax1, ax2, ax3 = active
        irho = LF.iRho(Eq)
        ibx = LF.iBx(Eq); iby = LF.iBy(Eq); ibz = LF.iBz(Eq)
        ip = LF.iP(Eq)
        ien = LF.iEnergy(Eq)
        icm = LF.icmax(phys)
        di = phys.hall_factor
        rmodel = phys.resistivity_model
        is_conserv = !phys.use_non_conservative

        di1 = Dir == 1 ? 1 : 0
        di2 = Dir == 2 ? 1 : 0
        di3 = Dir == 3 ? 1 : 0

        z0 = zero(FT)
        half = FT(0.5)
        qtr = FT(0.25)
        tiny = FT === Float64 ? 1.0e-30 : FT(1.0e-20)
        ix_n = ax1 ? (Dir == 1 ? inv_dx[1] : qtr * inv_dx[1]) : z0
        iy_n = ax2 ? (Dir == 2 ? inv_dx[2] : qtr * inv_dx[2]) : z0
        iz_n = ax3 ? (Dir == 3 ? inv_dx[3] : qtr * inv_dx[3]) : z0
        pi_inv_dx_d = FT(pi) * inv_dx[Dir]
        mc_lim = LF.McLimiter()
        mc_beta = FT(1.5)

        iL = i - di1; jL = j - di2; kL = k - di3
        rho_f = max(tiny, half * (@inbounds(u_arr[iL, jL, kL, irho]) + @inbounds(u_arr[i, j, k, irho])))
        p_f = max(tiny, half * (@inbounds(u_arr[iL, jL, kL, ip]) + @inbounds(u_arr[i, j, k, ip])))
        b1xL = @inbounds u_arr[iL, jL, kL, ibx]; b1xR = @inbounds u_arr[i, j, k, ibx]
        b1yL = @inbounds u_arr[iL, jL, kL, iby]; b1yR = @inbounds u_arr[i, j, k, iby]
        b1zL = @inbounds u_arr[iL, jL, kL, ibz]; b1zR = @inbounds u_arr[i, j, k, ibz]
        b1x = half * (b1xL + b1xR)
        b1y = half * (b1yL + b1yR)
        b1z = half * (b1zL + b1zR)

        if Dir == 1
            dBz_dy = ax2 ? ((@inbounds(u_arr[i - 1, j + 1, k, ibz]) - @inbounds(u_arr[i - 1, j - 1, k, ibz])) + (@inbounds(u_arr[i, j + 1, k, ibz]) - @inbounds(u_arr[i, j - 1, k, ibz]))) * iy_n : z0
            dBy_dz = ax3 ? ((@inbounds(u_arr[i - 1, j, k + 1, iby]) - @inbounds(u_arr[i - 1, j, k - 1, iby])) + (@inbounds(u_arr[i, j, k + 1, iby]) - @inbounds(u_arr[i, j, k - 1, iby]))) * iz_n : z0
            dBx_dz = ax3 ? ((@inbounds(u_arr[i - 1, j, k + 1, ibx]) - @inbounds(u_arr[i - 1, j, k - 1, ibx])) + (@inbounds(u_arr[i, j, k + 1, ibx]) - @inbounds(u_arr[i, j, k - 1, ibx]))) * iz_n : z0
            dBz_dx = ax1 ? (b1zR - b1zL) * ix_n : z0
            dBy_dx = ax1 ? (b1yR - b1yL) * ix_n : z0
            dBx_dy = ax2 ? ((@inbounds(u_arr[i - 1, j + 1, k, ibx]) - @inbounds(u_arr[i - 1, j - 1, k, ibx])) + (@inbounds(u_arr[i, j + 1, k, ibx]) - @inbounds(u_arr[i, j - 1, k, ibx]))) * iy_n : z0
        elseif Dir == 2
            dBz_dy = ax2 ? (b1zR - b1zL) * iy_n : z0
            dBy_dz = ax3 ? ((@inbounds(u_arr[i, j - 1, k + 1, iby]) - @inbounds(u_arr[i, j - 1, k - 1, iby])) + (@inbounds(u_arr[i, j, k + 1, iby]) - @inbounds(u_arr[i, j, k - 1, iby]))) * iz_n : z0
            dBx_dz = ax3 ? ((@inbounds(u_arr[i, j - 1, k + 1, ibx]) - @inbounds(u_arr[i, j - 1, k - 1, ibx])) + (@inbounds(u_arr[i, j, k + 1, ibx]) - @inbounds(u_arr[i, j, k - 1, ibx]))) * iz_n : z0
            dBz_dx = ax1 ? ((@inbounds(u_arr[i + 1, j - 1, k, ibz]) - @inbounds(u_arr[i - 1, j - 1, k, ibz])) + (@inbounds(u_arr[i + 1, j, k, ibz]) - @inbounds(u_arr[i - 1, j, k, ibz]))) * ix_n : z0
            dBy_dx = ax1 ? ((@inbounds(u_arr[i + 1, j - 1, k, iby]) - @inbounds(u_arr[i - 1, j - 1, k, iby])) + (@inbounds(u_arr[i + 1, j, k, iby]) - @inbounds(u_arr[i - 1, j, k, iby]))) * ix_n : z0
            dBx_dy = ax2 ? (b1xR - b1xL) * iy_n : z0
        else
            dBz_dy = ax2 ? ((@inbounds(u_arr[i, j + 1, k - 1, ibz]) - @inbounds(u_arr[i, j - 1, k - 1, ibz])) + (@inbounds(u_arr[i, j + 1, k, ibz]) - @inbounds(u_arr[i, j - 1, k, ibz]))) * iy_n : z0
            dBy_dz = ax3 ? (b1yR - b1yL) * iz_n : z0
            dBx_dz = ax3 ? (b1xR - b1xL) * iz_n : z0
            dBz_dx = ax1 ? ((@inbounds(u_arr[i + 1, j, k - 1, ibz]) - @inbounds(u_arr[i - 1, j, k - 1, ibz])) + (@inbounds(u_arr[i + 1, j, k, ibz]) - @inbounds(u_arr[i - 1, j, k, ibz]))) * ix_n : z0
            dBy_dx = ax1 ? ((@inbounds(u_arr[i + 1, j, k - 1, iby]) - @inbounds(u_arr[i - 1, j, k - 1, iby])) + (@inbounds(u_arr[i + 1, j, k, iby]) - @inbounds(u_arr[i - 1, j, k, iby]))) * ix_n : z0
            dBx_dy = ax2 ? ((@inbounds(u_arr[i, j + 1, k - 1, ibx]) - @inbounds(u_arr[i, j - 1, k - 1, ibx])) + (@inbounds(u_arr[i, j + 1, k, ibx]) - @inbounds(u_arr[i, j - 1, k, ibx]))) * iy_n : z0
        end

        jx = dBz_dy - dBy_dz
        jy = dBx_dz - dBz_dx
        jz = dBy_dx - dBx_dy

        Ex = z0; Ey = z0; Ez = z0
        cw = z0
        if add_hall
            b0 = if b0_entries !== nothing
                b0_arr = @inbounds b0_entries[fab_idx].arr
                @inbounds (b0_arr[i, j, k, 1], b0_arr[i, j, k, 2], b0_arr[i, j, k, 3])
            elseif UseB0
                xyz = LF._face_center_coords(plo, dx, i, j, k, Dir)
                LF.eval_b0(phys, xyz[1], xyz[2], xyz[3])
            else
                (z0, z0, z0)
            end
            fbx = b1x + b0[1]
            fby = b1y + b0[2]
            fbz = b1z + b0[3]
            coeff_h = di / rho_f
            Ex += coeff_h * (jy * fbz - jz * fby)
            Ey += coeff_h * (jz * fbx - jx * fbz)
            Ez += coeff_h * (jx * fby - jy * fbx)
            bmag = sqrt(fbx * fbx + fby * fby + fbz * fbz)
            cw = coeff_h * bmag * pi_inv_dx_d
        end

        if add_resist
            jmag = sqrt(jx * jx + jy * jy + jz * jz)
            eta_f = LF.eval_resistivity(rmodel, rho_f, p_f, jmag)
            Ex += eta_f * jx
            Ey += eta_f * jy
            Ez += eta_f * jz
        end

        dfbx = z0; dfby = z0; dfbz = z0
        if Dir == 1
            by_wL, by_wR = cw > z0 ? LF.reconstruct(mc_lim, @inbounds(u_arr[i - 2, j, k, iby]), b1yL, b1yR, @inbounds(u_arr[i + 1, j, k, iby]), mc_beta) : (z0, z0)
            bz_wL, bz_wR = cw > z0 ? LF.reconstruct(mc_lim, @inbounds(u_arr[i - 2, j, k, ibz]), b1zL, b1zR, @inbounds(u_arr[i + 1, j, k, ibz]), mc_beta) : (z0, z0)
            dfby = -Ez - half * cw * (by_wR - by_wL)
            dfbz = Ey - half * cw * (bz_wR - bz_wL)
            @inbounds f_arr[i, j, k, iby] += dfby
            @inbounds f_arr[i, j, k, ibz] += dfbz
        elseif Dir == 2
            bx_wL, bx_wR = cw > z0 ? LF.reconstruct(mc_lim, @inbounds(u_arr[i, j - 2, k, ibx]), b1xL, b1xR, @inbounds(u_arr[i, j + 1, k, ibx]), mc_beta) : (z0, z0)
            bz_wL, bz_wR = cw > z0 ? LF.reconstruct(mc_lim, @inbounds(u_arr[i, j - 2, k, ibz]), b1zL, b1zR, @inbounds(u_arr[i, j + 1, k, ibz]), mc_beta) : (z0, z0)
            dfbx = Ez - half * cw * (bx_wR - bx_wL)
            dfbz = -Ex - half * cw * (bz_wR - bz_wL)
            @inbounds f_arr[i, j, k, ibx] += dfbx
            @inbounds f_arr[i, j, k, ibz] += dfbz
        else
            bx_wL, bx_wR = cw > z0 ? LF.reconstruct(mc_lim, @inbounds(u_arr[i, j, k - 2, ibx]), b1xL, b1xR, @inbounds(u_arr[i, j, k + 1, ibx]), mc_beta) : (z0, z0)
            by_wL, by_wR = cw > z0 ? LF.reconstruct(mc_lim, @inbounds(u_arr[i, j, k - 2, iby]), b1yL, b1yR, @inbounds(u_arr[i, j, k + 1, iby]), mc_beta) : (z0, z0)
            dfbx = -Ey - half * cw * (bx_wR - bx_wL)
            dfby = Ex - half * cw * (by_wR - by_wL)
            @inbounds f_arr[i, j, k, ibx] += dfbx
            @inbounds f_arr[i, j, k, iby] += dfby
        end

        if is_conserv
            @inbounds f_arr[i, j, k, ien] += dfbx * b1x + dfby * b1y + dfbz * b1z
        end
        if cw > z0 && cw > @inbounds f_arr[i, j, k, icm]
            @inbounds f_arr[i, j, k, icm] = cw
        end
    end
end

function _launch_hall_dir!(
        backend, f_desc, u_desc, b0_entries,
        plo, dx, inv_dx, active, phys, add_hall, add_resist, vdir::Val{Dir},
    )::Nothing where {Dir}
    n_fabs = f_desc.n_fabs
    n_fabs == 0 && return nothing
    mx, my, mz = Int.(f_desc.max_valid_dims)
    (mx == 0 || my == 0 || mz == 0) && return nothing
    mzf = mz * n_fabs
    wg = _choose_wg(mx, my, mzf; max_threads = 128)
    _hall_resist_dir_kernel!(backend)(
        f_desc.entries, u_desc.entries, b0_entries,
        mz, plo, dx, inv_dx, active, phys, add_hall, add_resist, vdir;
        ndrange = (mx, my, mzf), workgroupsize = wg,
    )
    return nothing
end

function LF._gpu_add_hall_resistive_fluxes_level!(solver::LF.FluidSolver, lev::Int)::Nothing
    cache = _get_gpu_cache(solver)
    l = lev + 1
    phys = solver.phys
    add_hall = phys.use_hall
    add_resist = !solver.solver_cfg.use_semi_implicit && LF.has_resistivity(phys.resistivity_model)
    (add_hall || add_resist) || return nothing

    u_desc = cache.u_new[l]
    flx_descs = cache.fluxes[l]
    plo = _AMREX_FT.(AMReX.prob_lo(solver.grid, lev))
    dx = _AMREX_FT.(AMReX.cell_size(solver.grid, lev))
    inv_dx = _AMREX_FT.(AMReX.inv_cell_size(solver.grid, lev))
    active = solver.grid.active_dirs
    tab_b0 = _needs_tabulated_b0(phys)

    for (d, vdir) in ((1, Val(1)), (2, Val(2)), (3, Val(3)))
        active[d] || continue
        b0_entries = tab_b0 ? cache.b0_face_descs[l][d].entries : nothing
        _launch_hall_dir!(
            cache.backend, flx_descs[d], u_desc, b0_entries,
            plo, dx, inv_dx, active, cache.phys_dev, add_hall, add_resist, vdir,
        )
    end
    return nothing
end

@kernel function _correct_electron_fluid_kernel!(
        u_entries,
        @Const(cs_entries),
        @Const(b0_entries),
        @Const(max_nz::Int),
        @Const(plo::NTuple{3, FT}),
        @Const(dx::NTuple{3, FT}),
        @Const(inv_dx::NTuple{3, FT}),
        @Const(active::NTuple{3, Bool}),
        phys,
        @Const(q_over_m::NTuple{NF, FT}),
        @Const(rho_floor::FT),
        @Const(qm_e::FT),
        @Const(correct_efield::Bool),
        @Const(has_body::Bool),
        @Const(electron_fluid::Int),
        ::Val{Eq},
        ::Val{NF},
    ) where {FT <: AbstractFloat, Eq, NF}
    tx, ty, zf = @index(Global, NTuple)
    fab_idx = (zf - 1) ÷ max_nz + 1
    tz = (zf - 1) % max_nz + 1

    ue = @inbounds u_entries[fab_idx]
    if tx <= Int(ue.valid_dims[1]) && ty <= Int(ue.valid_dims[2]) && tz <= Int(ue.valid_dims[3])
        i = Int(ue.valid_lo[1]) + tx - 1
        j = Int(ue.valid_lo[2]) + ty - 1
        k = Int(ue.valid_lo[3]) + tz - 1

        if has_body
            cs_arr = @inbounds cs_entries[fab_idx].arr
            if Bit.is_body(@inbounds cs_arr[i, j, k, 1])
                return nothing
            end
        end

        arr = ue.arr
        half = FT(0.5)
        z0 = zero(FT)
        tiny = FT === Float64 ? 1.0e-30 : FT(1.0e-20)
        dBz_dy = active[2] ? half * (@inbounds(arr[i, j + 1, k, LF.iBz(Eq)]) - @inbounds(arr[i, j - 1, k, LF.iBz(Eq)])) * inv_dx[2] : z0
        dBy_dz = active[3] ? half * (@inbounds(arr[i, j, k + 1, LF.iBy(Eq)]) - @inbounds(arr[i, j, k - 1, LF.iBy(Eq)])) * inv_dx[3] : z0
        dBx_dz = active[3] ? half * (@inbounds(arr[i, j, k + 1, LF.iBx(Eq)]) - @inbounds(arr[i, j, k - 1, LF.iBx(Eq)])) * inv_dx[3] : z0
        dBz_dx = active[1] ? half * (@inbounds(arr[i + 1, j, k, LF.iBz(Eq)]) - @inbounds(arr[i - 1, j, k, LF.iBz(Eq)])) * inv_dx[1] : z0
        dBy_dx = active[1] ? half * (@inbounds(arr[i + 1, j, k, LF.iBy(Eq)]) - @inbounds(arr[i - 1, j, k, LF.iBy(Eq)])) * inv_dx[1] : z0
        dBx_dy = active[2] ? half * (@inbounds(arr[i, j + 1, k, LF.iBx(Eq)]) - @inbounds(arr[i, j - 1, k, LF.iBx(Eq)])) * inv_dx[2] : z0

        jx = dBz_dy - dBy_dz
        jy = dBx_dz - dBz_dx
        jz = dBy_dx - dBx_dy

        rho_q_ion = z0
        j_ion_x = z0; j_ion_y = z0; j_ion_z = z0
        @inbounds for f in 1:NF
            f == electron_fluid && continue
            qm_f = q_over_m[f]
            rho_q_ion += qm_f * arr[i, j, k, LF.iFluidRho(Eq, f)]
            j_ion_x += qm_f * arr[i, j, k, LF.iFluidMx(Eq, f)]
            j_ion_y += qm_f * arr[i, j, k, LF.iFluidMy(Eq, f)]
            j_ion_z += qm_f * arr[i, j, k, LF.iFluidMz(Eq, f)]
        end
        inv_rq = one(FT) / max(tiny, rho_q_ion)
        ue_x = (j_ion_x - jx) * inv_rq
        ue_y = (j_ion_y - jy) * inv_rq
        ue_z = (j_ion_z - jz) * inv_rq

        rho_e = max(rho_floor, -rho_q_ion / qm_e)
        @inbounds begin
            arr[i, j, k, LF.iFluidRho(Eq, electron_fluid)] = rho_e
            arr[i, j, k, LF.iFluidMx(Eq, electron_fluid)] = rho_e * ue_x
            arr[i, j, k, LF.iFluidMy(Eq, electron_fluid)] = rho_e * ue_y
            arr[i, j, k, LF.iFluidMz(Eq, electron_fluid)] = rho_e * ue_z
            if correct_efield
                b0 = if b0_entries !== nothing
                    b0_arr = b0_entries[fab_idx].arr
                    (b0_arr[i, j, k, 1], b0_arr[i, j, k, 2], b0_arr[i, j, k, 3])
                elseif LF.has_b0(phys)
                    xc, yc, zc = LF.cell_center(plo, dx, i, j, k)
                    LF.eval_b0(phys, xc, yc, zc)
                else
                    (z0, z0, z0)
                end
                bx = arr[i, j, k, LF.iBx(Eq)] + b0[1]
                by = arr[i, j, k, LF.iBy(Eq)] + b0[2]
                bz = arr[i, j, k, LF.iBz(Eq)] + b0[3]
                arr[i, j, k, LF.iEx(Eq)] = -(ue_y * bz - ue_z * by)
                arr[i, j, k, LF.iEy(Eq)] = -(ue_z * bx - ue_x * bz)
                arr[i, j, k, LF.iEz(Eq)] = -(ue_x * by - ue_y * bx)
            end
        end
    end
end

function LF._gpu_correct_electron_fluid!(
        solver::LF.FluidSolver{Eq}, correct_efield::Bool, electron_fluid::Int,
    )::Nothing where {Eq}
    cache = _get_gpu_cache(solver)
    nf = LF.nfluid(Eq)
    phys = solver.phys
    qm_e = _AMREX_FT(phys.q_over_m[electron_fluid])
    q_over_m = NTuple{nf, _AMREX_FT}(ntuple(f -> _AMREX_FT(phys.q_over_m[f]), Val(nf)))
    rho_floor = _AMREX_FT(phys.rho_min > 0.0 ? phys.rho_min : (_AMREX_FT === Float64 ? 1.0e-30 : 1.0e-20))
    active = solver.grid.active_dirs
    tab_b0 = _needs_tabulated_b0(phys)
    has_body = solver.grid.config.use_body
    for lev in 0:(LF.n_levels(solver.grid) - 1)
        l = lev + 1
        plo = _AMREX_FT.(AMReX.prob_lo(solver.grid, lev))
        dx = _AMREX_FT.(AMReX.cell_size(solver.grid, lev))
        inv_dx = _AMREX_FT.(AMReX.inv_cell_size(solver.grid, lev))
        u_desc = cache.u_new[l]
        cs_desc = cache.cs[l]
        b0_entries = tab_b0 ? cache.b0_cell_descs[l].entries : nothing
        n_fabs = u_desc.n_fabs
        n_fabs == 0 && continue
        mx, my, mz = Int.(u_desc.max_valid_dims)
        (mx == 0 || my == 0 || mz == 0) && continue
        mzf = mz * n_fabs
        wg = _choose_wg(mx, my, mzf; max_threads = 256)
        _correct_electron_fluid_kernel!(cache.backend)(
            u_desc.entries, cs_desc.entries, b0_entries, mz, plo, dx, inv_dx, active,
            cache.phys_dev, q_over_m, rho_floor, qm_e,
            correct_efield, has_body, electron_fluid, Val(Eq), Val(nf);
            ndrange = (mx, my, mzf), workgroupsize = wg,
        )
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Subcycling Reflux Kernels
# ------------------------------------------------------------------------------

@kernel function _reflux_pack_mhd_kernel!(
        c_entries, @Const(u_entries), @Const(b0_entries),
        @Const(max_nz::Int), @Const(plo::NTuple{3, FT}), @Const(dx::NTuple{3, FT}),
        phys, @Const(use_boris::Bool), @Const(use_b0_flag::Bool),
        ::Val{Eq}, ::Val{NV},
    ) where {FT <: AbstractFloat, Eq, NV}
    tx, ty, zf = @index(Global, NTuple)
    fab_idx = (zf - 1) ÷ max_nz + 1
    tz = (zf - 1) % max_nz + 1

    ue = @inbounds u_entries[fab_idx]
    if tx <= Int(ue.valid_dims[1]) && ty <= Int(ue.valid_dims[2]) && tz <= Int(ue.valid_dims[3])
        i = Int(ue.valid_lo[1]) + tx - 1
        j = Int(ue.valid_lo[2]) + ty - 1
        k = Int(ue.valid_lo[3]) + tz - 1

        u_arr = ue.arr
        c_arr = @inbounds c_entries[fab_idx].arr
        @inbounds for n in 1:NV
            c_arr[i, j, k, n] = u_arr[i, j, k, n]
        end
        z0 = zero(FT)
        half = FT(0.5)
        tiny = FT === Float64 ? 1.0e-30 : FT(1.0e-20)
        rho = max(tiny, @inbounds u_arr[i, j, k, LF.iRho(Eq)])
        mx = @inbounds u_arr[i, j, k, LF.iRhoUx(Eq)]
        my = @inbounds u_arr[i, j, k, LF.iRhoUy(Eq)]
        mz = @inbounds u_arr[i, j, k, LF.iRhoUz(Eq)]
        bx = @inbounds u_arr[i, j, k, LF.iBx(Eq)]
        by = @inbounds u_arr[i, j, k, LF.iBy(Eq)]
        bz = @inbounds u_arr[i, j, k, LF.iBz(Eq)]
        e = phys.inv_gamma_m1 * @inbounds(u_arr[i, j, k, LF.iP(Eq)]) +
            half * (mx * mx + my * my + mz * mz) / rho +
            half * (bx * bx + by * by + bz * bz)
        if LF.use_pe(Eq) && phys.use_electron_energy
            e += phys.inv_gamma_e_m1 * @inbounds(u_arr[i, j, k, LF.iPe(Eq)])
        end
        @inbounds c_arr[i, j, k, LF.iEnergy(Eq)] = e
        if use_boris
            b0 = if b0_entries !== nothing
                b0_arr = @inbounds b0_entries[fab_idx].arr
                @inbounds (b0_arr[i, j, k, 1], b0_arr[i, j, k, 2], b0_arr[i, j, k, 3])
            elseif use_b0_flag
                LF.eval_b0(phys, LF.cell_center(plo, dx, i, j, k)...)
            else
                (z0, z0, z0)
            end
            fbx = bx + b0[1]; fby = by + b0[2]; fbz = bz + b0[3]
            g2 = one(FT) + ((fbx * fbx + fby * fby + fbz * fbz) / rho) * phys.inv_clight2
            @inbounds c_arr[i, j, k, LF.iRhoUx(Eq)] = mx * g2
            @inbounds c_arr[i, j, k, LF.iRhoUy(Eq)] = my * g2
            @inbounds c_arr[i, j, k, LF.iRhoUz(Eq)] = mz * g2
        end
    end
end

@kernel function _reflux_unpack_mhd_kernel!(
        u_entries, @Const(c_entries), @Const(b0_entries),
        @Const(max_nz::Int), @Const(plo::NTuple{3, FT}), @Const(dx::NTuple{3, FT}),
        phys, @Const(use_boris::Bool), @Const(use_b0_flag::Bool),
        ::Val{Eq}, ::Val{NV},
    ) where {FT <: AbstractFloat, Eq, NV}
    tx, ty, zf = @index(Global, NTuple)
    fab_idx = (zf - 1) ÷ max_nz + 1
    tz = (zf - 1) % max_nz + 1

    ue = @inbounds u_entries[fab_idx]
    if tx <= Int(ue.valid_dims[1]) && ty <= Int(ue.valid_dims[2]) && tz <= Int(ue.valid_dims[3])
        i = Int(ue.valid_lo[1]) + tx - 1
        j = Int(ue.valid_lo[2]) + ty - 1
        k = Int(ue.valid_lo[3]) + tz - 1

        u_arr = ue.arr
        c_arr = @inbounds c_entries[fab_idx].arr
        ip = LF.iP(Eq)
        @inbounds for n in 1:NV
            n == ip && continue
            u_arr[i, j, k, n] = c_arr[i, j, k, n]
        end
        z0 = zero(FT)
        half = FT(0.5)
        tiny = FT === Float64 ? 1.0e-30 : FT(1.0e-20)
        rho = max(tiny, @inbounds c_arr[i, j, k, LF.iRho(Eq)])
        bx = @inbounds c_arr[i, j, k, LF.iBx(Eq)]
        by = @inbounds c_arr[i, j, k, LF.iBy(Eq)]
        bz = @inbounds c_arr[i, j, k, LF.iBz(Eq)]
        mx = @inbounds c_arr[i, j, k, LF.iRhoUx(Eq)]
        my = @inbounds c_arr[i, j, k, LF.iRhoUy(Eq)]
        mz = @inbounds c_arr[i, j, k, LF.iRhoUz(Eq)]
        if use_boris
            b0 = if b0_entries !== nothing
                b0_arr = @inbounds b0_entries[fab_idx].arr
                @inbounds (b0_arr[i, j, k, 1], b0_arr[i, j, k, 2], b0_arr[i, j, k, 3])
            elseif use_b0_flag
                LF.eval_b0(phys, LF.cell_center(plo, dx, i, j, k)...)
            else
                (z0, z0, z0)
            end
            fbx = bx + b0[1]; fby = by + b0[2]; fbz = bz + b0[3]
            inv_g2 = one(FT) / (one(FT) + ((fbx * fbx + fby * fby + fbz * fbz) / rho) * phys.inv_clight2)
            mx *= inv_g2; my *= inv_g2; mz *= inv_g2
            @inbounds u_arr[i, j, k, LF.iRhoUx(Eq)] = mx
            @inbounds u_arr[i, j, k, LF.iRhoUy(Eq)] = my
            @inbounds u_arr[i, j, k, LF.iRhoUz(Eq)] = mz
        end
        if phys.use_non_conservative
            @inbounds u_arr[i, j, k, ip] = c_arr[i, j, k, ip]
        else
            e_int = @inbounds(c_arr[i, j, k, LF.iEnergy(Eq)]) -
                half * (mx * mx + my * my + mz * mz) / rho -
                half * (bx * bx + by * by + bz * bz)
            if LF.use_pe(Eq) && phys.use_electron_energy
                e_int -= phys.inv_gamma_e_m1 * @inbounds(c_arr[i, j, k, LF.iPe(Eq)])
            end
            p_new = phys.gamma_m1 * e_int
            if phys.p_min >= z0
                p_new = max(phys.p_min, p_new)
            end
            @inbounds u_arr[i, j, k, ip] = p_new
        end
    end
end

function _gpu_reflux_mhd!(solver::LF.FluidSolver{Eq}, lev::Int)::Nothing where {Eq}
    cache = _get_gpu_cache(solver)
    l = lev + 1
    nv = LF.nvar(Eq)
    nf = LF.nflux(Eq)
    phys = solver.phys
    u_desc = cache.u_new[l]
    n_fabs = u_desc.n_fabs
    n_fabs == 0 && return nothing
    mx, my, mz = Int.(u_desc.max_valid_dims)
    (mx == 0 || my == 0 || mz == 0) && return nothing

    use_boris = phys.use_boris_simple
    use_b0_flag = use_boris && LF.has_b0(phys)
    tab_b0 = _needs_tabulated_b0(phys)
    b0_entries = (use_b0_flag && tab_b0) ? cache.b0_cell_descs[l].entries : nothing
    z0 = zero(_AMREX_FT)
    o1 = one(_AMREX_FT)
    plo = use_b0_flag ? _AMREX_FT.(AMReX.prob_lo(solver.grid, lev)) : (z0, z0, z0)
    dx = use_b0_flag ? _AMREX_FT.(AMReX.cell_size(solver.grid, lev)) : (o1, o1, o1)
    mzf = mz * n_fabs
    wg = _choose_wg(mx, my, mzf; max_threads = 256)

    LF.with_scratch_mf!(solver.scratch_pool, solver.grid, lev, nf, 0; init_val = 0.0) do cons_mf
        c_desc = _get_desc(cons_mf)
        _reflux_pack_mhd_kernel!(cache.backend)(
            c_desc.entries, u_desc.entries, b0_entries,
            mz, plo, dx, cache.phys_dev, use_boris, use_b0_flag, Val(Eq), Val(nv);
            ndrange = (mx, my, mzf), workgroupsize = wg,
        )
        AMReX.reflux!(solver.flux_regs[l], cons_mf; srccomp = 0, destcomp = 0, numcomp = nf)
        _reflux_unpack_mhd_kernel!(cache.backend)(
            u_desc.entries, c_desc.entries, b0_entries,
            mz, plo, dx, cache.phys_dev, use_boris, use_b0_flag, Val(Eq), Val(nv);
            ndrange = (mx, my, mzf), workgroupsize = wg,
        )
    end
    return nothing
end

@kernel function _reflux_pack_56mom_kernel!(
        c_entries, @Const(u_entries), @Const(max_nz::Int),
        @Const(inv_gm1::NTuple{NF, FT}), ::Val{Eq}, ::Val{NV}, ::Val{NF},
    ) where {FT <: AbstractFloat, Eq, NV, NF}
    tx, ty, zf = @index(Global, NTuple)
    fab_idx = (zf - 1) ÷ max_nz + 1
    tz = (zf - 1) % max_nz + 1
    ue = @inbounds u_entries[fab_idx]
    if tx <= Int(ue.valid_dims[1]) && ty <= Int(ue.valid_dims[2]) && tz <= Int(ue.valid_dims[3])
        i = Int(ue.valid_lo[1]) + tx - 1; j = Int(ue.valid_lo[2]) + ty - 1; k = Int(ue.valid_lo[3]) + tz - 1
        u_arr = ue.arr; c_arr = @inbounds c_entries[fab_idx].arr
        @inbounds for n in 1:NV
            c_arr[i, j, k, n] = u_arr[i, j, k, n]
        end
        half = FT(0.5)
        tiny = FT === Float64 ? 1.0e-30 : FT(1.0e-20)
        @inbounds for f in 1:NF
            rho = max(tiny, u_arr[i, j, k, LF.iFluidRho(Eq, f)])
            mx = u_arr[i, j, k, LF.iFluidMx(Eq, f)]
            my = u_arr[i, j, k, LF.iFluidMy(Eq, f)]
            mz = u_arr[i, j, k, LF.iFluidMz(Eq, f)]
            p = u_arr[i, j, k, LF.iFluidP(Eq, f)]
            c_arr[i, j, k, NV + f] = inv_gm1[f] * p + half * (mx * mx + my * my + mz * mz) / rho
        end
    end
end

@kernel function _reflux_unpack_56mom_kernel!(
        u_entries, @Const(c_entries), @Const(max_nz::Int),
        @Const(gm1::NTuple{NF, FT}), @Const(rho_floor::FT), @Const(p_floor::FT),
        @Const(use_noncons::Bool), @Const(has_pe::Bool), @Const(pe_floor::FT),
        ::Val{Eq}, ::Val{NV}, ::Val{NF},
    ) where {FT <: AbstractFloat, Eq, NV, NF}
    tx, ty, zf = @index(Global, NTuple)
    fab_idx = (zf - 1) ÷ max_nz + 1
    tz = (zf - 1) % max_nz + 1
    ue = @inbounds u_entries[fab_idx]
    if tx <= Int(ue.valid_dims[1]) && ty <= Int(ue.valid_dims[2]) && tz <= Int(ue.valid_dims[3])
        i = Int(ue.valid_lo[1]) + tx - 1; j = Int(ue.valid_lo[2]) + ty - 1; k = Int(ue.valid_lo[3]) + tz - 1
        u_arr = ue.arr; c_arr = @inbounds c_entries[fab_idx].arr
        @inbounds for n in 1:NV
            u_arr[i, j, k, n] = c_arr[i, j, k, n]
        end
        half = FT(0.5)
        @inbounds for f in 1:NF
            rho = max(rho_floor, c_arr[i, j, k, LF.iFluidRho(Eq, f)])
            u_arr[i, j, k, LF.iFluidRho(Eq, f)] = rho
            if !use_noncons
                mx = c_arr[i, j, k, LF.iFluidMx(Eq, f)]
                my = c_arr[i, j, k, LF.iFluidMy(Eq, f)]
                mz = c_arr[i, j, k, LF.iFluidMz(Eq, f)]
                e_int = c_arr[i, j, k, NV + f] - half * (mx * mx + my * my + mz * mz) / rho
                p_new = max(p_floor, gm1[f] * e_int)
            else
                p_new = max(p_floor, c_arr[i, j, k, LF.iFluidP(Eq, f)])
            end
            u_arr[i, j, k, LF.iFluidP(Eq, f)] = p_new
            if Eq <: LF.SixMomentEq
                pp = c_arr[i, j, k, LF.iFluidPpar(Eq, f)]
                u_arr[i, j, k, LF.iFluidPpar(Eq, f)] = clamp(pp, p_floor, FT(3) * p_new - FT(2) * p_floor)
            end
        end
        if has_pe
            @inbounds u_arr[i, j, k, LF.iPe(Eq)] = max(pe_floor, c_arr[i, j, k, LF.iPe(Eq)])
        end
    end
end

@kernel function _reflux_pack_10mom_kernel!(
        c_entries, @Const(u_entries), @Const(max_nz::Int), @Const(tiny::FT),
        ::Val{Eq}, ::Val{NV}, ::Val{NF},
    ) where {FT <: AbstractFloat, Eq, NV, NF}
    tx, ty, zf = @index(Global, NTuple)
    fab_idx = (zf - 1) ÷ max_nz + 1
    tz = (zf - 1) % max_nz + 1
    ue = @inbounds u_entries[fab_idx]
    if tx <= Int(ue.valid_dims[1]) && ty <= Int(ue.valid_dims[2]) && tz <= Int(ue.valid_dims[3])
        i = Int(ue.valid_lo[1]) + tx - 1; j = Int(ue.valid_lo[2]) + ty - 1; k = Int(ue.valid_lo[3]) + tz - 1
        u_arr = ue.arr; c_arr = @inbounds c_entries[fab_idx].arr
        @inbounds for n in 1:NV
            c_arr[i, j, k, n] = u_arr[i, j, k, n]
        end
        @inbounds for f in 1:NF
            inv_r = one(FT) / max(tiny, u_arr[i, j, k, LF.iFluidRho(Eq, f)])
            mx = u_arr[i, j, k, LF.iFluidMx(Eq, f)]
            my = u_arr[i, j, k, LF.iFluidMy(Eq, f)]
            mz = u_arr[i, j, k, LF.iFluidMz(Eq, f)]
            c_arr[i, j, k, LF.iFluidPxx(Eq, f)] += mx * mx * inv_r
            c_arr[i, j, k, LF.iFluidPxy(Eq, f)] += mx * my * inv_r
            c_arr[i, j, k, LF.iFluidPxz(Eq, f)] += mx * mz * inv_r
            c_arr[i, j, k, LF.iFluidPyy(Eq, f)] += my * my * inv_r
            c_arr[i, j, k, LF.iFluidPyz(Eq, f)] += my * mz * inv_r
            c_arr[i, j, k, LF.iFluidPzz(Eq, f)] += mz * mz * inv_r
        end
    end
end

@kernel function _reflux_unpack_10mom_kernel!(
        u_entries, @Const(c_entries), @Const(max_nz::Int),
        @Const(rho_floor::FT), @Const(p_min::FT), ::Val{Eq}, ::Val{NV}, ::Val{NF},
    ) where {FT <: AbstractFloat, Eq, NV, NF}
    tx, ty, zf = @index(Global, NTuple)
    fab_idx = (zf - 1) ÷ max_nz + 1
    tz = (zf - 1) % max_nz + 1
    ue = @inbounds u_entries[fab_idx]
    if tx <= Int(ue.valid_dims[1]) && ty <= Int(ue.valid_dims[2]) && tz <= Int(ue.valid_dims[3])
        i = Int(ue.valid_lo[1]) + tx - 1; j = Int(ue.valid_lo[2]) + ty - 1; k = Int(ue.valid_lo[3]) + tz - 1
        u_arr = ue.arr; c_arr = @inbounds c_entries[fab_idx].arr
        @inbounds for n in 1:NV
            u_arr[i, j, k, n] = c_arr[i, j, k, n]
        end
        @inbounds for f in 1:NF
            rho = max(rho_floor, c_arr[i, j, k, LF.iFluidRho(Eq, f)])
            u_arr[i, j, k, LF.iFluidRho(Eq, f)] = rho
            inv_r = one(FT) / rho
            mx = c_arr[i, j, k, LF.iFluidMx(Eq, f)]
            my = c_arr[i, j, k, LF.iFluidMy(Eq, f)]
            mz = c_arr[i, j, k, LF.iFluidMz(Eq, f)]
            pxx = c_arr[i, j, k, LF.iFluidPxx(Eq, f)] - mx * mx * inv_r
            pxy = c_arr[i, j, k, LF.iFluidPxy(Eq, f)] - mx * my * inv_r
            pxz = c_arr[i, j, k, LF.iFluidPxz(Eq, f)] - mx * mz * inv_r
            pyy = c_arr[i, j, k, LF.iFluidPyy(Eq, f)] - my * my * inv_r
            pyz = c_arr[i, j, k, LF.iFluidPyz(Eq, f)] - my * mz * inv_r
            pzz = c_arr[i, j, k, LF.iFluidPzz(Eq, f)] - mz * mz * inv_r
            pxx, pxy, pxz, pyy, pyz, pzz, _ = LF._enforce_spd_pressure(pxx, pxy, pxz, pyy, pyz, pzz, p_min)
            u_arr[i, j, k, LF.iFluidPxx(Eq, f)] = pxx
            u_arr[i, j, k, LF.iFluidPxy(Eq, f)] = pxy
            u_arr[i, j, k, LF.iFluidPxz(Eq, f)] = pxz
            u_arr[i, j, k, LF.iFluidPyy(Eq, f)] = pyy
            u_arr[i, j, k, LF.iFluidPyz(Eq, f)] = pyz
            u_arr[i, j, k, LF.iFluidPzz(Eq, f)] = pzz
        end
    end
end

function LF._gpu_reflux_level!(solver::LF.FluidSolver{Eq}, lev::Int)::Nothing where {Eq}
    if Eq <: LF.AbstractSingleFluidMhd
        return _gpu_reflux_mhd!(solver, lev)
    end
    cache = _get_gpu_cache(solver)
    l = lev + 1
    nv = LF.nvar(Eq)
    nf = LF.nflux(Eq)
    n_fl = LF.nfluid(Eq)
    phys = solver.phys
    u_desc = cache.u_new[l]
    n_fabs = u_desc.n_fabs
    n_fabs == 0 && return nothing
    mx, my, mz = Int.(u_desc.max_valid_dims)
    (mx == 0 || my == 0 || mz == 0) && return nothing
    mzf = mz * n_fabs
    wg = _choose_wg(mx, my, mzf; max_threads = 256)
    tiny_f = _AMREX_FT === Float64 ? 1.0e-30 : _AMREX_FT(1.0e-20)

    if Eq <: LF.TenMomentEq
        rho_floor = phys.rho_min > 0.0 ? _AMREX_FT(phys.rho_min) : tiny_f
        LF.with_scratch_mf!(solver.scratch_pool, solver.grid, lev, nv, 0; init_val = 0.0) do cons_mf
            c_desc = _get_desc(cons_mf)
            _reflux_pack_10mom_kernel!(cache.backend)(
                c_desc.entries, u_desc.entries, mz, tiny_f, Val(Eq), Val(nv), Val(n_fl);
                ndrange = (mx, my, mzf), workgroupsize = wg,
            )
            AMReX.reflux!(solver.flux_regs[l], cons_mf; srccomp = 0, destcomp = 0, numcomp = nv)
            _reflux_unpack_10mom_kernel!(cache.backend)(
                u_desc.entries, c_desc.entries, mz, rho_floor, _AMREX_FT(phys.p_min), Val(Eq), Val(nv), Val(n_fl);
                ndrange = (mx, my, mzf), workgroupsize = wg,
            )
        end
    else
        inv_gm1 = NTuple{n_fl, _AMREX_FT}(ntuple(f -> _AMREX_FT(phys.inv_gamma_m1[f]), Val(n_fl)))
        gm1 = NTuple{n_fl, _AMREX_FT}(ntuple(f -> _AMREX_FT(phys.gamma_m1[f]), Val(n_fl)))
        rho_floor = phys.rho_min > 0.0 ? _AMREX_FT(phys.rho_min) : tiny_f
        p_floor = phys.p_min > 0.0 ? _AMREX_FT(phys.p_min) : tiny_f
        use_noncons = hasproperty(phys, :use_non_conservative) && phys.use_non_conservative
        has_pe = (Eq <: LF.MultiIonEq) && LF.use_pe(Eq)
        pe_floor = has_pe ? (phys.pe_min >= 0.0 ? _AMREX_FT(phys.pe_min) : tiny_f) : zero(_AMREX_FT)
        LF.with_scratch_mf!(solver.scratch_pool, solver.grid, lev, nf, 0; init_val = 0.0) do cons_mf
            c_desc = _get_desc(cons_mf)
            _reflux_pack_56mom_kernel!(cache.backend)(
                c_desc.entries, u_desc.entries, mz, inv_gm1, Val(Eq), Val(nv), Val(n_fl);
                ndrange = (mx, my, mzf), workgroupsize = wg,
            )
            AMReX.reflux!(solver.flux_regs[l], cons_mf; srccomp = 0, destcomp = 0, numcomp = nf)
            _reflux_unpack_56mom_kernel!(cache.backend)(
                u_desc.entries, c_desc.entries, mz, gm1, rho_floor, p_floor,
                use_noncons, has_pe, pe_floor, Val(Eq), Val(nv), Val(n_fl);
                ndrange = (mx, my, mzf), workgroupsize = wg,
            )
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# AMR Error Tagging GPU Kernel
# ------------------------------------------------------------------------------

@kernel function _amr_tag_kernel!(
        m_entries,
        @Const(u_entries),
        @Const(max_nz::Int),
        @Const(plo::NTuple{3, FT}),
        @Const(dx::NTuple{3, FT}),
        @Const(inv_2dx::FT), @Const(inv_2dy::FT), @Const(inv_2dz::FT),
        @Const(active::NTuple{3, Bool}),
        @Const(shapes_tup),
        @Const(gvars_tup::NTuple{NG, Int}),
        @Const(thresh::FT),
        @Const(do_grad::Bool),
        @Const(has_curl_b::Bool),
        @Const(bx_i::Int), @Const(by_i::Int), @Const(bz_i::Int),
        @Const(curl_b_thresh::FT),
        @Const(lohner_tup::NTuple{NL, Int}),
        @Const(has_lohner::Bool),
        @Const(lohner_thresh::FT),
        @Const(lohner_eps::FT),
    ) where {FT <: AbstractFloat, NG, NL}
    tx, ty, zf = @index(Global, NTuple)
    fab_idx = (zf - 1) ÷ max_nz + 1
    tz = (zf - 1) % max_nz + 1

    me = @inbounds m_entries[fab_idx]
    if tx <= Int(me.valid_dims[1]) && ty <= Int(me.valid_dims[2]) && tz <= Int(me.valid_dims[3])
        i = Int(me.valid_lo[1]) + tx - 1
        j = Int(me.valid_lo[2]) + ty - 1
        k = Int(me.valid_lo[3]) + tz - 1

        tagged = false
        if shapes_tup !== ()
            xc, yc, zc = LF.cell_center(plo, dx, i, j, k)
            for s in shapes_tup
                if LF.contains_point(s, xc, yc, zc)
                    tagged = true
                    break
                end
            end
        end

        uarr = @inbounds u_entries[fab_idx].arr
        z0 = zero(FT)
        two = FT(2)
        eps_g = FT === Float64 ? 1.0e-12 : FT(1.0e-6)
        tiny = FT === Float64 ? 1.0e-30 : FT(1.0e-20)
        if !tagged && do_grad
            @inbounds for gv in gvars_tup
                v0 = uarr[i, j, k, gv]
                denom = max(abs(v0), eps_g)
                gmax = z0
                active[1] && (gmax = max(gmax, abs(uarr[i + 1, j, k, gv] - uarr[i - 1, j, k, gv]) / (two * denom)))
                active[2] && (gmax = max(gmax, abs(uarr[i, j + 1, k, gv] - uarr[i, j - 1, k, gv]) / (two * denom)))
                active[3] && (gmax = max(gmax, abs(uarr[i, j, k + 1, gv] - uarr[i, j, k - 1, gv]) / (two * denom)))
                if gmax >= thresh
                    tagged = true
                    break
                end
            end
        end

        if !tagged && has_curl_b
            @inbounds begin
                dBz_dy = active[2] ? (uarr[i, j + 1, k, bz_i] - uarr[i, j - 1, k, bz_i]) * inv_2dy : z0
                dBy_dz = active[3] ? (uarr[i, j, k + 1, by_i] - uarr[i, j, k - 1, by_i]) * inv_2dz : z0
                dBx_dz = active[3] ? (uarr[i, j, k + 1, bx_i] - uarr[i, j, k - 1, bx_i]) * inv_2dz : z0
                dBz_dx = active[1] ? (uarr[i + 1, j, k, bz_i] - uarr[i - 1, j, k, bz_i]) * inv_2dx : z0
                dBy_dx = active[1] ? (uarr[i + 1, j, k, by_i] - uarr[i - 1, j, k, by_i]) * inv_2dx : z0
                dBx_dy = active[2] ? (uarr[i, j + 1, k, bx_i] - uarr[i, j - 1, k, bx_i]) * inv_2dy : z0
                jmag = hypot(dBz_dy - dBy_dz, dBx_dz - dBz_dx, dBy_dx - dBx_dy)
                jmag >= curl_b_thresh && (tagged = true)
            end
        end

        if !tagged && has_lohner
            @inbounds for lv in lohner_tup
                uc = uarr[i, j, k, lv]
                num2 = z0; den2 = z0
                if active[1]
                    up = uarr[i + 1, j, k, lv]; um = uarr[i - 1, j, k, lv]
                    num2 += (up - two * uc + um)^2
                    den2 += (abs(up - uc) + abs(uc - um) + lohner_eps * (abs(up) + two * abs(uc) + abs(um)))^2
                end
                if active[2]
                    up = uarr[i, j + 1, k, lv]; um = uarr[i, j - 1, k, lv]
                    num2 += (up - two * uc + um)^2
                    den2 += (abs(up - uc) + abs(uc - um) + lohner_eps * (abs(up) + two * abs(uc) + abs(um)))^2
                end
                if active[3]
                    up = uarr[i, j, k + 1, lv]; um = uarr[i, j, k - 1, lv]
                    num2 += (up - two * uc + um)^2
                    den2 += (abs(up - uc) + abs(uc - um) + lohner_eps * (abs(up) + two * abs(uc) + abs(um)))^2
                end
                chi = den2 > tiny ? sqrt(num2 / den2) : z0
                if chi >= lohner_thresh
                    tagged = true
                    break
                end
            end
        end

        if tagged
            @inbounds me.arr[i, j, k, 1] = Int32(1)
        end
    end
end

function LF._gpu_amr_build_tag_masks!(
        solver::LF.FluidSolver{Eq}, old_states::Vector{AMReX.JlMultiFabAllocated}, old_nlev::Int,
    )::Vector{AMReX.JliMultiFabAllocated} where {Eq}
    grid = solver.grid
    n_mask = min(old_nlev, AMReX.max_level(grid))
    masks = Vector{AMReX.JliMultiFabAllocated}(undef, n_mask)
    cache = _get_gpu_cache(solver)

    nv_eq = LF.nvar(Eq)
    gvar = clamp(solver.amr_cfg.grad_var, 1, nv_eq)
    gvars_vec = isempty(solver.amr_cfg.grad_vars) ? Int[gvar] : Int[clamp(v, 1, nv_eq) for v in solver.amr_cfg.grad_vars]
    gvars_tup = Tuple(gvars_vec)
    thresh = _AMREX_FT(solver.amr_cfg.grad_threshold)
    do_grad = solver.amr_cfg.grad_threshold > 0.0
    curl_b_thresh = _AMREX_FT(solver.amr_cfg.curl_b_threshold)
    has_curl_b = LF.use_b(Eq) && solver.amr_cfg.curl_b_threshold > 0.0
    bx_i = LF.use_b(Eq) ? LF.iBx(Eq) : 1
    by_i = LF.use_b(Eq) ? LF.iBy(Eq) : 1
    bz_i = LF.use_b(Eq) ? LF.iBz(Eq) : 1

    lohner_vec = Int[clamp(v, 1, nv_eq) for v in solver.amr_cfg.lohner_vars]
    lohner_tup = Tuple(lohner_vec)
    lohner_thresh = _AMREX_FT(solver.amr_cfg.lohner_threshold)
    lohner_eps = _AMREX_FT(solver.amr_cfg.lohner_eps)
    has_lohner = !isempty(lohner_vec) && solver.amr_cfg.lohner_threshold > 0.0

    shapes = solver.amr_cfg.refine_shapes
    shapes_isbits = length(shapes) <= 16 && all(s -> isbitstype(typeof(s)), shapes)
    shapes_tup = shapes_isbits ? Tuple(shapes) : ()
    active = grid.active_dirs

    for lev in 0:(n_mask - 1)
        m_mf = LF.allocate_cell_imf(grid, lev, 1, 0; init_val = Int32(0))
        masks[lev + 1] = m_mf
        m_desc = _get_desc(m_mf)
        u_desc = _get_desc(old_states[lev + 1])
        n_fabs = m_desc.n_fabs
        n_fabs == 0 && continue
        mx, my, mz = Int.(m_desc.max_valid_dims)
        (mx == 0 || my == 0 || mz == 0) && continue

        plo = _AMREX_FT.(AMReX.prob_lo(grid, lev))
        dx = _AMREX_FT.(AMReX.cell_size(grid, lev))
        inv_2dx = active[1] ? _AMREX_FT(0.5) / dx[1] : zero(_AMREX_FT)
        inv_2dy = active[2] ? _AMREX_FT(0.5) / dx[2] : zero(_AMREX_FT)
        inv_2dz = active[3] ? _AMREX_FT(0.5) / dx[3] : zero(_AMREX_FT)
        mzf = mz * n_fabs
        wg = _choose_wg(mx, my, mzf; max_threads = 256)

        _amr_tag_kernel!(cache.backend)(
            m_desc.entries, u_desc.entries, mz, plo, dx,
            inv_2dx, inv_2dy, inv_2dz, active, shapes_tup,
            gvars_tup, thresh, do_grad,
            has_curl_b, bx_i, by_i, bz_i, curl_b_thresh,
            lohner_tup, has_lohner, lohner_thresh, lohner_eps;
            ndrange = (mx, my, mzf), workgroupsize = wg,
        )

        # Host fallback ONLY if user provided non-isbits/many refine shapes
        if !shapes_isbits && !isempty(shapes)
            AMReX.sync_julia_stream!()
            hm = AMReX.pinned_imultifab(m_mf)
            AMReX.copy_mf_to_host!(hm, m_mf; nghost = Int32(0))
            AMReX.each_fab(hm; tiling = false) do _, vbx, tarr
                rx, ry, rz = AMReX.bounds(vbx)
                @inbounds for k in rz, j in ry, i in rx
                    xc, yc, zc = LF.cell_center(plo, dx, i, j, k)
                    for s in shapes
                        if LF.contains_point(s, xc, yc, zc)
                            tarr[i, j, k, 1] = Int32(1)
                            break
                        end
                    end
                end
            end
            AMReX.copy_mf_to_device!(m_mf, hm; nghost = Int32(0))
        end
    end
    return masks
end
