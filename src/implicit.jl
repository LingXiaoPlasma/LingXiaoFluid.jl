# Matrix-Free Fully Implicit & Part-Implicit Newton-Krylov Solver (BDF1 / BDF2 + Block-ILU(0))

struct _BiluFabData
    nx::Int
    ny::Int
    nz::Int
    mask::Array{Bool, 3}
    active_dof::Array{Int, 3}
    n_active::Int
    d_inv::Array{Float64, 3}
    lx::Array{Float64, 3}
    ly::Array{Float64, 3}
    lz::Array{Float64, 3}
    ux::Array{Float64, 3}
    uy::Array{Float64, 3}
    uz::Array{Float64, 3}
end

function _count_masked_cells(cs_mf::AMReX.JliMultiFab, mask_mf::AMReX.JliMultiFab)::Int
    cnt = Ref(0)
    AMReX.each_fab(mask_mf; tiling = false) do mfi, vbx, m_arr
        cs_arr = AMReX.iarray4(cs_mf, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            (Bit.is_true_leaf(cs_arr[i, j, k, 1]) && m_arr[i, j, k, 1] != Int32(0)) && (cnt[] += 1)
        end
    end
    return cnt[]
end

function _pack_state_masked_fab!(
        vec_data::AbstractVector{Float64}, arr, cs_arr, m_arr,
        rx::UnitRange{Int}, ry::UnitRange{Int}, rz::UnitRange{Int},
        ::Val{NV}, idx::Int,
    )::Int where {NV}
    @inbounds for k in rz, j in ry, i in rx
        if Bit.is_true_leaf(cs_arr[i, j, k, 1]) && m_arr[i, j, k, 1] != Int32(0)
            for n in 1:NV
                vec_data[idx + n] = arr[i, j, k, n]
            end
            idx += NV
        end
    end
    return idx
end

function _unpack_state_masked_fab!(
        arr, cs_arr, m_arr, vec_data::AbstractVector{Float64},
        rx::UnitRange{Int}, ry::UnitRange{Int}, rz::UnitRange{Int},
        ::Val{NV}, idx::Int,
    )::Int where {NV}
    @inbounds for k in rz, j in ry, i in rx
        if Bit.is_true_leaf(cs_arr[i, j, k, 1]) && m_arr[i, j, k, 1] != Int32(0)
            for n in 1:NV
                arr[i, j, k, n] = vec_data[idx + n]
            end
            idx += NV
        end
    end
    return idx
end

function _build_part_implicit_masks(solver::FluidSolver{Eq}, dt::Float64) where {Eq}
    grid = solver.grid
    nlev = n_levels(grid)
    nv = nvar(Eq)
    nv_val = Val(nv)
    active = grid.active_dirs
    cfl_lim = solver.solver_cfg.cfl
    imp_fn = solver.solver_cfg.implicit_fn
    use_part = solver.solver_cfg.use_part_implicit
    phys = solver.phys

    mask_mfs = Vector{AMReX.JliMultiFabAllocated}(undef, nlev)
    n_impl_ref = Ref(0)
    n_total_ref = Ref(0)

    for lev in 0:(nlev - 1)
        m_mf = allocate_cell_imf(grid, lev, 1, 0; init_val = Int32(0))
        u_mf = solver.state_new[lev + 1]
        cs_mf = grid.cell_status[lev + 1]
        plo = AMReX.prob_lo(grid, lev)
        dx = AMReX.cell_size(grid, lev)
        inv_dx = AMReX.inv_cell_size(grid, lev)

        AMReX.each_fab(m_mf; tiling = false) do mfi, vbx, m_arr
            u_arr = AMReX.array4(u_mf, mfi)
            cs_arr = AMReX.iarray4(cs_mf, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            ni = 0
            nt = 0
            @inbounds for k in rz, j in ry, i in rx
                Bit.is_true_leaf(cs_arr[i, j, k, 1]) || continue
                nt += 1
                is_imp = if !use_part
                    true
                elseif imp_fn !== nothing
                    xc, yc, zc = cell_center(plo, dx, i, j, k)
                    Bool(imp_fn(xc, yc, zc))
                else
                    uc = _load_svec(u_arr, i, j, k, nv_val)
                    _cell_wave_rate(phys, uc, plo, dx, inv_dx, active, i, j, k) * dt > cfl_lim
                end
                if is_imp
                    m_arr[i, j, k, 1] = Int32(1)
                    ni += 1
                end
            end
            n_impl_ref[] += ni
            n_total_ref[] += nt
        end
        mask_mfs[lev + 1] = m_mf
    end

    n_impl_global = Int(AMReX.parallel_reduce_sum_long(Int64(n_impl_ref[])))
    n_total_global = Int(AMReX.parallel_reduce_sum_long(Int64(n_total_ref[])))
    return mask_mfs, n_impl_global, n_total_global
end

function _explicit_step_unmasked!(
        solver::FluidSolver{Eq}, mask_mfs::Vector{AMReX.JliMultiFabAllocated}, dt::Float64,
    ) where {Eq}
    nlev = n_levels(solver.grid)
    nv = nvar(Eq)
    nv_val = Val(nv)
    nf_val = Val(nflux(Eq))
    nfc_val = Val(nface_comp(solver.phys))
    n_stage = solver.solver_cfg.n_stage
    is_half = solver.solver_cfg.is_half_step
    is_ta = solver.solver_cfg.is_time_accurate
    phys = solver.phys
    active = solver.grid.active_dirs
    cfl = solver.solver_cfg.cfl

    for lev in 0:(nlev - 1)
        AMReX.copy_from!(solver.state_old[lev + 1], solver.state_new[lev + 1], 0, 0, nv, 0)
    end

    for i_stage in 1:n_stage
        stage = StageInfo(i_stage, n_stage, is_half, is_ta)
        t_stage = solver.time
        if is_half && n_stage == 2 && i_stage == 2
            t_stage = solver.time + 0.5 * dt
        elseif !is_half && i_stage == 2
            t_stage = solver.time + dt
        elseif !is_half && n_stage == 3 && i_stage == 3
            t_stage = solver.time + 0.5 * dt
        end
        dt_stage = (is_half && n_stage == 2 && i_stage == 1) ? (0.5 * dt) : dt

        fill_ghost_cells!(solver, t_stage)
        compute_fluxes!(solver)
        replace_coarse_fluxes!(solver)

        for lev in 0:(nlev - 1)
            u0_mf = solver.state_old[lev + 1]
            u_mf = solver.state_new[lev + 1]
            cs_mf = solver.grid.cell_status[lev + 1]
            m_mf = mask_mfs[lev + 1]
            fx_mf, fy_mf, fz_mf = solver.fluxes[lev + 1]
            plo = AMReX.prob_lo(solver.grid, lev)
            dx = AMReX.cell_size(solver.grid, lev)
            inv_dx = AMReX.inv_cell_size(solver.grid, lev)

            AMReX.each_fab(u_mf; tiling = false) do mfi, vbx, u_arr
                u0_arr = AMReX.array4(u0_mf, mfi)
                cs_arr = AMReX.iarray4(cs_mf, mfi)
                m_arr = AMReX.iarray4(m_mf, mfi)
                fx_arr = AMReX.array4(fx_mf, mfi)
                fy_arr = AMReX.array4(fy_mf, mfi)
                fz_arr = AMReX.array4(fz_mf, mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                _update_unmasked_fab!(
                    u0_arr, u_arr, cs_arr, m_arr, fx_arr, fy_arr, fz_arr,
                    rx, ry, rz, plo, dx, inv_dx, active, dt_stage, cfl, stage,
                    phys, nv_val, nf_val, nfc_val,
                )
            end
        end
        average_down!(solver)
    end
    return nothing
end

function _update_unmasked_fab!(
        u0_arr, u_arr, cs_arr, m_arr, fx_arr, fy_arr, fz_arr,
        rx::UnitRange{Int}, ry::UnitRange{Int}, rz::UnitRange{Int},
        plo::NTuple{3, Float64}, dx::NTuple{3, Float64}, inv_dx::NTuple{3, Float64},
        active::NTuple{3, Bool}, dt_stage::Float64, cfl::Float64, stage::StageInfo,
        phys::Phys, ::Val{NV}, ::Val{NF}, ::Val{NFC},
    ) where {Phys, NV, NF, NFC}
    ax1, ax2, ax3 = active
    ix = ax1 ? inv_dx[1] : 0.0
    iy = ax2 ? inv_dx[2] : 0.0
    iz = ax3 ? inv_dx[3] : 0.0
    invs = (ix, iy, iz)
    icm = icmax(phys)
    R = MVector{NF, Float64}(undef)

    @inbounds for k in rz, j in ry, i in rx
        (Bit.is_true_leaf(cs_arr[i, j, k, 1]) && m_arr[i, j, k, 1] == Int32(0)) || continue
        u0 = _load_svec(u0_arr, i, j, k, Val(NV))
        uc = _load_svec(u_arr, i, j, k, Val(NV))
        fx0 = _load_svec(fx_arr, i, j, k, Val(NFC))
        fx1 = _load_svec(fx_arr, i + 1, j, k, Val(NFC))
        fy0 = _load_svec(fy_arr, i, j, k, Val(NFC))
        fy1 = _load_svec(fy_arr, i, j + 1, k, Val(NFC))
        fz0 = _load_svec(fz_arr, i, j, k, Val(NFC))
        fz1 = _load_svec(fz_arr, i, j, k + 1, Val(NFC))

        for n in 1:NF
            R[n] = -(fx1[n] - fx0[n]) * ix - (fy1[n] - fy0[n]) * iy - (fz1[n] - fz0[n]) * iz
        end
        xyz = cell_center(plo, dx, i, j, k)
        un, _ = update_cell(phys, u0, uc, SVector{NF, Float64}(R), (fx0, fy0, fz0), (fx1, fy1, fz1), invs, xyz, dt_stage, stage)
        _ = cfl; _ = icm
        for n in 1:NV
            u_arr[i, j, k, n] = un[n]
        end
    end
    return nothing
end

function _face_flux_jacobian!(
        JL::Matrix{Float64}, JR::Matrix{Float64},
        phys::Phys, ::Type{Eq}, uL::SVector{NV, Float64}, uR::SVector{NV, Float64},
        ::Val{Dir}, b0::NTuple{3, Float64},
    ) where {Phys, Eq, NV, Dir}
    wL = cons_to_prim(phys, uL)
    wR = cons_to_prim(phys, uR)
    f0 = face_flux(phys, RusanovFlux(), wL, wR, Val(Dir), b0)
    is_mhd_cons = (phys isa MhdPhysics) && !phys.use_non_conservative && (iEnergy(Eq) != iP(Eq))

    for col in 1:NV
        epsL = 1.0e-6 * max(1.0, abs(uL[col]))
        uLp = Base.setindex(uL, uL[col] + epsL, col)
        wLp = cons_to_prim(phys, uLp)
        fp = face_flux(phys, RusanovFlux(), wLp, wR, Val(Dir), b0)
        inv_eL = 1.0 / epsL
        @inbounds for row in 1:NV
            JL[row, col] = (fp[row] - f0[row]) * inv_eL
        end

        epsR = 1.0e-6 * max(1.0, abs(uR[col]))
        uRp = Base.setindex(uR, uR[col] + epsR, col)
        wRp = cons_to_prim(phys, uRp)
        fpR = face_flux(phys, RusanovFlux(), wL, wRp, Val(Dir), b0)
        inv_eR = 1.0 / epsR
        @inbounds for row in 1:NV
            JR[row, col] = (fpR[row] - f0[row]) * inv_eR
        end

        if is_mhd_cons
            ien = iEnergy(Eq); ip = iP(Eq); gm1 = phys.gamma_m1
            ir = iRho(Eq); imx = iRhoUx(Eq); imy = iRhoUy(Eq); imz = iRhoUz(Eq)
            ibx = iBx(Eq); iby = iBy(Eq); ibz = iBz(Eq)

            vxL = wL[imx]; vyL = wL[imy]; vzL = wL[imz]
            v2L = vxL * vxL + vyL * vyL + vzL * vzL
            dEL = (fp[ien] - f0[ien]) * inv_eL
            @inbounds JL[ip, col] = gm1 * (
                dEL - vxL * JL[imx, col] - vyL * JL[imy, col] - vzL * JL[imz, col] +
                    0.5 * v2L * JL[ir, col] -
                    uL[ibx] * JL[ibx, col] - uL[iby] * JL[iby, col] - uL[ibz] * JL[ibz, col]
            )

            vxR = wR[imx]; vyR = wR[imy]; vzR = wR[imz]
            v2R = vxR * vxR + vyR * vyR + vzR * vzR
            dER = (fpR[ien] - f0[ien]) * inv_eR
            @inbounds JR[ip, col] = gm1 * (
                dER - vxR * JR[imx, col] - vyR * JR[imy, col] - vzR * JR[imz, col] +
                    0.5 * v2R * JR[ir, col] -
                    uR[ibx] * JR[ibx, col] - uR[iby] * JR[iby, col] - uR[ibz] * JR[ibz, col]
            )
        end
    end
    return nothing
end

function _build_bilu0_preconditioner(
        solver::FluidSolver{Eq}, eff_dt::Float64, mask_mfs::Vector{AMReX.JliMultiFabAllocated},
    )::Vector{_BiluFabData} where {Eq}
    nlev = n_levels(solver.grid)
    nv = nvar(Eq)
    nv_val = Val(nv)
    phys = solver.phys
    active = solver.grid.active_dirs
    fabs = _BiluFabData[]
    JL = zeros(Float64, nv, nv)
    JR = zeros(Float64, nv, nv)
    tmp = zeros(Float64, nv, nv)

    for lev in 0:(nlev - 1)
        u_mf = solver.state_new[lev + 1]
        cs_mf = solver.grid.cell_status[lev + 1]
        m_mf = mask_mfs[lev + 1]
        plo = AMReX.prob_lo(solver.grid, lev)
        dx = AMReX.cell_size(solver.grid, lev)
        inv_dx = AMReX.inv_cell_size(solver.grid, lev)

        AMReX.each_fab(u_mf; tiling = false) do mfi, vbx, u_arr
            cs_arr = AMReX.iarray4(cs_mf, mfi)
            m_arr = AMReX.iarray4(m_mf, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            r1a, r1b = first(rx), last(rx); nx = length(rx)
            r2a, r2b = first(ry), last(ry); ny = length(ry)
            r3a, r3b = first(rz), last(rz); nz = length(rz)

            mask = falses(nx, ny, nz)
            active_dof = zeros(Int, nx, ny, nz)
            cnt = 0
            @inbounds for kz in 1:nz, jy in 1:ny, ix in 1:nx
                i = r1a + ix - 1; j = r2a + jy - 1; k = r3a + kz - 1
                if Bit.is_true_leaf(cs_arr[i, j, k, 1]) && m_arr[i, j, k, 1] != Int32(0)
                    mask[ix, jy, kz] = true
                    cnt += 1
                    active_dof[ix, jy, kz] = cnt
                end
            end

            cnt == 0 && return
            d_blk = zeros(Float64, nv, nv, cnt)
            @inbounds for p in 1:cnt, c in 1:nv
                d_blk[c, c, p] = 1.0
            end
            lx = zeros(Float64, nv, nv, cnt)
            ly = zeros(Float64, nv, nv, cnt)
            lz = zeros(Float64, nv, nv, cnt)
            ux = zeros(Float64, nv, nv, cnt)
            uy = zeros(Float64, nv, nv, cnt)
            uz = zeros(Float64, nv, nv, cnt)

            # Assemble 1st-order Rusanov block 7-point Jacobian I - eff_dt * dR/dU
            for kz in 1:nz, jy in 1:ny, ix in 1:nx
                p = active_dof[ix, jy, kz]
                p == 0 && continue
                i = r1a + ix - 1; j = r2a + jy - 1; k = r3a + kz - 1
                uL = _load_svec(u_arr, i, j, k, nv_val)

                # +x face between (i,j,k) and (i+1,j,k)
                if active[1]
                    uR = _load_svec(u_arr, i + 1, j, k, nv_val)
                    xc, yc, zc = cell_center(plo, dx, i, j, k)
                    b0 = has_b0(phys) ? eval_b0(phys, xc + 0.5 * dx[1], yc, zc) : (0.0, 0.0, 0.0)
                    _face_flux_jacobian!(JL, JR, phys, Eq, uL, uR, Val(1), b0)
                    sc = eff_dt * inv_dx[1]
                    @inbounds for c in 1:nv, r in 1:nv
                        d_blk[r, c, p] += sc * JL[r, c]
                    end
                    q = ix < nx ? active_dof[ix + 1, jy, kz] : 0
                    if q > 0
                        @inbounds for c in 1:nv, r in 1:nv
                            ux[r, c, p] += sc * JR[r, c]
                            lx[r, c, q] -= sc * JL[r, c]
                            d_blk[r, c, q] -= sc * JR[r, c]
                        end
                    end
                end
                # Boundary -x face when ix == 1
                if active[1] && ix == 1
                    uLm = _load_svec(u_arr, i - 1, j, k, nv_val)
                    xc, yc, zc = cell_center(plo, dx, i, j, k)
                    b0 = has_b0(phys) ? eval_b0(phys, xc - 0.5 * dx[1], yc, zc) : (0.0, 0.0, 0.0)
                    _face_flux_jacobian!(JL, JR, phys, Eq, uLm, uL, Val(1), b0)
                    sc = eff_dt * inv_dx[1]
                    @inbounds for c in 1:nv, r in 1:nv
                        d_blk[r, c, p] -= sc * JR[r, c]
                    end
                end

                # +y face
                if active[2]
                    uR = _load_svec(u_arr, i, j + 1, k, nv_val)
                    xc, yc, zc = cell_center(plo, dx, i, j, k)
                    b0 = has_b0(phys) ? eval_b0(phys, xc, yc + 0.5 * dx[2], zc) : (0.0, 0.0, 0.0)
                    _face_flux_jacobian!(JL, JR, phys, Eq, uL, uR, Val(2), b0)
                    sc = eff_dt * inv_dx[2]
                    @inbounds for c in 1:nv, r in 1:nv
                        d_blk[r, c, p] += sc * JL[r, c]
                    end
                    q = jy < ny ? active_dof[ix, jy + 1, kz] : 0
                    if q > 0
                        @inbounds for c in 1:nv, r in 1:nv
                            uy[r, c, p] += sc * JR[r, c]
                            ly[r, c, q] -= sc * JL[r, c]
                            d_blk[r, c, q] -= sc * JR[r, c]
                        end
                    end
                end
                if active[2] && jy == 1
                    uLm = _load_svec(u_arr, i, j - 1, k, nv_val)
                    xc, yc, zc = cell_center(plo, dx, i, j, k)
                    b0 = has_b0(phys) ? eval_b0(phys, xc, yc - 0.5 * dx[2], zc) : (0.0, 0.0, 0.0)
                    _face_flux_jacobian!(JL, JR, phys, Eq, uLm, uL, Val(2), b0)
                    sc = eff_dt * inv_dx[2]
                    @inbounds for c in 1:nv, r in 1:nv
                        d_blk[r, c, p] -= sc * JR[r, c]
                    end
                end

                # +z face
                if active[3]
                    uR = _load_svec(u_arr, i, j, k + 1, nv_val)
                    xc, yc, zc = cell_center(plo, dx, i, j, k)
                    b0 = has_b0(phys) ? eval_b0(phys, xc, yc, zc + 0.5 * dx[3]) : (0.0, 0.0, 0.0)
                    _face_flux_jacobian!(JL, JR, phys, Eq, uL, uR, Val(3), b0)
                    sc = eff_dt * inv_dx[3]
                    @inbounds for c in 1:nv, r in 1:nv
                        d_blk[r, c, p] += sc * JL[r, c]
                    end
                    q = kz < nz ? active_dof[ix, jy, kz + 1] : 0
                    if q > 0
                        @inbounds for c in 1:nv, r in 1:nv
                            uz[r, c, p] += sc * JR[r, c]
                            lz[r, c, q] -= sc * JL[r, c]
                            d_blk[r, c, q] -= sc * JR[r, c]
                        end
                    end
                end
                if active[3] && kz == 1
                    uLm = _load_svec(u_arr, i, j, k - 1, nv_val)
                    xc, yc, zc = cell_center(plo, dx, i, j, k)
                    b0 = has_b0(phys) ? eval_b0(phys, xc, yc, zc - 0.5 * dx[3]) : (0.0, 0.0, 0.0)
                    _face_flux_jacobian!(JL, JR, phys, Eq, uLm, uL, Val(3), b0)
                    sc = eff_dt * inv_dx[3]
                    @inbounds for c in 1:nv, r in 1:nv
                        d_blk[r, c, p] -= sc * JR[r, c]
                    end
                end
            end

            # Block-ILU(0) in-place factorization: L_p = A_{p,m} D_m^{-1}, D_p -= L_p U_{m,p}
            for kz in 1:nz, jy in 1:ny, ix in 1:nx
                p = active_dof[ix, jy, kz]
                p == 0 && continue
                dp = @view d_blk[:, :, p]
                if ix > 1
                    mx = active_dof[ix - 1, jy, kz]
                    if mx > 0
                        lxp = @view lx[:, :, p]
                        mul!(tmp, lxp, @view d_blk[:, :, mx])
                        copyto!(lxp, tmp)
                        mul!(tmp, lxp, @view ux[:, :, mx])
                        dp .-= tmp
                    end
                end
                if jy > 1
                    my = active_dof[ix, jy - 1, kz]
                    if my > 0
                        lyp = @view ly[:, :, p]
                        mul!(tmp, lyp, @view d_blk[:, :, my])
                        copyto!(lyp, tmp)
                        mul!(tmp, lyp, @view uy[:, :, my])
                        dp .-= tmp
                    end
                end
                if kz > 1
                    mz = active_dof[ix, jy, kz - 1]
                    if mz > 0
                        lzp = @view lz[:, :, p]
                        mul!(tmp, lzp, @view d_blk[:, :, mz])
                        copyto!(lzp, tmp)
                        mul!(tmp, lzp, @view uz[:, :, mz])
                        dp .-= tmp
                    end
                end
                F = lu(dp; check = false)
                if issuccess(F)
                    copyto!(dp, inv(F))
                else
                    fill!(dp, 0.0)
                    @inbounds for c in 1:nv
                        dp[c, c] = 1.0
                    end
                end
            end

            push!(fabs, _BiluFabData(nx, ny, nz, mask, active_dof, cnt, d_blk, lx, ly, lz, ux, uy, uz))
        end
    end
    return fabs
end

function _apply_bilu0!(
        y_vec::AbstractVector{Float64}, x_vec::AbstractVector{Float64},
        fabs::Vector{_BiluFabData}, zbuf::Vector{Float64},
        tmp1::Vector{Float64}, tmp2::Vector{Float64}, nv::Int,
    )
    ydata = _vec_data(y_vec)
    xdata = _vec_data(x_vec)
    copyto!(ydata, xdata)
    offset = 0

    for fb in fabs
        nx, ny, nz = fb.nx, fb.ny, fb.nz
        need = fb.n_active * nv
        length(zbuf) < need && resize!(zbuf, need)

        # Forward sweep: L z = x
        @inbounds for kz in 1:nz, jy in 1:ny, ix in 1:nx
            p = fb.active_dof[ix, jy, kz]
            p == 0 && continue
            pbase = (p - 1) * nv
            for c in 1:nv
                tmp1[c] = xdata[offset + pbase + c]
            end
            if ix > 1
                mx = fb.active_dof[ix - 1, jy, kz]
                if mx > 0
                    mbase = (mx - 1) * nv
                    for r in 1:nv
                        s = 0.0
                        for c in 1:nv
                            s += fb.lx[r, c, p] * zbuf[mbase + c]
                        end
                        tmp1[r] -= s
                    end
                end
            end
            if jy > 1
                my = fb.active_dof[ix, jy - 1, kz]
                if my > 0
                    mbase = (my - 1) * nv
                    for r in 1:nv
                        s = 0.0
                        for c in 1:nv
                            s += fb.ly[r, c, p] * zbuf[mbase + c]
                        end
                        tmp1[r] -= s
                    end
                end
            end
            if kz > 1
                mz = fb.active_dof[ix, jy, kz - 1]
                if mz > 0
                    mbase = (mz - 1) * nv
                    for r in 1:nv
                        s = 0.0
                        for c in 1:nv
                            s += fb.lz[r, c, p] * zbuf[mbase + c]
                        end
                        tmp1[r] -= s
                    end
                end
            end
            for c in 1:nv
                zbuf[pbase + c] = tmp1[c]
            end
        end

        # Backward sweep: D y = z - U y
        @inbounds for kz in nz:-1:1, jy in ny:-1:1, ix in nx:-1:1
            p = fb.active_dof[ix, jy, kz]
            p == 0 && continue
            pbase = (p - 1) * nv
            for c in 1:nv
                tmp1[c] = zbuf[pbase + c]
            end
            if ix < nx
                px = fb.active_dof[ix + 1, jy, kz]
                if px > 0
                    p2base = offset + (px - 1) * nv
                    for r in 1:nv
                        s = 0.0
                        for c in 1:nv
                            s += fb.ux[r, c, p] * ydata[p2base + c]
                        end
                        tmp1[r] -= s
                    end
                end
            end
            if jy < ny
                py = fb.active_dof[ix, jy + 1, kz]
                if py > 0
                    p2base = offset + (py - 1) * nv
                    for r in 1:nv
                        s = 0.0
                        for c in 1:nv
                            s += fb.uy[r, c, p] * ydata[p2base + c]
                        end
                        tmp1[r] -= s
                    end
                end
            end
            if kz < nz
                pz = fb.active_dof[ix, jy, kz + 1]
                if pz > 0
                    p2base = offset + (pz - 1) * nv
                    for r in 1:nv
                        s = 0.0
                        for c in 1:nv
                            s += fb.uz[r, c, p] * ydata[p2base + c]
                        end
                        tmp1[r] -= s
                    end
                end
            end
            for r in 1:nv
                s = 0.0
                for c in 1:nv
                    s += fb.d_inv[r, c, p] * tmp1[c]
                end
                tmp2[r] = s
            end
            for c in 1:nv
                ydata[offset + pbase + c] = tmp2[c]
            end
        end

        offset += need
    end
    return y_vec
end

"""
    advance_implicit!(solver::FluidSolver{Eq}, dt::Float64) -> NamedTuple

Advance the fluid state by `dt` using a matrix-free Newton-Krylov (`Krylov.gmres`) scheme:
- Supports `BDF1` (`solver_cfg.use_bdf2 == false`, or first step) and variable-step 2nd-order
  `BDF2` (`solver_cfg.use_bdf2 == true`) solving `U - U_hist - Δt_eff R(U) = 0`.
- Supports per-FAB Block-ILU(0) preconditioning (`solver_cfg.use_bilu == true`) assembled
  from first-order Rusanov local Jacobians.
- Supports hybrid explicit/implicit partitioning (`solver_cfg.use_part_implicit == true`) using
  `solver_cfg.implicit_fn` or local explicit CFL exceedance.
"""
function advance_implicit!(solver::FluidSolver{Eq}, dt::Float64) where {Eq}
    @timeit solver.timer "advance_implicit!" begin
        if solver.grid.is_gpu
            return _with_gpu_stream(solver.grid; sync_on_exit = false) do
                return _gpu_advance_implicit!(solver, dt)
            end
        end
        nlev = n_levels(solver.grid)
        nv = nvar(Eq)
        nv_val = Val(nv)
        ng = solver.grid.config.n_ghost
        theta = solver.solver_cfg.impl_coeff
        tol = solver.solver_cfg.impl_tol
        max_gmres = solver.solver_cfg.impl_max_iter
        max_newton = max(1, solver.solver_cfg.max_iter_newton)
        eps_fd = 1.0e-7

        mask_mfs, n_impl_global, n_total_global = _build_part_implicit_masks(solver, dt)
        is_partial = (0 < n_impl_global < n_total_global)

        if n_impl_global == 0
            # Pure explicit fallback when part-implicit detects no stiff cells
            for lev in 0:(nlev - 1)
                AMReX.copy_from!(solver.state_old[lev + 1], solver.state_new[lev + 1], 0, 0, nv, 0)
            end
            _explicit_step_unmasked!(solver, mask_mfs, dt)
            after_step!(solver, dt)
            if solver.solver_cfg.is_time_accurate
                solver.time += dt
            end
            solver.step += 1
            return (gmres_iters = 0, converged = true, n_impl_cells = 0)
        end

        # Save U^n
        for lev in 0:(nlev - 1)
            AMReX.copy_from!(solver.state_old[lev + 1], solver.state_new[lev + 1], 0, 0, nv, 0)
        end

        # Count local masked DOFs
        n_cells = 0
        for lev in 0:(nlev - 1)
            n_cells += _count_masked_cells(solver.grid.cell_status[lev + 1], mask_mfs[lev + 1])
        end
        n_dof = n_cells * nv
        idx_ref = Ref(0)

        function pack_state!(vec::AbstractVector{Float64}, mfs)
            vdata = _vec_data(vec)
            idx_ref[] = 0
            for lev in 0:(nlev - 1)
                cs_mf = solver.grid.cell_status[lev + 1]
                m_mf = mask_mfs[lev + 1]
                AMReX.each_fab(mfs[lev + 1]; tiling = false) do mfi, vbx, arr
                    cs_arr = AMReX.iarray4(cs_mf, mfi)
                    m_arr = AMReX.iarray4(m_mf, mfi)
                    rx, ry, rz = AMReX.bounds(vbx)
                    idx_ref[] = _pack_state_masked_fab!(vdata, arr, cs_arr, m_arr, rx, ry, rz, nv_val, idx_ref[])
                end
            end
            return vec
        end

        function unpack_state!(mfs, vec::AbstractVector{Float64})
            vdata = _vec_data(vec)
            idx_ref[] = 0
            for lev in 0:(nlev - 1)
                cs_mf = solver.grid.cell_status[lev + 1]
                m_mf = mask_mfs[lev + 1]
                AMReX.each_fab(mfs[lev + 1]; tiling = false) do mfi, vbx, arr
                    cs_arr = AMReX.iarray4(cs_mf, mfi)
                    m_arr = AMReX.iarray4(m_mf, mfi)
                    rx, ry, rz = AMReX.bounds(vbx)
                    idx_ref[] = _unpack_state_masked_fab!(arr, cs_arr, m_arr, vdata, rx, ry, rz, nv_val, idx_ref[])
                end
            end
            average_down!(solver)
            return nothing
        end

        u_old_vec = pack_state!(MPIDistVector(zeros(Float64, n_dof)), solver.state_old)

        # Compute BDF2 vs BDF1 coefficients as single immutable bindings (no Core.Box)
        use_bdf2_step = solver.solver_cfg.use_bdf2 &&
            length(solver.state_prev) == nlev &&
            solver.dt_prev > 0.0
        eff_dt, u_hist = if use_bdf2_step
            r = dt / solver.dt_prev
            a0 = (1.0 + 2.0 * r) / (1.0 + r)
            a1 = -(1.0 + r)
            a2 = (r * r) / (1.0 + r)
            u_prev_vec = pack_state!(MPIDistVector(zeros(Float64, n_dof)), solver.state_prev)
            uh = similar(u_old_vec)
            @. uh = -(a1 / a0) * u_old_vec - (a2 / a0) * u_prev_vec
            (dt / a0, uh)
        else
            (theta * dt, copy(u_old_vec))
        end

        # For part-implicit, advance explicit (unmasked) cells once before holding them fixed during implicit solve
        if is_partial
            _explicit_step_unmasked!(solver, mask_mfs, dt)
        end

        # Save base state (contains updated explicit cells if is_partial, or U^n otherwise)
        base_explicit_mfs = is_partial ?
            [allocate_cell_mf(solver.grid, l, nv, ng) for l in 0:(nlev - 1)] :
            solver.state_old
        if is_partial
            for lev in 0:(nlev - 1)
                AMReX.copy_from!(base_explicit_mfs[lev + 1], solver.state_new[lev + 1], 0, 0, nv, 0)
            end
        end

        # Evaluate spatial RHS R(U) via a single 1-stage probe over masked cells
        dt_probe = 1.0e-5
        stage1 = StageInfo(1, 1, true, true)
        u_probe = MPIDistVector(zeros(Float64, n_dof))
        u_restore_tmp = is_partial ?
            [allocate_cell_mf(solver.grid, l, nv, ng) for l in 0:(nlev - 1)] :
            AMReX.JlMultiFabAllocated[]

        function eval_rhs!(rhs_out::AbstractVector{Float64}, u_vec::AbstractVector{Float64})
            unpack_state!(solver.state_new, u_vec)
            for lev in 0:(nlev - 1)
                AMReX.copy_from!(solver.state_old[lev + 1], solver.state_new[lev + 1], 0, 0, nv, 0)
                if is_partial
                    AMReX.copy_from!(u_restore_tmp[lev + 1], solver.state_new[lev + 1], 0, 0, nv, 0)
                end
            end
            fill_ghost_cells!(solver, solver.time + dt)
            compute_fluxes!(solver)
            replace_coarse_fluxes!(solver)
            update_cells!(solver, dt_probe, stage1)
            pack_state!(u_probe, solver.state_new)
            @. rhs_out = (u_probe - u_vec) / dt_probe
            if is_partial
                for lev in 0:(nlev - 1)
                    AMReX.copy_from!(solver.state_new[lev + 1], u_restore_tmp[lev + 1], 0, 0, nv, 0)
                end
            end
            return rhs_out
        end

        u_cur = copy(u_old_vec)
        r_cur = MPIDistVector(zeros(Float64, n_dof))
        r_pert = MPIDistVector(zeros(Float64, n_dof))
        u_pert = MPIDistVector(zeros(Float64, n_dof))
        g_vec = MPIDistVector(zeros(Float64, n_dof))

        du = MPIDistVector(zeros(Float64, n_dof))
        gmres_ws = _krylov_gmres_workspace(n_dof, g_vec)
        bilu_zbuf = Float64[]
        bilu_tmp1 = zeros(Float64, nv)
        bilu_tmp2 = zeros(Float64, nv)
        lin_rtol = 0.01 * tol
        lin_atol = min(1.0e-12, lin_rtol)

        total_gmres = 0
        converged = true

        for _ in 1:max_newton
            eval_rhs!(r_cur, u_cur)
            @. g_vec = -(u_cur - u_hist - eff_dt * r_cur)
            gnorm = norm(g_vec)
            gnorm < 1.0e-12 && break

            u_cur_scale = max(1.0, norm(u_cur))
            niter, solved = let u_cur_scale = u_cur_scale, eff_dt = eff_dt,
                    u_cur = u_cur, r_cur = r_cur, u_pert = u_pert, r_pert = r_pert
                function jv!(y::AbstractVector{Float64}, v::AbstractVector{Float64})
                    vnorm = norm(v)
                    if vnorm == 0.0
                        fill!(y, 0.0)
                        return y
                    end
                    eps_s = eps_fd * u_cur_scale / vnorm
                    @. u_pert = u_cur + eps_s * v
                    eval_rhs!(r_pert, u_pert)
                    @. y = v - eff_dt * (r_pert - r_cur) / eps_s
                    return y
                end

                J_op = _MatrixFreeOp(n_dof, jv!)
                if solver.solver_cfg.use_bilu
                    unpack_state!(solver.state_new, u_cur)
                    fill_ghost_cells!(solver, solver.time + dt)
                    bilu_fabs = _build_bilu0_preconditioner(solver, eff_dt, mask_mfs)
                    M_op = _MatrixFreeOp(
                        n_dof,
                        (y, x) -> _apply_bilu0!(y, x, bilu_fabs, bilu_zbuf, bilu_tmp1, bilu_tmp2, nv),
                    )
                    _krylov_gmres_solve!(
                        du, J_op, g_vec;
                        ws = gmres_ws, N = M_op, rtol = lin_rtol, atol = lin_atol, itmax = max_gmres,
                    )
                else
                    _krylov_gmres_solve!(
                        du, J_op, g_vec;
                        ws = gmres_ws, rtol = lin_rtol, atol = lin_atol, itmax = max_gmres,
                    )
                end
            end
            total_gmres += niter
            converged &= solved
            @. u_cur += du
            norm(du) / max(1.0, norm(u_cur)) < tol && break
        end

        # Restore base state (state_old or updated unmasked explicit state) and write converged U_impl
        if is_partial
            for lev in 0:(nlev - 1)
                AMReX.copy_from!(solver.state_new[lev + 1], base_explicit_mfs[lev + 1], 0, 0, nv, 0)
            end
        end
        unpack_state!(solver.state_new, u_cur)
        # Keep true full U^n in state_old, and save U^n into state_prev for BDF2 next step
        for lev in 0:(nlev - 1)
            if !is_partial
                AMReX.copy_from!(solver.state_old[lev + 1], solver.state_new[lev + 1], 0, 0, nv, 0)
            end
        end
        unpack_state!(solver.state_old, u_old_vec)
        if solver.solver_cfg.use_bdf2
            if length(solver.state_prev) != nlev
                resize!(solver.state_prev, nlev)
                for lev in 0:(nlev - 1)
                    solver.state_prev[lev + 1] = allocate_cell_mf(solver.grid, lev, nv, ng)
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
end
