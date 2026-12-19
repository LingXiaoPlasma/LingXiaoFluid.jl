# Conservation totals, sample_point, ground magnetometer, PIC coupling, and exosphere GPU kernels

# ------------------------------------------------------------------------------
# 1. Global Conservation Totals
# ------------------------------------------------------------------------------

@kernel function _totals_scalar_pass1_kernel!(
        out,
        @Const(u_entries),
        @Const(cs_entries),
        @Const(max_nx::Int), @Const(max_ny::Int), @Const(max_nz::Int),
        @Const(n_tot::Int), @Const(stride::Int),
        @Const(dV::Float64),
    )
    lid = @index(Local, Linear)
    gid = @index(Group, Linear)
    smem = @localmem Float64 (256,)
    acc = 0.0
    idx = (gid - 1) * 256 + lid
    @inbounds while idx <= n_tot
        tx0, ty0, tz0, fab_idx = _decode_linear_cell(idx - 1, max_nx, max_ny, max_nz)
        ue = u_entries[fab_idx]
        if tx0 < Int(ue.valid_dims[1]) && ty0 < Int(ue.valid_dims[2]) && tz0 < Int(ue.valid_dims[3])
            i = Int(ue.valid_lo[1]) + tx0
            j = Int(ue.valid_lo[2]) + ty0
            k = Int(ue.valid_lo[3]) + tz0
            if Bit.is_true_leaf(cs_entries[fab_idx].arr[i, j, k, 1])
                acc += ue.arr[i, j, k, 1] * dV
            end
        end
        idx += stride
    end
    @inbounds smem[lid] = acc
    @synchronize()
    s = 128
    @inbounds while s >= 1
        if lid <= s
            smem[lid] += smem[lid + s]
        end
        @synchronize()
        s >>= 1
    end
    @inbounds if lid == 1
        out[gid] = smem[1]
    end
end

function LF._gpu_compute_totals_scalar(solver::LF.FluidSolver)::NamedTuple{(:mass,), Tuple{Float64}}
    cache = _get_gpu_cache(solver)
    mass_local = 0.0
    for lev in 0:(LF.n_levels(solver.grid) - 1)
        l = lev + 1
        u_desc = cache.u_new[l]
        cs_desc = cache.cs[l]
        n_fabs = u_desc.n_fabs
        n_fabs == 0 && continue
        mx, my, mz = Int.(u_desc.max_valid_dims)
        n_tot = mx * my * mz * n_fabs
        n_tot == 0 && continue
        ngroups = clamp(cld(n_tot, 256), 1, _RED_MAX_GROUPS)
        stride = ngroups * 256
        dV = LF.cell_volume(solver.grid, lev)
        _totals_scalar_pass1_kernel!(cache.backend)(
            cache.d_red, u_desc.entries, cs_desc.entries, mx, my, mz, n_tot, stride, dV;
            ndrange = stride, workgroupsize = 256,
        )
        if ngroups > 1
            _red_sum_pass2_kernel!(cache.backend)(
                cache.d_red, ngroups, 1;
                ndrange = 256, workgroupsize = 256,
            )
        end
        AMReX.sync_julia_stream!()
        mass_local += Float64(Array(@view cache.d_red[1:1])[1])
    end
    mass = AMReX.parallel_reduce_sum_real(mass_local)
    return (; mass)
end

@kernel function _totals_mhd_pass1_kernel!(
        out,
        @Const(u_entries),
        @Const(cs_entries),
        @Const(max_nx::Int), @Const(max_ny::Int), @Const(max_nz::Int),
        @Const(n_tot::Int), @Const(stride::Int),
        @Const(dV::Float64),
        @Const(inv_dx::NTuple{3, Float64}),
        @Const(active::NTuple{3, Bool}),
        @Const(inv_gm1::Float64),
        @Const(use_ee::Bool),
        @Const(inv_gem1::Float64),
        ::Val{Eq},
    ) where {Eq}
    lid = @index(Local, Linear)
    gid = @index(Group, Linear)
    smem = @localmem Float64 (256, 7)

    s1 = 0.0; s2 = 0.0; s3 = 0.0; s4 = 0.0; s5 = 0.0; s6 = 0.0; s7 = 0.0
    idx = (gid - 1) * 256 + lid
    @inbounds while idx <= n_tot
        tx0, ty0, tz0, fab_idx = _decode_linear_cell(idx - 1, max_nx, max_ny, max_nz)
        ue = u_entries[fab_idx]
        if tx0 < Int(ue.valid_dims[1]) && ty0 < Int(ue.valid_dims[2]) && tz0 < Int(ue.valid_dims[3])
            i = Int(ue.valid_lo[1]) + tx0
            j = Int(ue.valid_lo[2]) + ty0
            k = Int(ue.valid_lo[3]) + tz0
            if Bit.is_true_leaf(cs_entries[fab_idx].arr[i, j, k, 1])
                u_arr = ue.arr
                rho = Float64(u_arr[i, j, k, LF.iRho(Eq)])
                mx = Float64(u_arr[i, j, k, LF.iRhoUx(Eq)])
                my = Float64(u_arr[i, j, k, LF.iRhoUy(Eq)])
                mz = Float64(u_arr[i, j, k, LF.iRhoUz(Eq)])
                bx = Float64(u_arr[i, j, k, LF.iBx(Eq)])
                by = Float64(u_arr[i, j, k, LF.iBy(Eq)])
                bz = Float64(u_arr[i, j, k, LF.iBz(Eq)])
                p = Float64(u_arr[i, j, k, LF.iP(Eq)])

                s1 += rho * dV
                s2 += mx * dV; s3 += my * dV; s4 += mz * dV
                eb = 0.5 * (bx * bx + by * by + bz * bz)
                ek = 0.5 * (mx * mx + my * my + mz * mz) / max(1.0e-30, rho)
                ei = inv_gm1 * p
                if use_ee
                    ei += inv_gem1 * u_arr[i, j, k, LF.iPe(Eq)]
                end
                s5 += eb * dV
                s6 += (ei + ek + eb) * dV

                db = 0.0
                active[1] && (db += 0.5 * (u_arr[i + 1, j, k, LF.iBx(Eq)] - u_arr[i - 1, j, k, LF.iBx(Eq)]) * inv_dx[1])
                active[2] && (db += 0.5 * (u_arr[i, j + 1, k, LF.iBy(Eq)] - u_arr[i, j - 1, k, LF.iBy(Eq)]) * inv_dx[2])
                active[3] && (db += 0.5 * (u_arr[i, j, k + 1, LF.iBz(Eq)] - u_arr[i, j, k - 1, LF.iBz(Eq)]) * inv_dx[3])
                adb = abs(db)
                adb > s7 && (s7 = adb)
            end
        end
        idx += stride
    end

    @inbounds begin
        smem[lid, 1] = s1; smem[lid, 2] = s2; smem[lid, 3] = s3; smem[lid, 4] = s4
        smem[lid, 5] = s5; smem[lid, 6] = s6; smem[lid, 7] = s7
    end
    @synchronize()
    s = 128
    @inbounds while s >= 1
        if lid <= s
            for c in 1:6
                smem[lid, c] += smem[lid + s, c]
            end
            other = smem[lid + s, 7]
            other > smem[lid, 7] && (smem[lid, 7] = other)
        end
        @synchronize()
        s >>= 1
    end
    @inbounds if lid == 1
        base = (gid - 1) * 7
        for c in 1:7
            out[base + c] = smem[1, c]
        end
    end
end

function LF._gpu_compute_totals_mhd(solver::LF.FluidSolver{Eq})::NamedTuple{(:mass, :momentum, :b_energy, :total_energy, :max_div_b), Tuple{Float64, NTuple{3, Float64}, Float64, Float64, Float64}} where {Eq}
    cache = _get_gpu_cache(solver)
    phys = solver.phys
    active = solver.grid.active_dirs
    use_ee = LF.use_pe(Eq) && phys.use_electron_energy
    m1 = 0.0; m2 = 0.0; m3 = 0.0; m4 = 0.0; m5 = 0.0; m6 = 0.0; m7 = 0.0

    for lev in 0:(LF.n_levels(solver.grid) - 1)
        l = lev + 1
        u_desc = cache.u_new[l]
        cs_desc = cache.cs[l]
        n_fabs = u_desc.n_fabs
        n_fabs == 0 && continue
        mx, my, mz = Int.(u_desc.max_valid_dims)
        n_tot = mx * my * mz * n_fabs
        n_tot == 0 && continue
        ngroups = clamp(cld(n_tot, 256), 1, _RED_MAX_GROUPS)
        stride = ngroups * 256
        dV = LF.cell_volume(solver.grid, lev)
        inv_dx = AMReX.inv_cell_size(solver.grid, lev)
        _totals_mhd_pass1_kernel!(cache.backend)(
            cache.d_red, u_desc.entries, cs_desc.entries, mx, my, mz, n_tot, stride,
            dV, inv_dx, active, phys.inv_gamma_m1, use_ee, phys.inv_gamma_e_m1, Val(Eq);
            ndrange = stride, workgroupsize = 256,
        )
        if ngroups > 1
            _red_sum_max_pass2_kernel!(cache.backend)(
                cache.d_red, ngroups, 6, 7;
                ndrange = 7 * 256, workgroupsize = 256,
            )
        end
        AMReX.sync_julia_stream!()
        h = Array(@view cache.d_red[1:7])
        m1 += h[1]; m2 += h[2]; m3 += h[3]; m4 += h[4]
        m5 += h[5]; m6 += h[6]
        h[7] > m7 && (m7 = h[7])
    end

    mass = AMReX.parallel_reduce_sum_real(m1)
    mx_tot = AMReX.parallel_reduce_sum_real(m2)
    my_tot = AMReX.parallel_reduce_sum_real(m3)
    mz_tot = AMReX.parallel_reduce_sum_real(m4)
    b_energy = AMReX.parallel_reduce_sum_real(m5)
    total_energy = AMReX.parallel_reduce_sum_real(m6)
    max_div_b = AMReX.parallel_reduce_max_real(m7)
    return (; mass, momentum = (mx_tot, my_tot, mz_tot), b_energy, total_energy, max_div_b)
end

@kernel function _totals_moment_pass1_kernel!(
        out,
        @Const(u_entries),
        @Const(cs_entries),
        @Const(max_nx::Int), @Const(max_ny::Int), @Const(max_nz::Int),
        @Const(n_tot::Int), @Const(stride::Int),
        @Const(dV::Float64),
        @Const(inv_dx::NTuple{3, Float64}),
        @Const(active::NTuple{3, Bool}),
        @Const(inv_gm1::NTuple{NF, Float64}),
        @Const(inv_c2::Float64),
        ::Val{Eq},
        ::Val{NF},
    ) where {Eq, NF}
    lid = @index(Local, Linear)
    gid = @index(Group, Linear)
    smem = @localmem Float64 (256, 7)

    s1 = 0.0; s2 = 0.0; s3 = 0.0; s4 = 0.0; s5 = 0.0; s6 = 0.0; s7 = 0.0
    idx = (gid - 1) * 256 + lid
    @inbounds while idx <= n_tot
        tx0, ty0, tz0, fab_idx = _decode_linear_cell(idx - 1, max_nx, max_ny, max_nz)
        ue = u_entries[fab_idx]
        if tx0 < Int(ue.valid_dims[1]) && ty0 < Int(ue.valid_dims[2]) && tz0 < Int(ue.valid_dims[3])
            i = Int(ue.valid_lo[1]) + tx0
            j = Int(ue.valid_lo[2]) + ty0
            k = Int(ue.valid_lo[3]) + tz0
            if Bit.is_true_leaf(cs_entries[fab_idx].arr[i, j, k, 1])
                u_arr = ue.arr
                for f in 1:NF
                    rho = Float64(u_arr[i, j, k, LF.iFluidRho(Eq, f)])
                    mx = Float64(u_arr[i, j, k, LF.iFluidMx(Eq, f)])
                    my = Float64(u_arr[i, j, k, LF.iFluidMy(Eq, f)])
                    mz = Float64(u_arr[i, j, k, LF.iFluidMz(Eq, f)])
                    s1 += rho * dV
                    s2 += mx * dV; s3 += my * dV; s4 += mz * dV
                    ek = 0.5 * (mx * mx + my * my + mz * mz) / max(1.0e-30, rho)
                    ei = if Eq <: LF.TenMomentEq
                        0.5 * (
                            Float64(u_arr[i, j, k, LF.iFluidPxx(Eq, f)]) +
                                Float64(u_arr[i, j, k, LF.iFluidPyy(Eq, f)]) +
                                Float64(u_arr[i, j, k, LF.iFluidPzz(Eq, f)])
                        )
                    else
                        inv_gm1[f] * Float64(u_arr[i, j, k, LF.iFluidP(Eq, f)])
                    end
                    s5 += (ei + ek) * dV
                end
                bx = Float64(u_arr[i, j, k, LF.iBx(Eq)])
                by = Float64(u_arr[i, j, k, LF.iBy(Eq)])
                bz = Float64(u_arr[i, j, k, LF.iBz(Eq)])
                ex = Float64(u_arr[i, j, k, LF.iEx(Eq)])
                ey = Float64(u_arr[i, j, k, LF.iEy(Eq)])
                ez = Float64(u_arr[i, j, k, LF.iEz(Eq)])
                eb = 0.5 * (bx * bx + by * by + bz * bz)
                ee = 0.5 * (ex * ex + ey * ey + ez * ez) * inv_c2
                s6 += (eb + ee) * dV

                db = 0.0
                active[1] && (db += 0.5 * (u_arr[i + 1, j, k, LF.iBx(Eq)] - u_arr[i - 1, j, k, LF.iBx(Eq)]) * inv_dx[1])
                active[2] && (db += 0.5 * (u_arr[i, j + 1, k, LF.iBy(Eq)] - u_arr[i, j - 1, k, LF.iBy(Eq)]) * inv_dx[2])
                active[3] && (db += 0.5 * (u_arr[i, j, k + 1, LF.iBz(Eq)] - u_arr[i, j, k - 1, LF.iBz(Eq)]) * inv_dx[3])
                adb = abs(db)
                adb > s7 && (s7 = adb)
            end
        end
        idx += stride
    end

    @inbounds begin
        smem[lid, 1] = s1; smem[lid, 2] = s2; smem[lid, 3] = s3; smem[lid, 4] = s4
        smem[lid, 5] = s5; smem[lid, 6] = s6; smem[lid, 7] = s7
    end
    @synchronize()
    s = 128
    @inbounds while s >= 1
        if lid <= s
            for c in 1:6
                smem[lid, c] += smem[lid + s, c]
            end
            other = smem[lid + s, 7]
            other > smem[lid, 7] && (smem[lid, 7] = other)
        end
        @synchronize()
        s >>= 1
    end
    @inbounds if lid == 1
        base = (gid - 1) * 7
        for c in 1:7
            out[base + c] = smem[1, c]
        end
    end
end

function LF._gpu_compute_totals_moment(solver::LF.FluidSolver{Eq})::NamedTuple{(:mass, :momentum, :fluid_energy, :em_energy, :total_energy, :max_div_b), Tuple{Float64, NTuple{3, Float64}, Float64, Float64, Float64, Float64}} where {Eq}
    cache = _get_gpu_cache(solver)
    phys = solver.phys
    nf = LF.nfluid(Eq)
    active = solver.grid.active_dirs
    inv_c2 = 1.0 / phys.c_light2
    inv_gm1 = if Eq <: LF.TenMomentEq
        NTuple{nf, Float64}(ntuple(_ -> 1.5, Val(nf)))
    else
        NTuple{nf, Float64}(ntuple(f -> Float64(phys.inv_gamma_m1[f]), Val(nf)))
    end
    m1 = 0.0; m2 = 0.0; m3 = 0.0; m4 = 0.0; m5 = 0.0; m6 = 0.0; m7 = 0.0

    for lev in 0:(LF.n_levels(solver.grid) - 1)
        l = lev + 1
        u_desc = cache.u_new[l]
        cs_desc = cache.cs[l]
        n_fabs = u_desc.n_fabs
        n_fabs == 0 && continue
        mx, my, mz = Int.(u_desc.max_valid_dims)
        n_tot = mx * my * mz * n_fabs
        n_tot == 0 && continue
        ngroups = clamp(cld(n_tot, 256), 1, _RED_MAX_GROUPS)
        stride = ngroups * 256
        dV = LF.cell_volume(solver.grid, lev)
        inv_dx = AMReX.inv_cell_size(solver.grid, lev)
        _totals_moment_pass1_kernel!(cache.backend)(
            cache.d_red, u_desc.entries, cs_desc.entries, mx, my, mz, n_tot, stride,
            dV, inv_dx, active, inv_gm1, inv_c2, Val(Eq), Val(nf);
            ndrange = stride, workgroupsize = 256,
        )
        if ngroups > 1
            _red_sum_max_pass2_kernel!(cache.backend)(
                cache.d_red, ngroups, 6, 7;
                ndrange = 7 * 256, workgroupsize = 256,
            )
        end
        AMReX.sync_julia_stream!()
        h = Array(@view cache.d_red[1:7])
        m1 += h[1]; m2 += h[2]; m3 += h[3]; m4 += h[4]
        m5 += h[5]; m6 += h[6]
        h[7] > m7 && (m7 = h[7])
    end

    mass = AMReX.parallel_reduce_sum_real(m1)
    mx_tot = AMReX.parallel_reduce_sum_real(m2)
    my_tot = AMReX.parallel_reduce_sum_real(m3)
    mz_tot = AMReX.parallel_reduce_sum_real(m4)
    fluid_energy = AMReX.parallel_reduce_sum_real(m5)
    em_energy = AMReX.parallel_reduce_sum_real(m6)
    max_div_b = AMReX.parallel_reduce_max_real(m7)
    return (; mass, momentum = (mx_tot, my_tot, mz_tot), fluid_energy, em_energy, total_energy = fluid_energy + em_energy, max_div_b)
end

@kernel function _totals_generic_pass1_kernel!(
        out,
        @Const(u_entries),
        @Const(cs_entries),
        @Const(max_nx::Int), @Const(max_ny::Int), @Const(max_nz::Int),
        @Const(n_tot::Int), @Const(stride::Int),
        @Const(dV::Float64), ::Val{Eq}, ::Val{NF},
    ) where {Eq, NF}
    lid = @index(Local, Linear)
    gid = @index(Group, Linear)
    smem = @localmem Float64 (256,)
    acc = 0.0
    idx = (gid - 1) * 256 + lid
    @inbounds while idx <= n_tot
        tx0, ty0, tz0, fab_idx = _decode_linear_cell(idx - 1, max_nx, max_ny, max_nz)
        ue = u_entries[fab_idx]
        if tx0 < Int(ue.valid_dims[1]) && ty0 < Int(ue.valid_dims[2]) && tz0 < Int(ue.valid_dims[3])
            i = Int(ue.valid_lo[1]) + tx0
            j = Int(ue.valid_lo[2]) + ty0
            k = Int(ue.valid_lo[3]) + tz0
            if Bit.is_true_leaf(cs_entries[fab_idx].arr[i, j, k, 1])
                for f in 1:NF
                    acc += ue.arr[i, j, k, LF.iFluidRho(Eq, f)] * dV
                end
            end
        end
        idx += stride
    end
    @inbounds smem[lid] = acc
    @synchronize()
    s = 128
    @inbounds while s >= 1
        if lid <= s
            smem[lid] += smem[lid + s]
        end
        @synchronize()
        s >>= 1
    end
    @inbounds if lid == 1
        out[gid] = smem[1]
    end
end

function LF._gpu_compute_totals_generic(solver::LF.FluidSolver{Eq})::NamedTuple{(:mass,), Tuple{Float64}} where {Eq}
    cache = _get_gpu_cache(solver)
    nf = LF.nfluid(Eq)
    mass_local = 0.0
    for lev in 0:(LF.n_levels(solver.grid) - 1)
        l = lev + 1
        u_desc = cache.u_new[l]
        cs_desc = cache.cs[l]
        n_fabs = u_desc.n_fabs
        n_fabs == 0 && continue
        mx, my, mz = Int.(u_desc.max_valid_dims)
        n_tot = mx * my * mz * n_fabs
        n_tot == 0 && continue
        ngroups = clamp(cld(n_tot, 256), 1, _RED_MAX_GROUPS)
        stride = ngroups * 256
        dV = LF.cell_volume(solver.grid, lev)
        _totals_generic_pass1_kernel!(cache.backend)(
            cache.d_red, u_desc.entries, cs_desc.entries, mx, my, mz, n_tot, stride, dV, Val(Eq), Val(nf);
            ndrange = stride, workgroupsize = 256,
        )
        if ngroups > 1
            _red_sum_pass2_kernel!(cache.backend)(
                cache.d_red, ngroups, 1;
                ndrange = 256, workgroupsize = 256,
            )
        end
        AMReX.sync_julia_stream!()
        mass_local += Float64(Array(@view cache.d_red[1:1])[1])
    end
    mass = AMReX.parallel_reduce_sum_real(mass_local)
    return (; mass)
end

# ------------------------------------------------------------------------------
# 2. Virtual Satellites (sample_point) & Ground Magnetometer (Biot-Savart)
# ------------------------------------------------------------------------------

@kernel function _sample_point_kernel!(
        d_sample,
        @Const(u_entries),
        @Const(ic::Int), @Const(jc::Int), @Const(kc::Int),
        @Const(i0::Int), @Const(j0::Int), @Const(k0::Int),
        @Const(i1::Int), @Const(j1::Int), @Const(k1::Int),
        @Const(wx::Float64), @Const(wy::Float64), @Const(wz::Float64),
        ::Val{NV},
    ) where {NV}
    fab_idx = @index(Global, Linear)
    ue = @inbounds u_entries[fab_idx]
    lo1 = Int(ue.valid_lo[1]); hi1 = lo1 + Int(ue.valid_dims[1]) - 1
    lo2 = Int(ue.valid_lo[2]); hi2 = lo2 + Int(ue.valid_dims[2]) - 1
    lo3 = Int(ue.valid_lo[3]); hi3 = lo3 + Int(ue.valid_dims[3]) - 1
    if lo1 <= ic <= hi1 && lo2 <= jc <= hi2 && lo3 <= kc <= hi3
        arr = ue.arr
        @inbounds for n in 1:NV
            c00 = (1.0 - wx) * arr[i0, j0, k0, n] + wx * arr[i1, j0, k0, n]
            c10 = (1.0 - wx) * arr[i0, j1, k0, n] + wx * arr[i1, j1, k0, n]
            c01 = (1.0 - wx) * arr[i0, j0, k1, n] + wx * arr[i1, j0, k1, n]
            c11 = (1.0 - wx) * arr[i0, j1, k1, n] + wx * arr[i1, j1, k1, n]
            c0 = (1.0 - wy) * c00 + wy * c10
            c1 = (1.0 - wy) * c01 + wy * c11
            d_sample[n] = (1.0 - wz) * c0 + wz * c1
        end
        @inbounds d_sample[NV + 1] = 1.0
    end
end

function LF._gpu_sample_point_interior(
        solver::LF.FluidSolver{Eq}, xyz::NTuple{3, Float64}, ::Val{NV},
    )::SVector{NV, Float64} where {Eq, NV}
    cache = _get_gpu_cache(solver)
    active = solver.grid.active_dirs
    d_sample = cache.d_sample

    for lev in (LF.n_levels(solver.grid) - 1):-1:0
        plo = AMReX.prob_lo(solver.grid, lev)
        phi = AMReX.prob_hi(solver.grid, lev)
        dx = AMReX.cell_size(solver.grid, lev)

        rx_rel = active[1] ? (xyz[1] - plo[1]) / dx[1] : 0.0
        ry_rel = active[2] ? (xyz[2] - plo[2]) / dx[2] : 0.0
        rz_rel = active[3] ? (xyz[3] - plo[3]) / dx[3] : 0.0

        ic = active[1] ? (c = floor(Int, rx_rel); xyz[1] == phi[1] ? min(c, round(Int, (phi[1] - plo[1]) / dx[1]) - 1) : c) : 0
        jc = active[2] ? (c = floor(Int, ry_rel); xyz[2] == phi[2] ? min(c, round(Int, (phi[2] - plo[2]) / dx[2]) - 1) : c) : 0
        kc = active[3] ? (c = floor(Int, rz_rel); xyz[3] == phi[3] ? min(c, round(Int, (phi[3] - plo[3]) / dx[3]) - 1) : c) : 0

        fi = active[1] ? (rx_rel - 0.5) : 0.0
        fj = active[2] ? (ry_rel - 0.5) : 0.0
        fk = active[3] ? (rz_rel - 0.5) : 0.0
        i0 = floor(Int, fi); j0 = floor(Int, fj); k0 = floor(Int, fk)
        wx = fi - i0; wy = fj - j0; wz = fk - k0
        i1 = active[1] ? (i0 + 1) : i0
        j1 = active[2] ? (j0 + 1) : j0
        k1 = active[3] ? (k0 + 1) : k0

        fill!(d_sample, 0.0)
        u_desc = cache.u_new[lev + 1]
        if u_desc.n_fabs > 0
            _sample_point_kernel!(cache.backend)(
                d_sample, u_desc.entries, ic, jc, kc, i0, j0, k0, i1, j1, k1, wx, wy, wz, Val(NV);
                ndrange = u_desc.n_fabs, workgroupsize = min(u_desc.n_fabs, 64),
            )
            AMReX.sync_julia_stream!()
        end
        h = Array(d_sample)
        found = h[NV + 1] > 0.0 ? 1.0 : 0.0
        any_found = AMReX.parallel_reduce_sum_real(found)
        if any_found > 0.0
            inv_found = 1.0 / any_found
            out = ntuple(n -> AMReX.parallel_reduce_sum_real(found > 0.0 ? h[n] : 0.0) * inv_found, Val(NV))
            return SVector{NV, Float64}(out)
        end
    end
    return zero(SVector{NV, Float64})
end

@kernel function _ground_mag_pass1_kernel!(
        out,
        @Const(u_entries),
        @Const(cs_entries),
        @Const(max_nx::Int), @Const(max_ny::Int), @Const(max_nz::Int),
        @Const(n_tot::Int), @Const(stride::Int),
        @Const(plo::NTuple{3, Float64}), @Const(dx::NTuple{3, Float64}), @Const(inv_dx::NTuple{3, Float64}),
        @Const(active::NTuple{3, Bool}), @Const(station_xyz::NTuple{3, Float64}),
        @Const(rmin2::Float64), @Const(inv4pi_dV::Float64), ::Val{Eq},
    ) where {Eq}
    lid = @index(Local, Linear)
    gid = @index(Group, Linear)
    smem = @localmem Float64 (256, 3)

    dbx = 0.0; dby = 0.0; dbz = 0.0
    idx = (gid - 1) * 256 + lid
    @inbounds while idx <= n_tot
        tx0, ty0, tz0, fab_idx = _decode_linear_cell(idx - 1, max_nx, max_ny, max_nz)
        ue = u_entries[fab_idx]
        if tx0 < Int(ue.valid_dims[1]) && ty0 < Int(ue.valid_dims[2]) && tz0 < Int(ue.valid_dims[3])
            i = Int(ue.valid_lo[1]) + tx0
            j = Int(ue.valid_lo[2]) + ty0
            k = Int(ue.valid_lo[3]) + tz0
            if Bit.is_true_leaf(cs_entries[fab_idx].arr[i, j, k, 1])
                xc, yc, zc = LF.cell_center(plo, dx, i, j, k)
                if xc * xc + yc * yc + zc * zc >= rmin2
                    rx_s = station_xyz[1] - xc
                    ry_s = station_xyz[2] - yc
                    rz_s = station_xyz[3] - zc
                    dist2 = rx_s * rx_s + ry_s * ry_s + rz_s * rz_s
                    if dist2 >= 1.0e-12
                        u_arr = ue.arr
                        dBz_dy = active[2] ? 0.5 * (u_arr[i, j + 1, k, LF.iBz(Eq)] - u_arr[i, j - 1, k, LF.iBz(Eq)]) * inv_dx[2] : 0.0
                        dBy_dz = active[3] ? 0.5 * (u_arr[i, j, k + 1, LF.iBy(Eq)] - u_arr[i, j, k - 1, LF.iBy(Eq)]) * inv_dx[3] : 0.0
                        dBx_dz = active[3] ? 0.5 * (u_arr[i, j, k + 1, LF.iBx(Eq)] - u_arr[i, j, k - 1, LF.iBx(Eq)]) * inv_dx[3] : 0.0
                        dBz_dx = active[1] ? 0.5 * (u_arr[i + 1, j, k, LF.iBz(Eq)] - u_arr[i - 1, j, k, LF.iBz(Eq)]) * inv_dx[1] : 0.0
                        dBy_dx = active[1] ? 0.5 * (u_arr[i + 1, j, k, LF.iBy(Eq)] - u_arr[i - 1, j, k, LF.iBy(Eq)]) * inv_dx[1] : 0.0
                        dBx_dy = active[2] ? 0.5 * (u_arr[i, j + 1, k, LF.iBx(Eq)] - u_arr[i, j - 1, k, LF.iBx(Eq)]) * inv_dx[2] : 0.0
                        jx = dBz_dy - dBy_dz
                        jy = dBx_dz - dBz_dx
                        jz = dBy_dx - dBx_dy
                        fac = inv4pi_dV / (dist2 * sqrt(dist2))
                        dbx += fac * (jy * rz_s - jz * ry_s)
                        dby += fac * (jz * rx_s - jx * rz_s)
                        dbz += fac * (jx * ry_s - jy * rx_s)
                    end
                end
            end
        end
        idx += stride
    end

    @inbounds begin
        smem[lid, 1] = dbx; smem[lid, 2] = dby; smem[lid, 3] = dbz
    end
    @synchronize()
    s = 128
    @inbounds while s >= 1
        if lid <= s
            smem[lid, 1] += smem[lid + s, 1]
            smem[lid, 2] += smem[lid + s, 2]
            smem[lid, 3] += smem[lid + s, 3]
        end
        @synchronize()
        s >>= 1
    end
    @inbounds if lid == 1
        base = (gid - 1) * 3
        out[base + 1] = smem[1, 1]
        out[base + 2] = smem[1, 2]
        out[base + 3] = smem[1, 3]
    end
end

function LF._gpu_compute_ground_mag(
        solver::LF.FluidSolver{Eq}, station_xyz::NTuple{3, Float64}, r_min::Float64,
    )::SVector{3, Float64} where {Eq}
    cache = _get_gpu_cache(solver)
    rmin2 = r_min * r_min
    inv_4pi = 1.0 / (4.0 * π)
    active = solver.grid.active_dirs
    sx = 0.0; sy = 0.0; sz = 0.0

    for lev in 0:(LF.n_levels(solver.grid) - 1)
        l = lev + 1
        u_desc = cache.u_new[l]
        cs_desc = cache.cs[l]
        n_fabs = u_desc.n_fabs
        n_fabs == 0 && continue
        mx, my, mz = Int.(u_desc.max_valid_dims)
        n_tot = mx * my * mz * n_fabs
        n_tot == 0 && continue
        ngroups = clamp(cld(n_tot, 256), 1, _RED_MAX_GROUPS)
        stride = ngroups * 256
        plo = AMReX.prob_lo(solver.grid, lev)
        dx = AMReX.cell_size(solver.grid, lev)
        inv_dx = AMReX.inv_cell_size(solver.grid, lev)
        inv4pi_dV = inv_4pi * LF.cell_volume(solver.grid, lev)
        _ground_mag_pass1_kernel!(cache.backend)(
            cache.d_red, u_desc.entries, cs_desc.entries, mx, my, mz, n_tot, stride,
            plo, dx, inv_dx, active, station_xyz, rmin2, inv4pi_dV, Val(Eq);
            ndrange = stride, workgroupsize = 256,
        )
        if ngroups > 1
            _red_sum_pass2_kernel!(cache.backend)(
                cache.d_red, ngroups, 3;
                ndrange = 3 * 256, workgroupsize = 256,
            )
        end
        AMReX.sync_julia_stream!()
        h = Array(@view cache.d_red[1:3])
        sx += h[1]; sy += h[2]; sz += h[3]
    end
    return SVector{3, Float64}(
        AMReX.parallel_reduce_sum_real(sx),
        AMReX.parallel_reduce_sum_real(sy),
        AMReX.parallel_reduce_sum_real(sz),
    )
end

# ------------------------------------------------------------------------------
# 3. MHD-PIC Coupling Kernels
# ------------------------------------------------------------------------------

@kernel function _extract_pic_kernel!(
        b_entries, m_entries, @Const(u_entries), @Const(b0_entries),
        @Const(max_nz::Int), @Const(plo::NTuple{3, FT}), @Const(dx::NTuple{3, FT}),
        phys, ::Val{Eq},
    ) where {FT <: AbstractFloat, Eq}
    tx, ty, zf = @index(Global, NTuple)
    fab_idx = (zf - 1) ÷ max_nz + 1
    tz = (zf - 1) % max_nz + 1
    ue = @inbounds u_entries[fab_idx]
    if tx <= Int(ue.valid_dims[1]) && ty <= Int(ue.valid_dims[2]) && tz <= Int(ue.valid_dims[3])
        i = Int(ue.valid_lo[1]) + tx - 1; j = Int(ue.valid_lo[2]) + ty - 1; k = Int(ue.valid_lo[3]) + tz - 1

        z0 = zero(FT)
        tiny = FT === Float64 ? 1.0e-30 : FT(1.0e-20)
        b0 = if b0_entries !== nothing
            b0_arr = @inbounds b0_entries[fab_idx].arr
            @inbounds (b0_arr[i, j, k, 1], b0_arr[i, j, k, 2], b0_arr[i, j, k, 3])
        elseif LF.has_b0(phys)
            LF.eval_b0(phys, LF.cell_center(plo, dx, i, j, k)...)
        else
            (z0, z0, z0)
        end

        u_arr = ue.arr
        b_arr = @inbounds b_entries[fab_idx].arr
        m_arr = @inbounds m_entries[fab_idx].arr
        @inbounds begin
            b_arr[i, j, k, 1] = u_arr[i, j, k, LF.iBx(Eq)] + b0[1]
            b_arr[i, j, k, 2] = u_arr[i, j, k, LF.iBy(Eq)] + b0[2]
            b_arr[i, j, k, 3] = u_arr[i, j, k, LF.iBz(Eq)] + b0[3]
            rho = max(tiny, u_arr[i, j, k, LF.iRho(Eq)])
            inv_rho = one(FT) / rho
            m_arr[i, j, k, 1] = rho
            m_arr[i, j, k, 2] = u_arr[i, j, k, LF.iRhoUx(Eq)] * inv_rho
            m_arr[i, j, k, 3] = u_arr[i, j, k, LF.iRhoUy(Eq)] * inv_rho
            m_arr[i, j, k, 4] = u_arr[i, j, k, LF.iRhoUz(Eq)] * inv_rho
            m_arr[i, j, k, 5] = u_arr[i, j, k, LF.iP(Eq)]
        end
    end
end

function LF._gpu_extract_pic_coupling_state!(
        dst_B::AMReX.JlMultiFab, dst_moments::AMReX.JlMultiFab,
        solver::LF.FluidSolver{Eq}, lev::Int,
    )::Nothing where {Eq}
    cache = _get_gpu_cache(solver)
    l = lev + 1
    u_desc = cache.u_new[l]
    n_fabs = u_desc.n_fabs
    n_fabs == 0 && return nothing
    mx, my, mz = Int.(u_desc.max_valid_dims)
    (mx == 0 || my == 0 || mz == 0) && return nothing

    b_desc = _get_desc(dst_B)
    m_desc = _get_desc(dst_moments)
    tab_b0 = _needs_tabulated_b0(solver.phys)
    b0_entries = tab_b0 ? cache.b0_cell_descs[l].entries : nothing
    plo = _AMREX_FT.(AMReX.prob_lo(solver.grid, lev))
    dx = _AMREX_FT.(AMReX.cell_size(solver.grid, lev))
    mzf = mz * n_fabs
    wg = _choose_wg(mx, my, mzf; max_threads = 256)

    _extract_pic_kernel!(cache.backend)(
        b_desc.entries, m_desc.entries, u_desc.entries, b0_entries,
        mz, plo, dx, cache.phys_dev, Val(Eq);
        ndrange = (mx, my, mzf), workgroupsize = wg,
    )
    return nothing
end

@kernel function _inject_pic_kernel!(
        u_entries, @Const(cs_entries), @Const(b_entries), @Const(m_entries), @Const(b0_entries),
        @Const(max_nz::Int), @Const(plo::NTuple{3, FT}), @Const(dx::NTuple{3, FT}),
        phys, @Const(alpha::FT), ::Val{Eq},
    ) where {FT <: AbstractFloat, Eq}
    tx, ty, zf = @index(Global, NTuple)
    fab_idx = (zf - 1) ÷ max_nz + 1
    tz = (zf - 1) % max_nz + 1
    ue = @inbounds u_entries[fab_idx]
    if tx <= Int(ue.valid_dims[1]) && ty <= Int(ue.valid_dims[2]) && tz <= Int(ue.valid_dims[3])
        i = Int(ue.valid_lo[1]) + tx - 1; j = Int(ue.valid_lo[2]) + ty - 1; k = Int(ue.valid_lo[3]) + tz - 1

        if Bit.is_pic_active(@inbounds cs_entries[fab_idx].arr[i, j, k, 1])
            z0 = zero(FT)
            b0 = if b0_entries !== nothing
                b0_arr = @inbounds b0_entries[fab_idx].arr
                @inbounds (b0_arr[i, j, k, 1], b0_arr[i, j, k, 2], b0_arr[i, j, k, 3])
            elseif LF.has_b0(phys)
                LF.eval_b0(phys, LF.cell_center(plo, dx, i, j, k)...)
            else
                (z0, z0, z0)
            end

            om = one(FT) - alpha
            u_arr = ue.arr
            b_arr = @inbounds b_entries[fab_idx].arr
            m_arr = @inbounds m_entries[fab_idx].arr
            @inbounds begin
                rho = m_arr[i, j, k, 1]
                u_arr[i, j, k, LF.iRho(Eq)] = om * u_arr[i, j, k, LF.iRho(Eq)] + alpha * rho
                u_arr[i, j, k, LF.iRhoUx(Eq)] = om * u_arr[i, j, k, LF.iRhoUx(Eq)] + alpha * rho * m_arr[i, j, k, 2]
                u_arr[i, j, k, LF.iRhoUy(Eq)] = om * u_arr[i, j, k, LF.iRhoUy(Eq)] + alpha * rho * m_arr[i, j, k, 3]
                u_arr[i, j, k, LF.iRhoUz(Eq)] = om * u_arr[i, j, k, LF.iRhoUz(Eq)] + alpha * rho * m_arr[i, j, k, 4]
                u_arr[i, j, k, LF.iBx(Eq)] = om * u_arr[i, j, k, LF.iBx(Eq)] + alpha * (b_arr[i, j, k, 1] - b0[1])
                u_arr[i, j, k, LF.iBy(Eq)] = om * u_arr[i, j, k, LF.iBy(Eq)] + alpha * (b_arr[i, j, k, 2] - b0[2])
                u_arr[i, j, k, LF.iBz(Eq)] = om * u_arr[i, j, k, LF.iBz(Eq)] + alpha * (b_arr[i, j, k, 3] - b0[3])
                u_arr[i, j, k, LF.iP(Eq)] = om * u_arr[i, j, k, LF.iP(Eq)] + alpha * m_arr[i, j, k, 5]
            end
        end
    end
end

function LF._gpu_inject_pic_feedback!(
        solver::LF.FluidSolver{Eq}, src_B::AMReX.JlMultiFab,
        src_moments::AMReX.JlMultiFab, lev::Int, alpha::Float64,
    )::Nothing where {Eq}
    cache = _get_gpu_cache(solver)
    l = lev + 1
    u_desc = cache.u_new[l]
    cs_desc = cache.cs[l]
    n_fabs = u_desc.n_fabs
    n_fabs == 0 && return nothing
    mx, my, mz = Int.(u_desc.max_valid_dims)
    (mx == 0 || my == 0 || mz == 0) && return nothing

    b_desc = _get_desc(src_B)
    m_desc = _get_desc(src_moments)
    tab_b0 = _needs_tabulated_b0(solver.phys)
    b0_entries = tab_b0 ? cache.b0_cell_descs[l].entries : nothing
    plo = _AMREX_FT.(AMReX.prob_lo(solver.grid, lev))
    dx = _AMREX_FT.(AMReX.cell_size(solver.grid, lev))
    mzf = mz * n_fabs
    wg = _choose_wg(mx, my, mzf; max_threads = 256)

    _inject_pic_kernel!(cache.backend)(
        u_desc.entries, cs_desc.entries, b_desc.entries, m_desc.entries, b0_entries,
        mz, plo, dx, cache.phys_dev, _AMREX_FT(alpha), Val(Eq);
        ndrange = (mx, my, mzf), workgroupsize = wg,
    )
    return nothing
end
