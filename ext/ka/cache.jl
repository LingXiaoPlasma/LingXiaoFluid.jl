# GPU descriptor/cache management, non-isbits B0 pre-tabulation, and reduction helpers

const _AMREX_FT = AMReX.AMREX_REAL_TYPE

struct _PreTabB0{FT <: AbstractFloat} <: LF.AbstractMagneticField
    val::NTuple{3, FT}
end

@inline (b::_PreTabB0{FT})(::FT, ::FT, ::FT) where {FT} = b.val

@inline _needs_tabulated_b0(::Any)::Bool = false

@inline function _needs_tabulated_b0(phys::LF.MhdPhysics{Eq, NV, UseB0, BF})::Bool where {Eq, NV, UseB0, BF}
    return UseB0 && BF !== Nothing && !isbitstype(BF)
end

@inline function _needs_tabulated_b0(
        ::LF.MultiIonPhysics{NF, UsePe, NV, UseB0, BF},
    )::Bool where {NF, UsePe, NV, UseB0, BF}
    return UseB0 && BF !== Nothing && !isbitstype(BF)
end

@inline function _needs_tabulated_b0(
        ::Union{
            LF.FiveMomentPhysics{NF, NV, UseB0, BF},
            LF.SixMomentPhysics{NF, NV, UseB0, BF},
            LF.TenMomentPhysics{NF, NV, UseB0, BF},
        },
    )::Bool where {NF, NV, UseB0, BF}
    return UseB0 && BF !== Nothing && !isbitstype(BF)
end

@inline function _with_b0_field(
        phys::LF.MhdPhysics{Eq, NV, UseB0, BF, RM, FT}, bf::NewBF,
    ) where {Eq, NV, UseB0, BF, RM, FT, NewBF}
    return LF.MhdPhysics{Eq, NV, UseB0, NewBF, RM, FT}(
        phys.gamma,
        phys.gamma_m1,
        phys.inv_gamma_m1,
        phys.gamma_e,
        phys.gamma_e_m1,
        phys.inv_gamma_e_m1,
        phys.use_hyp,
        phys.speed_hyp,
        phys.hyp_decay,
        phys.use_divb_source,
        phys.use_b0_source,
        phys.use_db_trick,
        phys.use_non_conservative,
        phys.use_electron_entropy,
        phys.use_electron_energy,
        phys.electron_per_mass,
        phys.use_boris,
        phys.use_boris_simple,
        phys.c_light_factor,
        phys.inv_clight2,
        phys.clight2,
        phys.tau_aniso,
        phys.eta_resist,
        phys.resistivity_model,
        phys.use_hall,
        phys.hall_factor,
        phys.rho_min,
        phys.p_min,
        phys.pe_min,
        phys.use_fofc_repair,
        phys.use_b0,
        phys.dipole_center,
        phys.dipole_moment,
        phys.body_state,
        phys.solar_wind,
        bf,
    )
end

@inline function _with_b0_field(
        phys::LF.MultiIonPhysics{NF, UsePe, NV, UseB0, BF, FT}, bf::NewBF,
    ) where {NF, UsePe, NV, UseB0, BF, FT, NewBF}
    return LF.MultiIonPhysics{NF, UsePe, NV, UseB0, NewBF, FT}(
        phys.gamma,
        phys.gamma_m1,
        phys.inv_gamma_m1,
        phys.gamma_e,
        phys.gamma_e_m1,
        phys.inv_gamma_e_m1,
        phys.mass_ion,
        phys.charge_ion,
        phys.q_over_m,
        phys.use_divb_source,
        phys.use_point_implicit,
        phys.beta_point_impl,
        phys.collision_rate,
        phys.rho_min,
        phys.p_min,
        phys.pe_min,
        phys.use_b0,
        phys.dipole_center,
        phys.dipole_moment,
        phys.body_state,
        phys.solar_wind,
        bf,
    )
end

@inline function _with_b0_field(
        phys::LF.FiveMomentPhysics{NF, NV, UseB0, BF, FT}, bf::NewBF,
    ) where {NF, NV, UseB0, BF, FT, NewBF}
    return LF.FiveMomentPhysics{NF, NV, UseB0, NewBF, FT}(
        phys.gamma,
        phys.gamma_m1,
        phys.inv_gamma_m1,
        phys.q_over_m,
        phys.c_light,
        phys.c_light2,
        phys.hyp_decay,
        phys.hyp_e_decay,
        phys.beta_point_impl,
        phys.rho_min,
        phys.p_min,
        phys.fixed_state,
        phys.body_state,
        bf,
    )
end

@inline function _with_b0_field(
        phys::LF.SixMomentPhysics{NF, NV, UseB0, BF, FT}, bf::NewBF,
    ) where {NF, NV, UseB0, BF, FT, NewBF}
    return LF.SixMomentPhysics{NF, NV, UseB0, NewBF, FT}(
        phys.gamma,
        phys.gamma_m1,
        phys.inv_gamma_m1,
        phys.q_over_m,
        phys.mass_per_charge,
        phys.c_light,
        phys.c_light2,
        phys.inv_c_light2,
        phys.hyp_decay,
        phys.hyp_e_decay,
        phys.use_point_implicit,
        phys.beta_point_impl,
        phys.use_non_conservative,
        phys.use_divb_source,
        phys.use_constant_tau,
        phys.tau_instability,
        phys.tau_global,
        phys.rho_min,
        phys.p_min,
        phys.fixed_state,
        phys.body_state,
        bf,
    )
end

@inline function _with_b0_field(
        phys::LF.TenMomentPhysics{NF, NV, UseB0, BF, FT}, bf::NewBF,
    ) where {NF, NV, UseB0, BF, FT, NewBF}
    return LF.TenMomentPhysics{NF, NV, UseB0, NewBF, FT}(
        phys.q_over_m,
        phys.c_light,
        phys.c_light2,
        phys.inv_c_light2,
        phys.hyp_decay,
        phys.hyp_e_decay,
        phys.use_point_implicit,
        phys.beta_point_impl,
        phys.k0,
        phys.nu_iso,
        phys.rho_min,
        phys.p_min,
        phys.fixed_state,
        phys.body_state,
        bf,
    )
end

# Module-level WeakKeyDict caching (BatchedMFDescriptor, max_fab_dims) keyed by
# owned MultiFab object identity so apply_outer_bc!/apply_body_bc!/coupling never
# re-upload FAB descriptor arrays during steady-state time stepping.
const _MF_DESC_CACHE = WeakKeyDict{Any, Any}()

function _compute_max_fab_dims(mf)::NTuple{3, Int32}
    raw = AMReX._collect_raw_fab_batch(mf)
    mx = Int32(0)
    my = Int32(0)
    mz = Int32(0)
    @inbounds for e in raw
        e.fab_nx > mx && (mx = e.fab_nx)
        e.fab_ny > my && (my = e.fab_ny)
        e.fab_nz > mz && (mz = e.fab_nz)
    end
    return (mx, my, mz)
end

function _get_desc_and_fabdims(mf)
    if mf isa AMReX.JlMultiFabAllocated || mf isa AMReX.JliMultiFabAllocated
        cached = get(_MF_DESC_CACHE, mf, nothing)
        if cached !== nothing
            return cached::Tuple{AMReX.BatchedMFDescriptor, NTuple{3, Int32}}
        end
        desc = AMReX.batched_mf_descriptor(mf)
        fdims = _compute_max_fab_dims(mf)
        pair = (desc, fdims)
        _MF_DESC_CACHE[mf] = pair
        return pair
    end
    desc = AMReX.batched_mf_descriptor(mf)
    return (desc, _compute_max_fab_dims(mf))
end

function _get_desc(mf)
    if mf isa AMReX.JlMultiFabAllocated || mf isa AMReX.JliMultiFabAllocated
        desc, _ = _get_desc_and_fabdims(mf)
        return desc
    end
    return AMReX.batched_mf_descriptor(mf)
end

@inline function _choose_wg(mx::Int, my::Int, mzf::Int; max_threads::Int = 128)::NTuple{3, Int}
    nx = clamp(mx, 1, 32)
    rem_y = max(1, max_threads ÷ nx)
    ny = clamp(my, 1, min(8, rem_y))
    nz = clamp(mzf, 1, max(1, max_threads ÷ (nx * ny)))
    return (nx, ny, nz)
end

const _RED_MAX_GROUPS = 512
const _RED_SLOTS = 8

mutable struct _SolverGpuCache{
        B, PDev, VT <: AbstractVector{Float64}, VI <: AbstractVector{Int32},
    }
    backend::B
    phys_dev::PDev
    u_new::Vector{AMReX.BatchedMFDescriptor}
    u_old::Vector{AMReX.BatchedMFDescriptor}
    cs::Vector{AMReX.BatchedMFDescriptor}
    fluxes::Vector{NTuple{3, AMReX.BatchedMFDescriptor}}
    face_B::Vector{NTuple{3, AMReX.BatchedMFDescriptor}}
    face_B_old::Vector{NTuple{3, AMReX.BatchedMFDescriptor}}
    edge_E::Vector{NTuple{3, AMReX.BatchedMFDescriptor}}
    b0_cell_mfs::Vector{AMReX.JlMultiFabAllocated}
    b0_cell_descs::Vector{AMReX.BatchedMFDescriptor}
    b0_face_mfs::Vector{NTuple{3, AMReX.JlMultiFabAllocated}}
    b0_face_descs::Vector{NTuple{3, AMReX.BatchedMFDescriptor}}
    d_nbad::VI
    d_red::VT
    d_sample::VT
end

function _populate_tabulated_b0!(
        b0_cell_mf::AMReX.JlMultiFabAllocated,
        b0_face_mfs::NTuple{3, AMReX.JlMultiFabAllocated},
        grid::LF.FluidGrid,
        lev::Int,
        phys::LF.AbstractPhysics,
    )
    plo = AMReX.prob_lo(grid, lev)
    dx = AMReX.cell_size(grid, lev)

    pinned_c = AMReX.pinned_multifab(b0_cell_mf)
    AMReX.each_fab(pinned_c; tiling = false) do _, _, arr
        ax, ay, az = axes(arr, 1), axes(arr, 2), axes(arr, 3)
        @inbounds for k in az, j in ay, i in ax
            xc, yc, zc = LF.cell_center(plo, dx, i, j, k)
            b0 = LF.eval_b0(phys, xc, yc, zc)
            arr[i, j, k, 1] = b0[1]
            arr[i, j, k, 2] = b0[2]
            arr[i, j, k, 3] = b0[3]
        end
    end
    AMReX.copy_mf_to_device!(b0_cell_mf, pinned_c; nghost = Int32(grid.config.n_ghost))

    for d in 1:3
        pinned_f = AMReX.pinned_multifab(b0_face_mfs[d])
        ox = d == 1 ? 0.0 : 0.5
        oy = d == 2 ? 0.0 : 0.5
        oz = d == 3 ? 0.0 : 0.5
        AMReX.each_fab(pinned_f; tiling = false) do _, _, arr
            ax, ay, az = axes(arr, 1), axes(arr, 2), axes(arr, 3)
            @inbounds for k in az, j in ay, i in ax
                xf = plo[1] + (i + ox) * dx[1]
                yf = plo[2] + (j + oy) * dx[2]
                zf = plo[3] + (k + oz) * dx[3]
                b0 = LF.eval_b0(phys, xf, yf, zf)
                arr[i, j, k, 1] = b0[1]
                arr[i, j, k, 2] = b0[2]
                arr[i, j, k, 3] = b0[3]
            end
        end
        AMReX.copy_mf_to_device!(b0_face_mfs[d], pinned_f; nghost = Int32(grid.config.n_ghost))
    end
    return nothing
end

function _build_solver_gpu_cache(solver::LF.FluidSolver{Eq})::_SolverGpuCache where {Eq}
    nlev = LF.n_levels(solver.grid)
    u_new = Vector{AMReX.BatchedMFDescriptor}(undef, nlev)
    u_old = Vector{AMReX.BatchedMFDescriptor}(undef, nlev)
    cs = Vector{AMReX.BatchedMFDescriptor}(undef, nlev)
    fluxes = Vector{NTuple{3, AMReX.BatchedMFDescriptor}}(undef, nlev)

    for l in 1:nlev
        u_new[l] = _get_desc(solver.state_new[l])
        u_old[l] = _get_desc(solver.state_old[l])
        cs[l] = _get_desc(solver.grid.cell_status[l])
        flx = solver.fluxes[l]
        fluxes[l] = (_get_desc(flx[1]), _get_desc(flx[2]), _get_desc(flx[3]))
    end

    use_ct = solver.solver_cfg.use_ct
    face_B = use_ct ? Vector{NTuple{3, AMReX.BatchedMFDescriptor}}(undef, nlev) : NTuple{3, AMReX.BatchedMFDescriptor}[]
    face_B_old = use_ct ? Vector{NTuple{3, AMReX.BatchedMFDescriptor}}(undef, nlev) : NTuple{3, AMReX.BatchedMFDescriptor}[]
    edge_E = use_ct ? Vector{NTuple{3, AMReX.BatchedMFDescriptor}}(undef, nlev) : NTuple{3, AMReX.BatchedMFDescriptor}[]
    if use_ct
        for l in 1:nlev
            fb = solver.face_B[l]
            fb0 = solver.face_B_old[l]
            ee = solver.edge_E[l]
            face_B[l] = (_get_desc(fb[1]), _get_desc(fb[2]), _get_desc(fb[3]))
            face_B_old[l] = (_get_desc(fb0[1]), _get_desc(fb0[2]), _get_desc(fb0[3]))
            edge_E[l] = (_get_desc(ee[1]), _get_desc(ee[2]), _get_desc(ee[3]))
        end
    end

    tab_b0 = _needs_tabulated_b0(solver.phys)
    b0_cell_mfs = tab_b0 ? Vector{AMReX.JlMultiFabAllocated}(undef, nlev) : AMReX.JlMultiFabAllocated[]
    b0_cell_descs = tab_b0 ? Vector{AMReX.BatchedMFDescriptor}(undef, nlev) : AMReX.BatchedMFDescriptor[]
    b0_face_mfs = tab_b0 ? Vector{NTuple{3, AMReX.JlMultiFabAllocated}}(undef, nlev) : NTuple{3, AMReX.JlMultiFabAllocated}[]
    b0_face_descs = tab_b0 ? Vector{NTuple{3, AMReX.BatchedMFDescriptor}}(undef, nlev) : NTuple{3, AMReX.BatchedMFDescriptor}[]
    if tab_b0
        ng = solver.grid.config.n_ghost
        ng_f = use_ct ? 1 : 0
        for lev in 0:(nlev - 1)
            l = lev + 1
            cmf = LF.allocate_cell_mf(solver.grid, lev, 3, ng; init_val = 0.0)
            fmf = (
                LF.allocate_face_mf(solver.grid, lev, 1, 3, ng_f; init_val = 0.0),
                LF.allocate_face_mf(solver.grid, lev, 2, 3, ng_f; init_val = 0.0),
                LF.allocate_face_mf(solver.grid, lev, 3, 3, ng_f; init_val = 0.0),
            )
            _populate_tabulated_b0!(cmf, fmf, solver.grid, lev, solver.phys)
            b0_cell_mfs[l] = cmf
            b0_cell_descs[l] = _get_desc(cmf)
            b0_face_mfs[l] = fmf
            b0_face_descs[l] = (_get_desc(fmf[1]), _get_desc(fmf[2]), _get_desc(fmf[3]))
        end
    end

    phys_dev = LF._to_precision(
        _AMREX_FT, tab_b0 ? _with_b0_field(solver.phys, nothing) : solver.phys,
    )
    backend = KA.get_backend(u_new[1].entries)
    d_nbad = KA.zeros(backend, Int32, 1)
    d_red = KA.zeros(backend, Float64, _RED_MAX_GROUPS * _RED_SLOTS)
    d_sample = KA.zeros(backend, Float64, LF.nvar(Eq) + 1)

    return _SolverGpuCache(
        backend,
        phys_dev,
        u_new,
        u_old,
        cs,
        fluxes,
        face_B,
        face_B_old,
        edge_E,
        b0_cell_mfs,
        b0_cell_descs,
        b0_face_mfs,
        b0_face_descs,
        d_nbad,
        d_red,
        d_sample,
    )
end

@inline function _get_gpu_cache(solver::LF.FluidSolver)::_SolverGpuCache
    c = solver._gpu_cache[]
    if c !== nothing && c isa _SolverGpuCache && length(c.u_new) == LF.n_levels(solver.grid)
        return c
    end
    nc = _build_solver_gpu_cache(solver)
    solver._gpu_cache[] = nc
    return nc
end

# Device-safe MultiFab BCs & totals 2-pass tree reductions
@kernel function _red_max_pass2_kernel!(
        buf, @Const(ngroups::Int),
    )
    lid = @index(Local, Linear)
    smem = @localmem Float64 (256,)
    v = -Inf
    idx = lid
    @inbounds while idx <= ngroups
        val = buf[idx]
        val > v && (v = val)
        idx += 256
    end
    @inbounds smem[lid] = v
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
        buf[1] = smem[1]
    end
end

@kernel function _red_sum_pass2_kernel!(
        buf, @Const(ngroups::Int), @Const(nslots::Int),
    )
    lid = @index(Local, Linear)
    slot = @index(Group, Linear)
    smem = @localmem Float64 (256,)
    acc = 0.0
    idx = lid
    @inbounds while idx <= ngroups
        acc += buf[(idx - 1) * nslots + slot]
        idx += 256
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
        buf[slot] = smem[1]
    end
end

@kernel function _red_sum_max_pass2_kernel!(
        buf, @Const(ngroups::Int), @Const(nsum_slots::Int), @Const(max_slot::Int),
    )
    lid = @index(Local, Linear)
    slot = @index(Group, Linear)
    nslots = nsum_slots + 1
    smem = @localmem Float64 (256,)
    if slot <= nsum_slots
        acc = 0.0
        idx = lid
        @inbounds while idx <= ngroups
            acc += buf[(idx - 1) * nslots + slot]
            idx += 256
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
            buf[slot] = smem[1]
        end
    elseif slot == max_slot
        mv = 0.0
        idx = lid
        @inbounds while idx <= ngroups
            val = buf[(idx - 1) * nslots + max_slot]
            val > mv && (mv = val)
            idx += 256
        end
        @inbounds smem[lid] = mv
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
            buf[max_slot] = smem[1]
        end
    end
end

@inline function _decode_linear_cell(idx0::Int, max_nx::Int, max_ny::Int, max_nz::Int)
    tx0 = idx0 % max_nx
    rem1 = idx0 ÷ max_nx
    ty0 = rem1 % max_ny
    rem2 = rem1 ÷ max_ny
    tz0 = rem2 % max_nz
    fab_idx = rem2 ÷ max_nz + 1
    return (tx0, ty0, tz0, fab_idx)
end

@inline function _decode_fab_xyz(tx::Int, ty::Int, zf::Int, max_nz::Int, entries)
    fab_idx = (zf - 1) ÷ max_nz + 1
    tz = (zf - 1) % max_nz + 1
    e = @inbounds entries[fab_idx]
    valid = tx <= Int(e.valid_dims[1]) && ty <= Int(e.valid_dims[2]) && tz <= Int(e.valid_dims[3])
    i = Int(e.valid_lo[1]) + tx - 1
    j = Int(e.valid_lo[2]) + ty - 1
    k = Int(e.valid_lo[3]) + tz - 1
    return (fab_idx, e, i, j, k, valid)
end
