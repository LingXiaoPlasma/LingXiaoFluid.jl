# Magnetosphere-Ionosphere (MI) coupling type, interpolation helpers, and stubs
# (implemented in `ext/LingXiaoFluidIonosphereExt.jl` when `IonosphereElectrodynamics` is loaded).

function _iono_ext_missing(fn::AbstractString)
    throw(
        ArgumentError(
            "`LingXiaoFluid.$fn` requires `IonosphereElectrodynamics` (`using IonosphereElectrodynamics`) to load `LingXiaoFluidIonosphereExt`.",
        ),
    )
end

"""
    FluidIonosphereCoupler(solver::IonosphereSolver; r_fac, field_model = DipoleFieldModel(solver.frame),
                           cadence_steps = 1, cadence_dt = 0.0, fac_scale = 1.0,
                           u_scale = 1.0, u_max = Inf, active = true)

Coupler connecting a [`FluidSolver`](@ref) to an `IonosphereElectrodynamics.IonosphereSolver`.

All `(theta[i], phi[j])` FAC sample points at radius `r_fac` are pre-mapped on construction
and reduced across MPI ranks using batched `AMReX.parallel_reduce_sum_real_vec!` calls.

Requires `using IonosphereElectrodynamics` to load `LingXiaoFluidIonosphereExt`.
"""
mutable struct FluidIonosphereCoupler{FT <: AbstractFloat, FM, S}
    solver::S
    field_model::FM
    r_fac::Float64
    cadence_steps::Int
    cadence_dt::Float64
    last_solve_step::Int
    last_solve_time::Float64
    fac_scale::Float64
    u_scale::Float64
    u_max::Float64
    active::Bool
    jr_buf::Matrix{FT}
    flat_buf::Vector{Float64}
    found_mask::BitVector
    sample_pts::Vector{NTuple{3, Float64}}
    br_over_b::Vector{Float64}
    b_iono_mag::Vector{Float64}
    pt_valid::BitVector
    bc_cache_step::Int
    bc_cache_time::Float64
    bc_cache_valid::BitVector
    bc_cache_vel::Vector{Vector{Tuple{Int, Int, Int, SVector{3, Float64}}}}
end

FluidIonosphereCoupler(args...; kwargs...) = _iono_ext_missing("FluidIonosphereCoupler")

@inline function _cell_curl_b1(
        arr, i::Int, j::Int, k::Int,
        ibx::Int, iby::Int, ibz::Int,
        inv_dx::NTuple{3, Float64},
        active::NTuple{3, Bool},
    )::NTuple{3, Float64}
    ax = axes(arr, 1)
    ay = axes(arr, 2)
    az = axes(arr, 3)

    dBx_dy = 0.0; dBx_dz = 0.0
    dBy_dx = 0.0; dBy_dz = 0.0
    dBz_dx = 0.0; dBz_dy = 0.0

    @inbounds begin
        if active[1]
            im = max(first(ax), i - 1)
            ip = min(last(ax), i + 1)
            span = Float64(ip - im)
            if span > 0.0
                scale = inv_dx[1] / span
                dBy_dx = (arr[ip, j, k, iby] - arr[im, j, k, iby]) * scale
                dBz_dx = (arr[ip, j, k, ibz] - arr[im, j, k, ibz]) * scale
            end
        end
        if active[2]
            jm = max(first(ay), j - 1)
            jp = min(last(ay), j + 1)
            span = Float64(jp - jm)
            if span > 0.0
                scale = inv_dx[2] / span
                dBx_dy = (arr[i, jp, k, ibx] - arr[i, jm, k, ibx]) * scale
                dBz_dy = (arr[i, jp, k, ibz] - arr[i, jm, k, ibz]) * scale
            end
        end
        if active[3]
            km = max(first(az), k - 1)
            kp = min(last(az), k + 1)
            span = Float64(kp - km)
            if span > 0.0
                scale = inv_dx[3] / span
                dBx_dz = (arr[i, j, kp, ibx] - arr[i, j, km, ibx]) * scale
                dBy_dz = (arr[i, j, kp, iby] - arr[i, j, km, iby]) * scale
            end
        end
    end
    return (dBz_dy - dBy_dz, dBx_dz - dBz_dx, dBy_dx - dBx_dy)
end

@inline function _trilin_scalar(
        arr, i0::Int, j0::Int, k0::Int, i1::Int, j1::Int, k1::Int,
        wx::Float64, wy::Float64, wz::Float64, c::Int,
    )::Float64
    ax = axes(arr, 1); ay = axes(arr, 2); az = axes(arr, 3)
    xa = clamp(i0, first(ax), last(ax)); xb = clamp(i1, first(ax), last(ax))
    ya = clamp(j0, first(ay), last(ay)); yb = clamp(j1, first(ay), last(ay))
    za = clamp(k0, first(az), last(az)); zb = clamp(k1, first(az), last(az))
    @inbounds begin
        c00 = (1.0 - wx) * arr[xa, ya, za, c] + wx * arr[xb, ya, za, c]
        c10 = (1.0 - wx) * arr[xa, yb, za, c] + wx * arr[xb, yb, za, c]
        c01 = (1.0 - wx) * arr[xa, ya, zb, c] + wx * arr[xb, ya, zb, c]
        c11 = (1.0 - wx) * arr[xa, yb, zb, c] + wx * arr[xb, yb, zb, c]
        c0 = (1.0 - wy) * c00 + wy * c10
        c1 = (1.0 - wy) * c01 + wy * c11
        return (1.0 - wz) * c0 + wz * c1
    end
end

@inline function _trilin_curl_b1(
        arr, i0::Int, j0::Int, k0::Int, i1::Int, j1::Int, k1::Int,
        wx::Float64, wy::Float64, wz::Float64,
        ibx::Int, iby::Int, ibz::Int,
        inv_dx::NTuple{3, Float64},
        active::NTuple{3, Bool},
    )::NTuple{3, Float64}
    ax = axes(arr, 1); ay = axes(arr, 2); az = axes(arr, 3)
    xa = clamp(i0, first(ax), last(ax)); xb = clamp(i1, first(ax), last(ax))
    ya = clamp(j0, first(ay), last(ay)); yb = clamp(j1, first(ay), last(ay))
    za = clamp(k0, first(az), last(az)); zb = clamp(k1, first(az), last(az))

    j000 = _cell_curl_b1(arr, xa, ya, za, ibx, iby, ibz, inv_dx, active)
    j100 = _cell_curl_b1(arr, xb, ya, za, ibx, iby, ibz, inv_dx, active)
    j010 = _cell_curl_b1(arr, xa, yb, za, ibx, iby, ibz, inv_dx, active)
    j110 = _cell_curl_b1(arr, xb, yb, za, ibx, iby, ibz, inv_dx, active)
    j001 = _cell_curl_b1(arr, xa, ya, zb, ibx, iby, ibz, inv_dx, active)
    j101 = _cell_curl_b1(arr, xb, ya, zb, ibx, iby, ibz, inv_dx, active)
    j011 = _cell_curl_b1(arr, xa, yb, zb, ibx, iby, ibz, inv_dx, active)
    j111 = _cell_curl_b1(arr, xb, yb, zb, ibx, iby, ibz, inv_dx, active)

    return ntuple(3) do d
        c00 = (1.0 - wx) * j000[d] + wx * j100[d]
        c10 = (1.0 - wx) * j010[d] + wx * j110[d]
        c01 = (1.0 - wx) * j001[d] + wx * j101[d]
        c11 = (1.0 - wx) * j011[d] + wx * j111[d]
        c0 = (1.0 - wy) * c00 + wy * c10
        c1 = (1.0 - wy) * c01 + wy * c11
        (1.0 - wz) * c0 + wz * c1
    end
end

@inline _body_prim_state(phys::MhdPhysics) = phys.body_state
@inline _body_prim_state(phys::MultiIonPhysics) = phys.body_state
@inline _body_prim_state(phys::AbstractPhysics{Eq}) where {Eq} = _body_cons_state(phys)

@inline function _set_body_velocity_state(
        phys::MhdPhysics{Eq, NV}, w_body::SVector{NV, Float64}, u_xyz::SVector{3, Float64},
    )::SVector{NV, Float64} where {Eq, NV}
    w = Base.setindex(w_body, u_xyz[1], iRhoUx(Eq))
    w = Base.setindex(w, u_xyz[2], iRhoUy(Eq))
    w = Base.setindex(w, u_xyz[3], iRhoUz(Eq))
    return prim_to_cons_state(phys, w)
end

@inline function _set_body_velocity_state(
        phys::MultiIonPhysics{NF, UsePe, NV}, w_body::SVector{NV, Float64}, u_xyz::SVector{3, Float64},
    )::SVector{NV, Float64} where {NF, UsePe, NV}
    Eq = MultiIonEq{NF, UsePe}
    w = MVector{NV, Float64}(w_body)
    @inbounds for f in 1:NF
        w[iFluidMx(Eq, f)] = u_xyz[1]
        w[iFluidMy(Eq, f)] = u_xyz[2]
        w[iFluidMz(Eq, f)] = u_xyz[3]
    end
    return prim_to_cons_state(phys, SVector{NV, Float64}(w))
end

@inline function _set_body_velocity_state(
        phys::AbstractPhysics{Eq}, ::SVector{NV, Float64}, ::SVector{3, Float64},
    )::SVector{NV, Float64} where {Eq, NV}
    return _body_cons_state(phys)
end

"""
    extract_fac!(coupler::FluidIonosphereCoupler, solver::FluidSolver{Eq}) -> Matrix

Sample `J = ∇ × B1` and `B = B1 + B0` on the finest covering AMR level at every mapped
`r_fac` shell footpoint, project `J_parallel = (J ⋅ B) / |B|`, map `Jr` into
`coupler.jr_buf` using `|B_iono| / |B_fac| * (B_r_iono / |B_iono|)`, and reduce across MPI
ranks via batched `AMReX.parallel_reduce_sum_real_vec!`.

Requires `using IonosphereElectrodynamics` to load `LingXiaoFluidIonosphereExt`.
"""
function extract_fac! end
extract_fac!(args...; kwargs...) = _iono_ext_missing("extract_fac!")

"""
    update_ionosphere!(coupler::FluidIonosphereCoupler, solver::FluidSolver; force = false) -> Bool

Extract FACs when due according to `cadence_steps` / `cadence_dt` (or `force = true`) and
solve the global ionospheric potential equation. Returns `true` if a solve ran.

Requires `using IonosphereElectrodynamics` to load `LingXiaoFluidIonosphereExt`.
"""
function update_ionosphere! end
update_ionosphere!(args...; kwargs...) = _iono_ext_missing("update_ionosphere!")

"""
    apply_ionosphere_body_bc!(mf, grid::FluidGrid, lev::Int, phys::AbstractPhysics{Eq},
                              coupler::FluidIonosphereCoupler;
                              use_threading = false, tile_buf = nothing)

Apply mapped ionospheric `E × B + corotation` convection velocity inside planetary body cells
while keeping body density, pressure, and intrinsic magnetic perturbation fixed to
`phys.body_state`.

Requires `using IonosphereElectrodynamics` to load `LingXiaoFluidIonosphereExt`.
"""
function apply_ionosphere_body_bc! end
apply_ionosphere_body_bc!(args...; kwargs...) = _iono_ext_missing("apply_ionosphere_body_bc!")
