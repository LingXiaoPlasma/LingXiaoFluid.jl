# Numerical flux dispatch types & HLL/HLLD helpers (matching FLX FluxType.h & MhdPhysics.h)

abstract type AbstractFluxScheme end
struct RusanovFlux <: AbstractFluxScheme end
struct LindeFlux <: AbstractFluxScheme end
struct SokolovFlux <: AbstractFluxScheme end
struct HlldFlux <: AbstractFluxScheme end

@inline function make_flux_scheme(ft::FluxSchemeType)
    ft == FLUX_RUSANOV && return RusanovFlux()
    ft == FLUX_LINDE && return LindeFlux()
    ft == FLUX_SOKOLOV && return SokolovFlux()
    return HlldFlux()
end

"""
    hll_combine(c_left, c_right, fL, fR, uL, uR, unL, unR) -> (flux, face_un, weight_left)

HLL-type numerical flux combination used by Linde (HLLE) and Sokolov (Artificial Wind).
"""
@inline function hll_combine(
        c_left::T, c_right::T,
        fL::SVector{NF, T}, fR::SVector{NF, T},
        uL::SVector{NF, T}, uR::SVector{NF, T},
        unL::T, unR::T,
    ) where {NF, T <: AbstractFloat}
    denom = c_right - c_left
    wL = denom > zero(T) ? c_right / denom : T(0.5)
    wR = one(T) - wL
    diff = c_right * wR
    flux = wR * fR + wL * fL - diff * (uR - uL)
    face_un = wR * unR + wL * unL
    return flux, face_un, wL
end

@inline function _centered_curl_b(
        arr, i::Int, j::Int, k::Int,
        ibx::Int, iby::Int, ibz::Int,
        inv_dx::NTuple{3, T}, active::NTuple{3, Bool},
    )::NTuple{3, T} where {T <: AbstractFloat}
    z0 = zero(T)
    half = T(0.5)
    @inbounds begin
        dBz_dy = active[2] ? half * (arr[i, j + 1, k, ibz] - arr[i, j - 1, k, ibz]) * inv_dx[2] : z0
        dBy_dz = active[3] ? half * (arr[i, j, k + 1, iby] - arr[i, j, k - 1, iby]) * inv_dx[3] : z0
        dBx_dz = active[3] ? half * (arr[i, j, k + 1, ibx] - arr[i, j, k - 1, ibx]) * inv_dx[3] : z0
        dBz_dx = active[1] ? half * (arr[i + 1, j, k, ibz] - arr[i - 1, j, k, ibz]) * inv_dx[1] : z0
        dBy_dx = active[1] ? half * (arr[i + 1, j, k, iby] - arr[i - 1, j, k, iby]) * inv_dx[1] : z0
        dBx_dy = active[2] ? half * (arr[i, j + 1, k, ibx] - arr[i, j - 1, k, ibx]) * inv_dx[2] : z0
    end
    return (dBz_dy - dBy_dz, dBx_dz - dBz_dx, dBy_dx - dBx_dy)
end
