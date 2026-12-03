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
