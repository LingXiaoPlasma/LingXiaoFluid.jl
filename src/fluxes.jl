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
        c_left::Float64, c_right::Float64,
        fL::SVector{NF, Float64}, fR::SVector{NF, Float64},
        uL::SVector{NF, Float64}, uR::SVector{NF, Float64},
        unL::Float64, unR::Float64,
    ) where {NF}
    denom = c_right - c_left
    wL = denom > 0.0 ? c_right / denom : 0.5
    wR = 1.0 - wL
    diff = c_right * wR
    flux = wR * fR + wL * fL - diff * (uR - uL)
    face_un = wR * unR + wL * unL
    return flux, face_un, wL
end
