# 4-point stencil TVD slope limiters matching FLX include/numerics/Reconstruction.h

abstract type AbstractLimiter end
struct FirstOrderLimiter <: AbstractLimiter end
struct MinmodLimiter <: AbstractLimiter end
struct McLimiter <: AbstractLimiter end
struct Mc3Limiter <: AbstractLimiter end

@inline function make_limiter(lt::LimiterType, n_order::Int = 2)
    n_order <= 1 && return FirstOrderLimiter()
    lt == LIMITER_FIRST_ORDER && return FirstOrderLimiter()
    lt == LIMITER_MINMOD && return MinmodLimiter()
    lt == LIMITER_MC && return McLimiter()
    return Mc3Limiter()
end

@inline sign_quarter(a::Float64)::Float64 = copysign(0.25, a)

"""
    reconstruct(lim::AbstractLimiter, w1, w2, w3, w4, beta) -> (left, right)

Face-local TVD reconstruction on the 4-point stencil `(w1, w2, w3, w4)` at cells
`i-2, i-1, i, i+1` for face `i-1/2`, returning `(left, right)`.
Matches BATS-R-US / FLX `Reconstruction.h` formula-for-formula.
"""
@inline function reconstruct(
        ::FirstOrderLimiter,
        w1::Float64, w2::Float64, w3::Float64, w4::Float64, beta::Float64,
    )::Tuple{Float64, Float64}
    return (w2, w3)
end

@inline function reconstruct(
        ::MinmodLimiter,
        w1::Float64, w2::Float64, w3::Float64, w4::Float64, beta::Float64,
    )::Tuple{Float64, Float64}
    d21 = w2 - w1
    d32 = w3 - w2
    d43 = w4 - w3
    left = w2 + (sign_quarter(d21) + sign_quarter(d32)) * min(abs(d21), abs(d32))
    right = w3 - (sign_quarter(d32) + sign_quarter(d43)) * min(abs(d32), abs(d43))
    return (left, right)
end

@inline function reconstruct(
        ::McLimiter,
        w1::Float64, w2::Float64, w3::Float64, w4::Float64, beta::Float64,
    )::Tuple{Float64, Float64}
    d21 = w2 - w1
    d32 = w3 - w2
    d43 = w4 - w3
    left = w2 + (sign_quarter(d21) + sign_quarter(d32)) *
        min(beta * abs(d21), beta * abs(d32), 0.5 * abs(d21 + d32))
    right = w3 - (sign_quarter(d32) + sign_quarter(d43)) *
        min(beta * abs(d32), beta * abs(d43), 0.5 * abs(d32 + d43))
    return (left, right)
end

@inline function reconstruct(
        ::Mc3Limiter,
        w1::Float64, w2::Float64, w3::Float64, w4::Float64, beta::Float64,
    )::Tuple{Float64, Float64}
    c_third = 1.0 / 3.0
    d21 = w2 - w1
    d32 = w3 - w2
    d43 = w4 - w3
    left = w2 + (sign_quarter(d21) + sign_quarter(d32)) *
        min(beta * abs(d21), beta * abs(d32), c_third * abs(d21 + 2.0 * d32))
    right = w3 - (sign_quarter(d32) + sign_quarter(d43)) *
        min(beta * abs(d32), beta * abs(d43), c_third * abs(2.0 * d32 + d43))
    return (left, right)
end
