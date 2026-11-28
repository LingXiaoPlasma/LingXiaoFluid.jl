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
@inline _fast_min(a::Float64, b::Float64)::Float64 = ifelse(a < b, a, b)
@inline _fast_min(a::Float64, b::Float64, c::Float64)::Float64 = _fast_min(_fast_min(a, b), c)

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
    left = w2 + (sign_quarter(d21) + sign_quarter(d32)) * _fast_min(abs(d21), abs(d32))
    right = w3 - (sign_quarter(d32) + sign_quarter(d43)) * _fast_min(abs(d32), abs(d43))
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
        _fast_min(beta * abs(d21), beta * abs(d32), 0.5 * abs(d21 + d32))
    right = w3 - (sign_quarter(d32) + sign_quarter(d43)) *
        _fast_min(beta * abs(d32), beta * abs(d43), 0.5 * abs(d32 + d43))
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
        _fast_min(beta * abs(d21), beta * abs(d32), c_third * abs(d21 + 2.0 * d32))
    right = w3 - (sign_quarter(d32) + sign_quarter(d43)) *
        _fast_min(beta * abs(d32), beta * abs(d43), c_third * abs(2.0 * d32 + d43))
    return (left, right)
end

@inline function _reconstruct_vec(
        ::FirstOrderLimiter,
        ::SVector{NV, Float64}, w2::SVector{NV, Float64},
        w3::SVector{NV, Float64}, ::SVector{NV, Float64},
        ::Float64,
    )::Tuple{SVector{NV, Float64}, SVector{NV, Float64}} where {NV}
    return (w2, w3)
end

@inline function _reconstruct_vec(
        ::MinmodLimiter,
        w1::SVector{NV, Float64}, w2::SVector{NV, Float64},
        w3::SVector{NV, Float64}, w4::SVector{NV, Float64},
        ::Float64,
    )::Tuple{SVector{NV, Float64}, SVector{NV, Float64}} where {NV}
    d21 = w2 - w1
    d32 = w3 - w2
    d43 = w4 - w3
    ad21 = abs.(d21)
    ad32 = abs.(d32)
    ad43 = abs.(d43)
    s21 = sign_quarter.(d21)
    s32 = sign_quarter.(d32)
    s43 = sign_quarter.(d43)
    wL = w2 .+ (s21 .+ s32) .* _fast_min.(ad21, ad32)
    wR = w3 .- (s32 .+ s43) .* _fast_min.(ad32, ad43)
    return (wL, wR)
end

@inline function _reconstruct_vec(
        ::McLimiter,
        w1::SVector{NV, Float64}, w2::SVector{NV, Float64},
        w3::SVector{NV, Float64}, w4::SVector{NV, Float64},
        beta::Float64,
    )::Tuple{SVector{NV, Float64}, SVector{NV, Float64}} where {NV}
    d21 = w2 - w1
    d32 = w3 - w2
    d43 = w4 - w3
    ad21 = abs.(d21)
    ad32 = abs.(d32)
    ad43 = abs.(d43)
    s21 = sign_quarter.(d21)
    s32 = sign_quarter.(d32)
    s43 = sign_quarter.(d43)
    wL = w2 .+ (s21 .+ s32) .* _fast_min.(beta .* ad21, beta .* ad32, 0.5 .* abs.(d21 .+ d32))
    wR = w3 .- (s32 .+ s43) .* _fast_min.(beta .* ad32, beta .* ad43, 0.5 .* abs.(d32 .+ d43))
    return (wL, wR)
end

@inline function _reconstruct_vec(
        ::Mc3Limiter,
        w1::SVector{NV, Float64}, w2::SVector{NV, Float64},
        w3::SVector{NV, Float64}, w4::SVector{NV, Float64},
        beta::Float64,
    )::Tuple{SVector{NV, Float64}, SVector{NV, Float64}} where {NV}
    c_third = 1.0 / 3.0
    d21 = w2 - w1
    d32 = w3 - w2
    d43 = w4 - w3
    ad21 = abs.(d21)
    ad32 = abs.(d32)
    ad43 = abs.(d43)
    s21 = sign_quarter.(d21)
    s32 = sign_quarter.(d32)
    s43 = sign_quarter.(d43)
    wL = w2 .+ (s21 .+ s32) .* _fast_min.(beta .* ad21, beta .* ad32, c_third .* abs.(d21 .+ 2.0 .* d32))
    wR = w3 .- (s32 .+ s43) .* _fast_min.(beta .* ad32, beta .* ad43, c_third .* abs.(2.0 .* d32 .+ d43))
    return (wL, wR)
end
