# 4-point stencil TVD slope limiters matching FLX include/numerics/Reconstruction.h

abstract type AbstractLimiter end
struct FirstOrderLimiter <: AbstractLimiter end
struct MinmodLimiter <: AbstractLimiter end
struct McLimiter <: AbstractLimiter end
struct Mc3Limiter <: AbstractLimiter end
struct Weno3Limiter <: AbstractLimiter end
struct WenoZ5Limiter <: AbstractLimiter end
struct PpmLimiter <: AbstractLimiter end

@inline stencil_width(::AbstractLimiter) = Val(4)
@inline stencil_width(::WenoZ5Limiter) = Val(6)
@inline stencil_width(::PpmLimiter) = Val(6)

@inline required_ghosts(lim::AbstractLimiter)::Int = stencil_width(lim) === Val(6) ? 3 : 2

@inline function make_limiter(lt::LimiterType, n_order::Int = 2)
    n_order <= 1 && return FirstOrderLimiter()
    lt == LIMITER_FIRST_ORDER && return FirstOrderLimiter()
    lt == LIMITER_MINMOD && return MinmodLimiter()
    lt == LIMITER_MC && return McLimiter()
    lt == LIMITER_MC3 && return Mc3Limiter()
    lt == LIMITER_WENO3 && return Weno3Limiter()
    lt == LIMITER_WENOZ5 && return WenoZ5Limiter()
    lt == LIMITER_PPM && return PpmLimiter()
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

# ------------------------------------------------------------------------------
# High-Order Limiters: WENO-Z3 (4-pt), WENO-Z5 (6-pt), and Colella-Woodward PPM (6-pt)
# ------------------------------------------------------------------------------

@inline function _wenoz3_side(v0::Float64, v1::Float64, v2::Float64)::Float64
    p0 = -0.5 * v0 + 1.5 * v1
    p1 = 0.5 * (v1 + v2)
    b0 = (v1 - v0)^2
    b1 = (v2 - v1)^2
    tau3 = abs(b1 - b0)
    eps_w = 1.0e-40
    a0 = (1.0 / 3.0) * (1.0 + tau3 / (b0 + eps_w))
    a1 = (2.0 / 3.0) * (1.0 + tau3 / (b1 + eps_w))
    inv_s = 1.0 / (a0 + a1)
    return (a0 * p0 + a1 * p1) * inv_s
end

@inline function reconstruct(
        ::Weno3Limiter,
        w1::Float64, w2::Float64, w3::Float64, w4::Float64, ::Float64,
    )::Tuple{Float64, Float64}
    return (_wenoz3_side(w1, w2, w3), _wenoz3_side(w4, w3, w2))
end

@inline function _reconstruct_vec(
        lim::Weno3Limiter,
        w1::SVector{NV, Float64}, w2::SVector{NV, Float64},
        w3::SVector{NV, Float64}, w4::SVector{NV, Float64},
        beta::Float64,
    )::Tuple{SVector{NV, Float64}, SVector{NV, Float64}} where {NV}
    wL = SVector{NV, Float64}(ntuple(n -> _wenoz3_side(@inbounds(w1[n]), @inbounds(w2[n]), @inbounds(w3[n])), Val(NV)))
    wR = SVector{NV, Float64}(ntuple(n -> _wenoz3_side(@inbounds(w4[n]), @inbounds(w3[n]), @inbounds(w2[n])), Val(NV)))
    return (wL, wR)
end

@inline function _wenoz5_side(v0::Float64, v1::Float64, v2::Float64, v3::Float64, v4::Float64)::Float64
    p0 = (2.0 * v0 - 7.0 * v1 + 11.0 * v2) / 6.0
    p1 = (-v1 + 5.0 * v2 + 2.0 * v3) / 6.0
    p2 = (2.0 * v2 + 5.0 * v3 - v4) / 6.0
    c13_12 = 13.0 / 12.0
    b0 = c13_12 * (v0 - 2.0 * v1 + v2)^2 + 0.25 * (v0 - 4.0 * v1 + 3.0 * v2)^2
    b1 = c13_12 * (v1 - 2.0 * v2 + v3)^2 + 0.25 * (v1 - v3)^2
    b2 = c13_12 * (v2 - 2.0 * v3 + v4)^2 + 0.25 * (3.0 * v2 - 4.0 * v3 + v4)^2
    tau5 = abs(b0 - b2)
    eps_w = 1.0e-40
    t0 = tau5 / (b0 + eps_w)
    t1 = tau5 / (b1 + eps_w)
    t2 = tau5 / (b2 + eps_w)
    a0 = 0.1 * (1.0 + t0 * t0)
    a1 = 0.6 * (1.0 + t1 * t1)
    a2 = 0.3 * (1.0 + t2 * t2)
    return (a0 * p0 + a1 * p1 + a2 * p2) / (a0 + a1 + a2)
end

@inline function _ppm_mc_slope(vm::Float64, v0::Float64, vp::Float64)::Float64
    dl = v0 - vm
    dr = vp - v0
    dc = 0.5 * (vp - vm)
    return ifelse(dl * dr > 0.0, copysign(min(abs(dc), 2.0 * abs(dl), 2.0 * abs(dr)), dc), 0.0)
end

@inline function _ppm_cell_bounds(v0::Float64, v1::Float64, v2::Float64, v3::Float64, v4::Float64)::Tuple{Float64, Float64}
    # Colella-Woodward (1984) 4th-order limited interface values for cell v2 given (v0,v1,v2,v3,v4)
    d1 = _ppm_mc_slope(v0, v1, v2)
    d2 = _ppm_mc_slope(v1, v2, v3)
    d3 = _ppm_mc_slope(v2, v3, v4)
    a_L = 0.5 * (v1 + v2) - (d2 - d1) / 6.0
    a_R = 0.5 * (v2 + v3) - (d3 - d2) / 6.0
    # Clamp interface values inside neighboring cell-average bounds
    a_L = clamp(a_L, min(v1, v2), max(v1, v2))
    a_R = clamp(a_R, min(v2, v3), max(v2, v3))
    # Parabolic extremum / monotonicity limiter
    if (a_R - v2) * (v2 - a_L) <= 0.0
        return (v2, v2)
    end
    da = a_R - a_L
    a6 = 6.0 * (v2 - 0.5 * (a_L + a_R))
    if da * a6 > da * da
        a_L = 3.0 * v2 - 2.0 * a_R
    elseif -da * da > da * a6
        a_R = 3.0 * v2 - 2.0 * a_L
    end
    return (a_L, a_R)
end

@inline function reconstruct(
        ::WenoZ5Limiter,
        w0::Float64, w1::Float64, w2::Float64, w3::Float64, w4::Float64, w5::Float64,
        ::Float64,
    )::Tuple{Float64, Float64}
    return (_wenoz5_side(w0, w1, w2, w3, w4), _wenoz5_side(w5, w4, w3, w2, w1))
end

@inline function reconstruct(
        ::PpmLimiter,
        w0::Float64, w1::Float64, w2::Float64, w3::Float64, w4::Float64, w5::Float64,
        ::Float64,
    )::Tuple{Float64, Float64}
    _, wL = _ppm_cell_bounds(w0, w1, w2, w3, w4)
    wR, _ = _ppm_cell_bounds(w1, w2, w3, w4, w5)
    return (wL, wR)
end

@inline function _reconstruct_vec6(
        ::WenoZ5Limiter,
        w0::SVector{NV, Float64}, w1::SVector{NV, Float64}, w2::SVector{NV, Float64},
        w3::SVector{NV, Float64}, w4::SVector{NV, Float64}, w5::SVector{NV, Float64},
        ::Float64,
    )::Tuple{SVector{NV, Float64}, SVector{NV, Float64}} where {NV}
    wL = SVector{NV, Float64}(
        ntuple(
            n -> _wenoz5_side(@inbounds(w0[n]), @inbounds(w1[n]), @inbounds(w2[n]), @inbounds(w3[n]), @inbounds(w4[n])),
            Val(NV),
        )
    )
    wR = SVector{NV, Float64}(
        ntuple(
            n -> _wenoz5_side(@inbounds(w5[n]), @inbounds(w4[n]), @inbounds(w3[n]), @inbounds(w2[n]), @inbounds(w1[n])),
            Val(NV),
        )
    )
    return (wL, wR)
end

@inline function _reconstruct_vec6(
        ::PpmLimiter,
        w0::SVector{NV, Float64}, w1::SVector{NV, Float64}, w2::SVector{NV, Float64},
        w3::SVector{NV, Float64}, w4::SVector{NV, Float64}, w5::SVector{NV, Float64},
        ::Float64,
    )::Tuple{SVector{NV, Float64}, SVector{NV, Float64}} where {NV}
    wL = SVector{NV, Float64}(
        ntuple(
            n -> _ppm_cell_bounds(@inbounds(w0[n]), @inbounds(w1[n]), @inbounds(w2[n]), @inbounds(w3[n]), @inbounds(w4[n]))[2],
            Val(NV),
        )
    )
    wR = SVector{NV, Float64}(
        ntuple(
            n -> _ppm_cell_bounds(@inbounds(w1[n]), @inbounds(w2[n]), @inbounds(w3[n]), @inbounds(w4[n]), @inbounds(w5[n]))[1],
            Val(NV),
        )
    )
    return (wL, wR)
end
