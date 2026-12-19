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

@inline sign_quarter(a::T) where {T <: AbstractFloat} = copysign(T(0.25), a)
@inline _fast_min(a::T, b::T) where {T <: AbstractFloat} = ifelse(a < b, a, b)
@inline _fast_min(a::T, b::T, c::T) where {T <: AbstractFloat} = _fast_min(_fast_min(a, b), c)

"""
    reconstruct(lim::AbstractLimiter, w1, w2, w3, w4, beta) -> (left, right)

Face-local TVD reconstruction on the 4-point stencil `(w1, w2, w3, w4)` at cells
`i-2, i-1, i, i+1` for face `i-1/2`, returning `(left, right)`.
Matches BATS-R-US / FLX `Reconstruction.h` formula-for-formula.
"""
@inline function reconstruct(
        ::FirstOrderLimiter,
        w1::T, w2::T, w3::T, w4::T, beta::T,
    )::Tuple{T, T} where {T <: AbstractFloat}
    return (w2, w3)
end

@inline function reconstruct(
        ::MinmodLimiter,
        w1::T, w2::T, w3::T, w4::T, beta::T,
    )::Tuple{T, T} where {T <: AbstractFloat}
    d21 = w2 - w1
    d32 = w3 - w2
    d43 = w4 - w3
    left = w2 + (sign_quarter(d21) + sign_quarter(d32)) * _fast_min(abs(d21), abs(d32))
    right = w3 - (sign_quarter(d32) + sign_quarter(d43)) * _fast_min(abs(d32), abs(d43))
    return (left, right)
end

@inline function reconstruct(
        ::McLimiter,
        w1::T, w2::T, w3::T, w4::T, beta::T,
    )::Tuple{T, T} where {T <: AbstractFloat}
    d21 = w2 - w1
    d32 = w3 - w2
    d43 = w4 - w3
    half = T(0.5)
    left = w2 + (sign_quarter(d21) + sign_quarter(d32)) *
        _fast_min(beta * abs(d21), beta * abs(d32), half * abs(d21 + d32))
    right = w3 - (sign_quarter(d32) + sign_quarter(d43)) *
        _fast_min(beta * abs(d32), beta * abs(d43), half * abs(d32 + d43))
    return (left, right)
end

@inline function reconstruct(
        ::Mc3Limiter,
        w1::T, w2::T, w3::T, w4::T, beta::T,
    )::Tuple{T, T} where {T <: AbstractFloat}
    c_third = T(1 / 3)
    two = T(2)
    d21 = w2 - w1
    d32 = w3 - w2
    d43 = w4 - w3
    left = w2 + (sign_quarter(d21) + sign_quarter(d32)) *
        _fast_min(beta * abs(d21), beta * abs(d32), c_third * abs(d21 + two * d32))
    right = w3 - (sign_quarter(d32) + sign_quarter(d43)) *
        _fast_min(beta * abs(d32), beta * abs(d43), c_third * abs(two * d32 + d43))
    return (left, right)
end

@inline function _reconstruct_vec(
        ::FirstOrderLimiter,
        ::SVector{NV, T}, w2::SVector{NV, T},
        w3::SVector{NV, T}, ::SVector{NV, T},
        ::T,
    )::Tuple{SVector{NV, T}, SVector{NV, T}} where {NV, T <: AbstractFloat}
    return (w2, w3)
end

@inline function _reconstruct_vec(
        ::MinmodLimiter,
        w1::SVector{NV, T}, w2::SVector{NV, T},
        w3::SVector{NV, T}, w4::SVector{NV, T},
        ::T,
    )::Tuple{SVector{NV, T}, SVector{NV, T}} where {NV, T <: AbstractFloat}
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
        w1::SVector{NV, T}, w2::SVector{NV, T},
        w3::SVector{NV, T}, w4::SVector{NV, T},
        beta::T,
    )::Tuple{SVector{NV, T}, SVector{NV, T}} where {NV, T <: AbstractFloat}
    d21 = w2 - w1
    d32 = w3 - w2
    d43 = w4 - w3
    ad21 = abs.(d21)
    ad32 = abs.(d32)
    ad43 = abs.(d43)
    s21 = sign_quarter.(d21)
    s32 = sign_quarter.(d32)
    s43 = sign_quarter.(d43)
    half = T(0.5)
    wL = w2 .+ (s21 .+ s32) .* _fast_min.(beta .* ad21, beta .* ad32, half .* abs.(d21 .+ d32))
    wR = w3 .- (s32 .+ s43) .* _fast_min.(beta .* ad32, beta .* ad43, half .* abs.(d32 .+ d43))
    return (wL, wR)
end

@inline function _reconstruct_vec(
        ::Mc3Limiter,
        w1::SVector{NV, T}, w2::SVector{NV, T},
        w3::SVector{NV, T}, w4::SVector{NV, T},
        beta::T,
    )::Tuple{SVector{NV, T}, SVector{NV, T}} where {NV, T <: AbstractFloat}
    c_third = T(1 / 3)
    two = T(2)
    d21 = w2 - w1
    d32 = w3 - w2
    d43 = w4 - w3
    ad21 = abs.(d21)
    ad32 = abs.(d32)
    ad43 = abs.(d43)
    s21 = sign_quarter.(d21)
    s32 = sign_quarter.(d32)
    s43 = sign_quarter.(d43)
    wL = w2 .+ (s21 .+ s32) .* _fast_min.(
        beta .* ad21, beta .* ad32, c_third .* abs.(d21 .+ two .* d32),
    )
    wR = w3 .- (s32 .+ s43) .* _fast_min.(
        beta .* ad32, beta .* ad43, c_third .* abs.(two .* d32 .+ d43),
    )
    return (wL, wR)
end

# ------------------------------------------------------------------------------
# High-Order Limiters: WENO-Z3 (4-pt), WENO-Z5 (6-pt), and Colella-Woodward PPM (6-pt)
# ------------------------------------------------------------------------------

@inline function _wenoz3_side(v0::T, v1::T, v2::T)::T where {T <: AbstractFloat}
    p0 = T(-0.5) * v0 + T(1.5) * v1
    p1 = T(0.5) * (v1 + v2)
    b0 = (v1 - v0)^2
    b1 = (v2 - v1)^2
    tau3 = abs(b1 - b0)
    eps_w = T === Float64 ? 1.0e-40 : T(1.0e-12)
    a0 = T(1 / 3) * (one(T) + tau3 / (b0 + eps_w))
    a1 = T(2 / 3) * (one(T) + tau3 / (b1 + eps_w))
    inv_s = one(T) / (a0 + a1)
    return (a0 * p0 + a1 * p1) * inv_s
end

@inline function reconstruct(
        ::Weno3Limiter,
        w1::T, w2::T, w3::T, w4::T, ::T,
    )::Tuple{T, T} where {T <: AbstractFloat}
    return (_wenoz3_side(w1, w2, w3), _wenoz3_side(w4, w3, w2))
end

@inline function _reconstruct_vec(
        ::Weno3Limiter,
        w1::SVector{NV, T}, w2::SVector{NV, T},
        w3::SVector{NV, T}, w4::SVector{NV, T},
        ::T,
    )::Tuple{SVector{NV, T}, SVector{NV, T}} where {NV, T <: AbstractFloat}
    wL = SVector{NV, T}(ntuple(n -> _wenoz3_side(@inbounds(w1[n]), @inbounds(w2[n]), @inbounds(w3[n])), Val(NV)))
    wR = SVector{NV, T}(ntuple(n -> _wenoz3_side(@inbounds(w4[n]), @inbounds(w3[n]), @inbounds(w2[n])), Val(NV)))
    return (wL, wR)
end

@inline function _wenoz5_side(v0::T, v1::T, v2::T, v3::T, v4::T)::T where {T <: AbstractFloat}
    inv6 = T(1 / 6)
    two = T(2)
    p0 = (two * v0 - T(7) * v1 + T(11) * v2) * inv6
    p1 = (-v1 + T(5) * v2 + two * v3) * inv6
    p2 = (two * v2 + T(5) * v3 - v4) * inv6
    c13_12 = T(13 / 12)
    qtr = T(0.25)
    three = T(3)
    four = T(4)
    b0 = c13_12 * (v0 - two * v1 + v2)^2 + qtr * (v0 - four * v1 + three * v2)^2
    b1 = c13_12 * (v1 - two * v2 + v3)^2 + qtr * (v1 - v3)^2
    b2 = c13_12 * (v2 - two * v3 + v4)^2 + qtr * (three * v2 - four * v3 + v4)^2
    tau5 = abs(b0 - b2)
    eps_w = T === Float64 ? 1.0e-40 : T(1.0e-12)
    t0 = tau5 / (b0 + eps_w)
    t1 = tau5 / (b1 + eps_w)
    t2 = tau5 / (b2 + eps_w)
    a0 = T(0.1) * (one(T) + t0 * t0)
    a1 = T(0.6) * (one(T) + t1 * t1)
    a2 = T(0.3) * (one(T) + t2 * t2)
    return (a0 * p0 + a1 * p1 + a2 * p2) / (a0 + a1 + a2)
end

@inline function _ppm_mc_slope(vm::T, v0::T, vp::T)::T where {T <: AbstractFloat}
    dl = v0 - vm
    dr = vp - v0
    dc = T(0.5) * (vp - vm)
    two = T(2)
    return ifelse(dl * dr > zero(T), copysign(min(abs(dc), two * abs(dl), two * abs(dr)), dc), zero(T))
end

@inline function _ppm_cell_bounds_from_slopes(
        v1::T, v2::T, v3::T, d1::T, d2::T, d3::T,
    )::Tuple{T, T} where {T <: AbstractFloat}
    half = T(0.5)
    inv6 = T(1 / 6)
    a_L = half * (v1 + v2) - (d2 - d1) * inv6
    a_R = half * (v2 + v3) - (d3 - d2) * inv6
    a_L = clamp(a_L, min(v1, v2), max(v1, v2))
    a_R = clamp(a_R, min(v2, v3), max(v2, v3))
    if (a_R - v2) * (v2 - a_L) <= zero(T)
        return (v2, v2)
    end
    da = a_R - a_L
    a6 = T(6) * (v2 - half * (a_L + a_R))
    two = T(2)
    three = T(3)
    if da * a6 > da * da
        a_L = three * v2 - two * a_R
    elseif -da * da > da * a6
        a_R = three * v2 - two * a_L
    end
    return (a_L, a_R)
end

@inline function _ppm_cell_bounds(v0::T, v1::T, v2::T, v3::T, v4::T)::Tuple{T, T} where {T <: AbstractFloat}
    d1 = _ppm_mc_slope(v0, v1, v2)
    d2 = _ppm_mc_slope(v1, v2, v3)
    d3 = _ppm_mc_slope(v2, v3, v4)
    return _ppm_cell_bounds_from_slopes(v1, v2, v3, d1, d2, d3)
end

@inline function _ppm_mc_slope_vec(
        vm::SVector{NV, T}, v0::SVector{NV, T}, vp::SVector{NV, T},
    )::SVector{NV, T} where {NV, T <: AbstractFloat}
    return SVector{NV, T}(ntuple(n -> _ppm_mc_slope(@inbounds(vm[n]), @inbounds(v0[n]), @inbounds(vp[n])), Val(NV)))
end

@inline function _ppm_cell_bounds_vec(
        v1::SVector{NV, T}, v2::SVector{NV, T}, v3::SVector{NV, T},
        d1::SVector{NV, T}, d2::SVector{NV, T}, d3::SVector{NV, T},
    )::Tuple{SVector{NV, T}, SVector{NV, T}} where {NV, T <: AbstractFloat}
    aL = SVector{NV, T}(
        ntuple(
            n -> _ppm_cell_bounds_from_slopes(
                @inbounds(v1[n]), @inbounds(v2[n]), @inbounds(v3[n]),
                @inbounds(d1[n]), @inbounds(d2[n]), @inbounds(d3[n]),
            )[1],
            Val(NV),
        )
    )
    aR = SVector{NV, T}(
        ntuple(
            n -> _ppm_cell_bounds_from_slopes(
                @inbounds(v1[n]), @inbounds(v2[n]), @inbounds(v3[n]),
                @inbounds(d1[n]), @inbounds(d2[n]), @inbounds(d3[n]),
            )[2],
            Val(NV),
        )
    )
    return (aL, aR)
end

@inline function _tvd_left_from_diffs(
        ::MinmodLimiter, w::SVector{NV, T},
        dl::SVector{NV, T}, dr::SVector{NV, T},
        adl::SVector{NV, T}, adr::SVector{NV, T},
        sl::SVector{NV, T}, sr::SVector{NV, T},
        ::T,
    )::SVector{NV, T} where {NV, T <: AbstractFloat}
    return w .+ (sl .+ sr) .* _fast_min.(adl, adr)
end

@inline function _tvd_right_from_diffs(
        ::MinmodLimiter, w::SVector{NV, T},
        dl::SVector{NV, T}, dr::SVector{NV, T},
        adl::SVector{NV, T}, adr::SVector{NV, T},
        sl::SVector{NV, T}, sr::SVector{NV, T},
        ::T,
    )::SVector{NV, T} where {NV, T <: AbstractFloat}
    return w .- (sl .+ sr) .* _fast_min.(adl, adr)
end

@inline function _tvd_left_from_diffs(
        ::McLimiter, w::SVector{NV, T},
        dl::SVector{NV, T}, dr::SVector{NV, T},
        adl::SVector{NV, T}, adr::SVector{NV, T},
        sl::SVector{NV, T}, sr::SVector{NV, T},
        beta::T,
    )::SVector{NV, T} where {NV, T <: AbstractFloat}
    half = T(0.5)
    return w .+ (sl .+ sr) .* _fast_min.(beta .* adl, beta .* adr, half .* abs.(dl .+ dr))
end

@inline function _tvd_right_from_diffs(
        ::McLimiter, w::SVector{NV, T},
        dl::SVector{NV, T}, dr::SVector{NV, T},
        adl::SVector{NV, T}, adr::SVector{NV, T},
        sl::SVector{NV, T}, sr::SVector{NV, T},
        beta::T,
    )::SVector{NV, T} where {NV, T <: AbstractFloat}
    half = T(0.5)
    return w .- (sl .+ sr) .* _fast_min.(beta .* adl, beta .* adr, half .* abs.(dl .+ dr))
end

@inline function _tvd_left_from_diffs(
        ::Mc3Limiter, w::SVector{NV, T},
        dl::SVector{NV, T}, dr::SVector{NV, T},
        adl::SVector{NV, T}, adr::SVector{NV, T},
        sl::SVector{NV, T}, sr::SVector{NV, T},
        beta::T,
    )::SVector{NV, T} where {NV, T <: AbstractFloat}
    c_third = T(1 / 3)
    two = T(2)
    return w .+ (sl .+ sr) .* _fast_min.(beta .* adl, beta .* adr, c_third .* abs.(dl .+ two .* dr))
end

@inline function _tvd_right_from_diffs(
        ::Mc3Limiter, w::SVector{NV, T},
        dl::SVector{NV, T}, dr::SVector{NV, T},
        adl::SVector{NV, T}, adr::SVector{NV, T},
        sl::SVector{NV, T}, sr::SVector{NV, T},
        beta::T,
    )::SVector{NV, T} where {NV, T <: AbstractFloat}
    c_third = T(1 / 3)
    two = T(2)
    return w .- (sl .+ sr) .* _fast_min.(beta .* adl, beta .* adr, c_third .* abs.(two .* dl .+ dr))
end

@inline function reconstruct(
        ::WenoZ5Limiter,
        w0::T, w1::T, w2::T, w3::T, w4::T, w5::T,
        ::T,
    )::Tuple{T, T} where {T <: AbstractFloat}
    return (_wenoz5_side(w0, w1, w2, w3, w4), _wenoz5_side(w5, w4, w3, w2, w1))
end

@inline function reconstruct(
        ::PpmLimiter,
        w0::T, w1::T, w2::T, w3::T, w4::T, w5::T,
        ::T,
    )::Tuple{T, T} where {T <: AbstractFloat}
    _, wL = _ppm_cell_bounds(w0, w1, w2, w3, w4)
    wR, _ = _ppm_cell_bounds(w1, w2, w3, w4, w5)
    return (wL, wR)
end

@inline function _reconstruct_vec6(
        ::WenoZ5Limiter,
        w0::SVector{NV, T}, w1::SVector{NV, T}, w2::SVector{NV, T},
        w3::SVector{NV, T}, w4::SVector{NV, T}, w5::SVector{NV, T},
        ::T,
    )::Tuple{SVector{NV, T}, SVector{NV, T}} where {NV, T <: AbstractFloat}
    wL = SVector{NV, T}(
        ntuple(
            n -> _wenoz5_side(@inbounds(w0[n]), @inbounds(w1[n]), @inbounds(w2[n]), @inbounds(w3[n]), @inbounds(w4[n])),
            Val(NV),
        )
    )
    wR = SVector{NV, T}(
        ntuple(
            n -> _wenoz5_side(@inbounds(w5[n]), @inbounds(w4[n]), @inbounds(w3[n]), @inbounds(w2[n]), @inbounds(w1[n])),
            Val(NV),
        )
    )
    return (wL, wR)
end

@inline function _reconstruct_vec6(
        ::PpmLimiter,
        w0::SVector{NV, T}, w1::SVector{NV, T}, w2::SVector{NV, T},
        w3::SVector{NV, T}, w4::SVector{NV, T}, w5::SVector{NV, T},
        ::T,
    )::Tuple{SVector{NV, T}, SVector{NV, T}} where {NV, T <: AbstractFloat}
    wL = SVector{NV, T}(
        ntuple(
            n -> _ppm_cell_bounds(@inbounds(w0[n]), @inbounds(w1[n]), @inbounds(w2[n]), @inbounds(w3[n]), @inbounds(w4[n]))[2],
            Val(NV),
        )
    )
    wR = SVector{NV, T}(
        ntuple(
            n -> _ppm_cell_bounds(@inbounds(w1[n]), @inbounds(w2[n]), @inbounds(w3[n]), @inbounds(w4[n]), @inbounds(w5[n]))[1],
            Val(NV),
        )
    )
    return (wL, wR)
end
