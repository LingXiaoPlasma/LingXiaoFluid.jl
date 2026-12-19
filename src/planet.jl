# Planetary magnetosphere helpers: SolarWindTable & dipole/ionosphere setup (matching FLX SolarWindFile.h & PlanetField.h)

"""
    SolarWindTable(times, states)

Time-dependent upstream solar wind inflow table for `BC_VARY` boundaries.
Callable as `table(x, y, z, t)` returning the linearly interpolated conservative state
vector at simulation time `t`.
"""
struct SolarWindTable{NV}
    times::Vector{Float64}
    states::Vector{SVector{NV, Float64}}
end

function (sw::SolarWindTable{NV})(x::Float64, y::Float64, z::Float64, t::Float64)::SVector{NV, Float64} where {NV}
    n = length(sw.times)
    n == 1 && return sw.states[1]
    t <= sw.times[1] && return sw.states[1]
    t >= sw.times[end] && return sw.states[end]
    idx = searchsortedlast(sw.times, t)
    idx = clamp(idx, 1, n - 1)
    t0 = sw.times[idx]; t1 = sw.times[idx + 1]
    alpha = (t - t0) / max(1.0e-30, t1 - t0)
    return (1.0 - alpha) * sw.states[idx] + alpha * sw.states[idx + 1]
end

const _MP_SI = 1.67262192369e-27
const _KB_SI = 1.380649e-23

"""
    read_solar_wind_file(filename::AbstractString, phys::MhdPhysics{MhdEq}, units::AbstractUnitSystem = NormalizedUnits();
                         temp_is_pressure::Bool = false) -> SolarWindTable{8}

Parse a simplified SWMF/BATS-R-US solar wind file (`#START` followed by rows of
`t[s] bx[nT] by[nT] bz[nT] ux[km/s] uy[km/s] uz[km/s] n[cm^-3] T[K]`).
By default column 9 is converted from temperature `T [K]` via `P = n * k_B * T`; pass
`temp_is_pressure = true` if column 9 already contains pressure in `Pa`.
"""
function read_solar_wind_file(
        filename::AbstractString,
        phys::MhdPhysics{MhdEq},
        units::AbstractUnitSystem = NormalizedUnits();
        temp_is_pressure::Bool = false,
    )
    times = Float64[]
    states = SVector{8, Float64}[]
    in_data = false
    for raw_line in eachline(filename)
        line = strip(raw_line)
        isempty(line) && continue
        if startswith(line, "#START")
            in_data = true
            continue
        end
        in_data || continue
        parts = split(line)
        length(parts) < 9 && continue
        t = parse(Float64, parts[1])
        bx = parse(Float64, parts[2]); by = parse(Float64, parts[3]); bz = parse(Float64, parts[4])
        ux = parse(Float64, parts[5]); uy = parse(Float64, parts[6]); uz = parse(Float64, parts[7])
        n_cc = parse(Float64, parts[8]); col9 = parse(Float64, parts[9])
        rho = n_cc
        p = temp_is_pressure ? col9 : (n_cc * 1.0e6 * _KB_SI * col9)
        if units isa MhdUnits
            t = to_code(units, t, :time)
            bx = to_code(units, bx * 1.0e-9, :magnetic)
            by = to_code(units, by * 1.0e-9, :magnetic)
            bz = to_code(units, bz * 1.0e-9, :magnetic)
            ux = to_code(units, ux * 1.0e3, :velocity)
            uy = to_code(units, uy * 1.0e3, :velocity)
            uz = to_code(units, uz * 1.0e3, :velocity)
            n_si = n_cc * 1.0e6
            rho = to_code(units, n_si * _MP_SI, :density)
            p_si = temp_is_pressure ? col9 : (n_si * _KB_SI * col9)
            p = to_code(units, p_si, :pressure)
        end
        w = SVector{8, Float64}(rho, ux, uy, uz, bx, by, bz, p)
        push!(times, t)
        push!(states, prim_to_cons_state(phys, w))
    end
    return SolarWindTable{8}(times, states)
end
