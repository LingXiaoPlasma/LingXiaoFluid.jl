# BATS-R-US / C++ FLX PARAM.in Parser (enabling 1-to-1 benchmark & regression parity)

"""
    ParamConfig

Parsed representation of a BATS-R-US / C++ FLX `PARAM.in` input file, containing
`GridConfig`, `SolverConfig`, `BCConfig`, `t_max`, `n_step_max`, and physics keywords.
"""
struct ParamConfig
    grid_cfg::GridConfig
    solver_cfg::SolverConfig
    bc_cfg::BCConfig
    gamma::Float64
    use_boris_simple::Bool
    c_light_factor::Float64
    t_max::Float64
    n_step_max::Int
    raw_commands::Dict{String, Vector{String}}
end

function _parse_bc_str(s::AbstractString)::OuterBCType
    u = lowercase(strip(s))
    u == "periodic" && return BC_PERIODIC
    u == "float" && return BC_FLOAT
    u == "fixed" && return BC_FIXED
    u == "vary" && return BC_VARY
    u == "reflect" && return BC_REFLECT
    u == "inflow" && return BC_INFLOW
    return BC_FLOAT
end

function _parse_flux_str(s::AbstractString)::FluxSchemeType
    u = uppercase(strip(s))
    u == "RUSANOV" && return FLUX_RUSANOV
    (u == "LINDE" || u == "HLLE") && return FLUX_LINDE
    (u == "SOKOLOV" || u == "AW") && return FLUX_SOKOLOV
    u == "HLLD" && return FLUX_HLLD
    return FLUX_RUSANOV
end

function _parse_limiter_str(s::AbstractString)::LimiterType
    u = lowercase(strip(s))
    u == "minmod" && return LIMITER_MINMOD
    u == "mc" && return LIMITER_MC
    u == "mc3" && return LIMITER_MC3
    u == "weno3" && return LIMITER_WENO3
    (u == "wenoz5" || u == "weno5") && return LIMITER_WENOZ5
    u == "ppm" && return LIMITER_PPM
    return LIMITER_MC
end

function _parse_bool_str(s::AbstractString)::Bool
    u = uppercase(strip(s))
    return u == "T" || u == "TRUE" || u == ".TRUE." || u == "1"
end

"""
    read_param_in(filename::AbstractString) -> ParamConfig

Parse a BATS-R-US / C++ FLX `PARAM.in` file into `LingXiaoFluid.jl` configuration structs.
"""
function read_param_in(filename::AbstractString)::ParamConfig
    cmds = Dict{String, Vector{String}}()
    cur_cmd = ""
    for raw_line in eachline(filename)
        # Strip inline comments starting with '!' or tab-separated descriptions
        line = strip(split(raw_line, '!')[1])
        isempty(line) && continue
        if startswith(line, "#")
            cur_cmd = uppercase(split(line)[1])
            cmds[cur_cmd] = String[]
        elseif !isempty(cur_cmd)
            tok = split(line)[1]
            push!(cmds[cur_cmd], String(tok))
        end
    end

    # Defaults
    n_cells = [32, 32, 1]
    prob_lo = [0.0, 0.0, 0.0]
    prob_hi = [1.0, 1.0, 1.0]
    max_level = 0
    max_grid_size = 16
    use_body = false
    body_radius = 0.0

    if haskey(cmds, "#GRID") && length(cmds["#GRID"]) >= 9
        v = cmds["#GRID"]
        n_block_x = parse(Int, v[1]); n_block_y = parse(Int, v[2]); n_block_z = parse(Int, v[3])
        # Assume 8 cells per block if #GRIDBLOCKALL not given (BATS-R-US default)
        bs = 8
        n_cells = [n_block_x * bs, n_block_y * bs, max(1, n_block_z * bs)]
        prob_lo = [parse(Float64, v[4]), parse(Float64, v[6]), parse(Float64, v[8])]
        prob_hi = [parse(Float64, v[5]), parse(Float64, v[7]), parse(Float64, v[9])]
    end

    if haskey(cmds, "#BODY") && length(cmds["#BODY"]) >= 2
        use_body = _parse_bool_str(cmds["#BODY"][1])
        body_radius = parse(Float64, cmds["#BODY"][2])
    end

    bcs = [BC_PERIODIC, BC_PERIODIC, BC_PERIODIC, BC_PERIODIC, BC_PERIODIC, BC_PERIODIC]
    if haskey(cmds, "#OUTERBOUNDARY") && length(cmds["#OUTERBOUNDARY"]) >= 6
        for i in 1:6
            bcs[i] = _parse_bc_str(cmds["#OUTERBOUNDARY"][i])
        end
    end
    is_per = (
        bcs[1] == BC_PERIODIC && bcs[2] == BC_PERIODIC,
        bcs[3] == BC_PERIODIC && bcs[4] == BC_PERIODIC,
        bcs[5] == BC_PERIODIC && bcs[6] == BC_PERIODIC,
    )

    n_order = 2; flux = FLUX_RUSANOV; limiter = LIMITER_MC; beta = 1.2
    if haskey(cmds, "#SCHEME") && length(cmds["#SCHEME"]) >= 2
        v = cmds["#SCHEME"]
        n_order = parse(Int, v[1])
        flux = _parse_flux_str(v[2])
        length(v) >= 3 && (limiter = _parse_limiter_str(v[3]))
        length(v) >= 4 && (beta = parse(Float64, v[4]))
    end

    n_stage = 2; cfl = 0.8; is_half = true
    if haskey(cmds, "#TIMESTEPPING") && length(cmds["#TIMESTEPPING"]) >= 2
        n_stage = parse(Int, cmds["#TIMESTEPPING"][1])
        cfl = parse(Float64, cmds["#TIMESTEPPING"][2])
    end
    is_ta = haskey(cmds, "#TIMEACCURATE") ? _parse_bool_str(cmds["#TIMEACCURATE"][1]) : true
    use_sub = haskey(cmds, "#SUBCYCLING") ? _parse_bool_str(cmds["#SUBCYCLING"][1]) : false
    use_fofc = haskey(cmds, "#POSITIVITYFIX") ? _parse_bool_str(cmds["#POSITIVITYFIX"][1]) : false

    gamma = haskey(cmds, "#GAMMA") ? parse(Float64, cmds["#GAMMA"][1]) : 5.0 / 3.0
    use_boris_simple = haskey(cmds, "#BORISSIMPLE") ? _parse_bool_str(cmds["#BORISSIMPLE"][1]) : false
    c_light_factor = (haskey(cmds, "#BORISSIMPLE") && length(cmds["#BORISSIMPLE"]) >= 2) ?
        parse(Float64, cmds["#BORISSIMPLE"][2]) : 1.0

    t_max = Inf
    n_step_max = typemax(Int)
    if haskey(cmds, "#STOP") && length(cmds["#STOP"]) >= 2
        n_step_max = parse(Int, cmds["#STOP"][1])
        t_max = parse(Float64, cmds["#STOP"][2])
        n_step_max < 0 && (n_step_max = typemax(Int))
        t_max < 0 && (t_max = Inf)
    end

    gcfg = GridConfig(
        n_cells = (n_cells[1], n_cells[2], n_cells[3]),
        prob_lo = (prob_lo[1], prob_lo[2], prob_lo[3]),
        prob_hi = (prob_hi[1], prob_hi[2], prob_hi[3]),
        is_periodic = is_per,
        max_level = max_level,
        max_grid_size = max_grid_size,
        use_body = use_body,
        body_radius = body_radius,
    )
    scfg = SolverConfig(
        n_order = n_order, flux = flux, limiter = limiter, limiter_beta = beta,
        n_stage = n_stage, is_half_step = is_half, cfl = cfl,
        is_time_accurate = is_ta, use_subcycling = use_sub, use_fofc = use_fofc,
    )
    bccfg = BCConfig(xlo = bcs[1], xhi = bcs[2], ylo = bcs[3], yhi = bcs[4], zlo = bcs[5], zhi = bcs[6])
    return ParamConfig(gcfg, scfg, bccfg, gamma, use_boris_simple, c_light_factor, t_max, n_step_max, cmds)
end
