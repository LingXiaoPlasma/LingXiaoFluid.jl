# BATS-R-US / C++ FLX PARAM.in Parser (enabling 1-to-1 benchmark & regression parity)

"""
    ParamConfig

Parsed representation of a BATS-R-US / C++ FLX `PARAM.in` input file, containing
`GridConfig`, `SolverConfig`, `BCConfig`, `AmrConfig`, resistivity/Hall parameters,
`t_max`, `n_step_max`, and raw `#COMMAND` tokens.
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
    amr_cfg::AmrConfig
    eta_resist::Float64
    resistivity_model::AbstractResistivityModel
    use_hall::Bool
    hall_factor::Float64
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

function _parse_amr_region(v::Vector{String})::Union{Nothing, AbstractGeoShape}
    isempty(v) && return nothing
    # Allow optional leading region name token before shape keyword (BATS-R-US style)
    k = lowercase(v[1])
    off = 1
    if !(k in ("box", "sphere", "shell")) && length(v) >= 2 && lowercase(v[2]) in ("box", "sphere", "shell")
        k = lowercase(v[2])
        off = 2
    end
    if k == "box" && length(v) >= off + 6
        lo = (parse(Float64, v[off + 1]), parse(Float64, v[off + 2]), parse(Float64, v[off + 3]))
        hi = (parse(Float64, v[off + 4]), parse(Float64, v[off + 5]), parse(Float64, v[off + 6]))
        return BoxShape(lo, hi)
    elseif k == "sphere" && length(v) >= off + 4
        c = (parse(Float64, v[off + 1]), parse(Float64, v[off + 2]), parse(Float64, v[off + 3]))
        r = parse(Float64, v[off + 4])
        return SphereShape(c, r)
    elseif k == "shell" && length(v) >= off + 5
        c = (parse(Float64, v[off + 1]), parse(Float64, v[off + 2]), parse(Float64, v[off + 3]))
        rin = parse(Float64, v[off + 4]); rout = parse(Float64, v[off + 5])
        return ShellShape(c, rin, rout)
    end
    return nothing
end

"""
    read_param_in(filename::AbstractString) -> ParamConfig

Parse a BATS-R-US / C++ FLX `PARAM.in` file into `LingXiaoFluid.jl` configuration structs.
Supports `#GRID`, `#GRIDBLOCKALL`, `#BODY`, `#OUTERBOUNDARY`, `#SCHEME`, `#TIMESTEPPING`,
`#TIMEACCURATE`, `#SUBCYCLING`, `#POSITIVITYFIX`, `#GAMMA`, `#BORISSIMPLE`, `#STOP`,
`#RESISTIVITY`, `#RESISTIVITYMODEL`, `#HALLRESISTIVITY`, `#CONSTRAINEDTRANSPORT`,
`#SEMIIMPLICIT`, `#IMPLICIT`, `#AMR`, and `#AMRREGION`.
"""
function read_param_in(filename::AbstractString)::ParamConfig
    cmds = Dict{String, Vector{String}}()
    amr_region_entries = Vector{Vector{String}}()
    cur_cmd = ""
    for raw_line in eachline(filename)
        # Strip inline comments starting with '!'
        line = strip(split(raw_line, '!')[1])
        isempty(line) && continue
        if startswith(line, "#")
            cur_cmd = uppercase(split(line)[1])
            if cur_cmd == "#AMRREGION"
                push!(amr_region_entries, String[])
            end
            cmds[cur_cmd] = String[]
        elseif !isempty(cur_cmd)
            tok = String(split(line)[1])
            if cur_cmd == "#AMRREGION"
                push!(amr_region_entries[end], tok)
            end
            push!(cmds[cur_cmd], tok)
        end
    end

    # Grid block size & domain defaults
    bs = 8
    if haskey(cmds, "#GRIDBLOCKALL") && !isempty(cmds["#GRIDBLOCKALL"])
        bs = parse(Int, cmds["#GRIDBLOCKALL"][1])
    end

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
    n_ghost = max(2, required_ghosts(make_limiter(limiter, n_order)))

    n_stage = 2; cfl = 0.8; is_half = true
    if haskey(cmds, "#TIMESTEPPING") && length(cmds["#TIMESTEPPING"]) >= 2
        n_stage = parse(Int, cmds["#TIMESTEPPING"][1])
        cfl = parse(Float64, cmds["#TIMESTEPPING"][2])
    end
    is_ta = haskey(cmds, "#TIMEACCURATE") ? _parse_bool_str(cmds["#TIMEACCURATE"][1]) : true
    use_sub = haskey(cmds, "#SUBCYCLING") ? _parse_bool_str(cmds["#SUBCYCLING"][1]) : false
    use_fofc = haskey(cmds, "#POSITIVITYFIX") ? _parse_bool_str(cmds["#POSITIVITYFIX"][1]) : false

    use_ct = false
    if haskey(cmds, "#CONSTRAINEDTRANSPORT") && !isempty(cmds["#CONSTRAINEDTRANSPORT"])
        use_ct = _parse_bool_str(cmds["#CONSTRAINEDTRANSPORT"][1])
    elseif haskey(cmds, "#USECT") && !isempty(cmds["#USECT"])
        use_ct = _parse_bool_str(cmds["#USECT"][1])
    end

    gamma = haskey(cmds, "#GAMMA") ? parse(Float64, cmds["#GAMMA"][1]) : 5.0 / 3.0
    use_boris_simple = haskey(cmds, "#BORISSIMPLE") ? _parse_bool_str(cmds["#BORISSIMPLE"][1]) : false
    c_light_factor = (haskey(cmds, "#BORISSIMPLE") && length(cmds["#BORISSIMPLE"]) >= 2) ?
        parse(Float64, cmds["#BORISSIMPLE"][2]) : 1.0

    # Resistivity & Hall physics keywords
    eta_resist = 0.0
    rmodel::AbstractResistivityModel = UniformResistivity(0.0)
    if haskey(cmds, "#RESISTIVITY") && !isempty(cmds["#RESISTIVITY"])
        v = cmds["#RESISTIVITY"]
        if uppercase(v[1]) in ("T", "TRUE", ".TRUE.", "F", "FALSE", ".FALSE.")
            use_r = _parse_bool_str(v[1])
            eta_resist = (use_r && length(v) >= 2) ? parse(Float64, v[2]) : 0.0
        else
            eta_resist = parse(Float64, v[1])
        end
        rmodel = UniformResistivity(eta_resist)
    end
    if haskey(cmds, "#RESISTIVITYMODEL") && !isempty(cmds["#RESISTIVITYMODEL"])
        v = cmds["#RESISTIVITYMODEL"]
        mname = lowercase(v[1])
        if mname == "uniform" && length(v) >= 2
            eta_resist = parse(Float64, v[2])
            rmodel = UniformResistivity(eta_resist)
        elseif mname == "spitzer" && length(v) >= 2
            eta0 = parse(Float64, v[2])
            tfl = length(v) >= 3 ? parse(Float64, v[3]) : 1.0e-4
            emax = length(v) >= 4 ? parse(Float64, v[4]) : 1.0
            eta_resist = eta0
            rmodel = SpitzerResistivity(eta0, tfl, emax)
        elseif mname == "anomalous" && length(v) >= 2
            eta0 = parse(Float64, v[2])
            e_anom = length(v) >= 3 ? parse(Float64, v[3]) : 1.0e-2
            jc = length(v) >= 4 ? parse(Float64, v[4]) : 1.0
            eta_resist = eta0
            rmodel = AnomalousResistivity(eta0, e_anom, jc)
        end
    end

    use_hall = false; hall_factor = 1.0
    if haskey(cmds, "#HALLRESISTIVITY") && !isempty(cmds["#HALLRESISTIVITY"])
        v = cmds["#HALLRESISTIVITY"]
        use_hall = _parse_bool_str(v[1])
        length(v) >= 2 && (hall_factor = parse(Float64, v[2]))
    end

    # Semi-implicit & implicit keywords
    use_semi = false; semi_coeff = 1.0; semi_solver = :gmres; semi_tol = 1.0e-3; semi_max_iter = 100
    if haskey(cmds, "#SEMIIMPLICIT") && !isempty(cmds["#SEMIIMPLICIT"])
        v = cmds["#SEMIIMPLICIT"]
        use_semi = _parse_bool_str(v[1])
        for tok in @view(v[2:end])
            lt = lowercase(tok)
            if lt == "gmres"
                semi_solver = :gmres
            elseif lt == "mlmg"
                semi_solver = :mlmg
            elseif semi_coeff == 1.0 && (val = tryparse(Float64, tok)) !== nothing
                semi_coeff = val
            end
        end
        length(v) >= 3 && lowercase(v[3]) == "mlmg" && (semi_solver = :mlmg)
        length(v) >= 4 && (vt = tryparse(Float64, v[4])) !== nothing && (semi_tol = vt)
        length(v) >= 5 && (vi = tryparse(Int, v[5])) !== nothing && (semi_max_iter = vi)
    end

    use_impl = false; use_part = false; use_bdf2 = false; use_bilu = true
    impl_coeff = 1.0
    if haskey(cmds, "#IMPLICIT") && !isempty(cmds["#IMPLICIT"])
        v = cmds["#IMPLICIT"]
        use_impl = _parse_bool_str(v[1])
        length(v) >= 2 && (use_part = _parse_bool_str(v[2]))
        length(v) >= 3 && (use_bdf2 = _parse_bool_str(v[3]))
        length(v) >= 4 && (use_bilu = _parse_bool_str(v[4]))
        length(v) >= 5 && (impl_coeff = parse(Float64, v[5]))
        length(v) >= 6 && @warn "Ignoring CflImpl = $(v[6]) in #IMPLICIT: the time step is set by the CFL number of the explicit scheme"
    end

    # AMR settings & regions
    regrid_interval = -1; grad_thresh = 0.2; curl_b_thresh = 0.0
    if haskey(cmds, "#AMR") && !isempty(cmds["#AMR"])
        v = cmds["#AMR"]
        max_level = parse(Int, v[1])
        length(v) >= 2 && (regrid_interval = parse(Int, v[2]))
        length(v) >= 3 && (grad_thresh = parse(Float64, v[3]))
        length(v) >= 4 && (curl_b_thresh = parse(Float64, v[4]))
    end
    refine_shapes = AbstractGeoShape[]
    for reg_tokens in amr_region_entries
        sh = _parse_amr_region(reg_tokens)
        sh !== nothing && push!(refine_shapes, sh)
    end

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
        n_ghost = n_ghost,
        use_body = use_body,
        body_radius = body_radius,
    )
    scfg = SolverConfig(
        n_order = n_order, flux = flux, limiter = limiter, limiter_beta = beta,
        n_stage = n_stage, is_half_step = is_half, cfl = cfl,
        is_time_accurate = is_ta, use_subcycling = use_sub, use_fofc = use_fofc,
        use_ct = use_ct,
        use_semi_implicit = use_semi, semi_impl_solver = semi_solver,
        semi_impl_coeff = semi_coeff, semi_tol = semi_tol, semi_max_iter = semi_max_iter,
        use_implicit = use_impl, use_part_implicit = use_part,
        use_bdf2 = use_bdf2, use_bilu = use_bilu,
        impl_coeff = impl_coeff,
    )
    acfg = AmrConfig(
        regrid_interval = regrid_interval,
        refine_shapes = refine_shapes,
        grad_threshold = grad_thresh,
        curl_b_threshold = curl_b_thresh,
    )
    bccfg = BCConfig(xlo = bcs[1], xhi = bcs[2], ylo = bcs[3], yhi = bcs[4], zlo = bcs[5], zhi = bcs[6])
    return ParamConfig(
        gcfg, scfg, bccfg, gamma, use_boris_simple, c_light_factor, t_max, n_step_max, cmds,
        acfg, eta_resist, rmodel, use_hall, hall_factor,
    )
end
