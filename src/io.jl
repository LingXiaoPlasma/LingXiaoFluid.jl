# I/O (AMReX plotfiles/checkpoints, BATS-R-US IDL .out) and Conservation Diagnostics

"""
    compute_totals(solver::FluidSolver{Eq}) -> NamedTuple

Compute volume-weighted global conservation integrals across all true leaf cells
(parallel-reduced across MPI ranks):
- `mass`: ∫ ρ dV
- `momentum`: (∫ Mx dV, ∫ My dV, ∫ Mz dV) (MHD)
- `b_energy`: ∫ ½ B₁² dV (MHD)
- `total_energy`: ∫ E dV (MHD)
- `max_div_b`: max |∇·B₁| over true leaf cells (MHD)
"""
function compute_totals(solver::FluidSolver{ScalarEq})
    mass = 0.0
    for lev in 0:(n_levels(solver.grid) - 1)
        dV = cell_volume(solver.grid, lev)
        u_mf = solver.state_new[lev + 1]
        cs_mf = solver.grid.cell_status[lev + 1]
        mfi = AMReX.JlMFIter(u_mf, false)
        try
            while AMReX.is_valid(mfi)
                vbx = AMReX.valid_box(mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                u_arr = AMReX.array4(u_mf, mfi)
                cs_arr = AMReX.iarray4(cs_mf, mfi)
                @inbounds for k in rz, j in ry, i in rx
                    Bit.is_true_leaf(cs_arr[i, j, k, 1]) || continue
                    mass += u_arr[i, j, k, 1] * dV
                end
                AMReX.next!(mfi)
            end
        finally
            AMReX.close!(mfi)
        end
    end
    mass = AMReX.parallel_reduce_sum_real(mass)
    return (; mass)
end

function compute_totals(solver::FluidSolver{Eq}) where {Eq <: AbstractSingleFluidMhd}
    phys = solver.phys
    active = solver.grid.active_dirs
    mass = 0.0
    mx_tot = 0.0; my_tot = 0.0; mz_tot = 0.0
    b_energy = 0.0
    total_energy = 0.0
    max_div_b = 0.0

    for lev in 0:(n_levels(solver.grid) - 1)
        dV = cell_volume(solver.grid, lev)
        inv_dx = AMReX.inv_cell_size(solver.grid, lev)
        u_mf = solver.state_new[lev + 1]
        cs_mf = solver.grid.cell_status[lev + 1]
        mfi = AMReX.JlMFIter(u_mf, false)
        try
            while AMReX.is_valid(mfi)
                vbx = AMReX.valid_box(mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                u_arr = AMReX.array4(u_mf, mfi)
                cs_arr = AMReX.iarray4(cs_mf, mfi)
                @inbounds for k in rz, j in ry, i in rx
                    Bit.is_true_leaf(cs_arr[i, j, k, 1]) || continue
                    rho = u_arr[i, j, k, iRho(Eq)]
                    mx = u_arr[i, j, k, iRhoUx(Eq)]
                    my = u_arr[i, j, k, iRhoUy(Eq)]
                    mz = u_arr[i, j, k, iRhoUz(Eq)]
                    bx = u_arr[i, j, k, iBx(Eq)]
                    by = u_arr[i, j, k, iBy(Eq)]
                    bz = u_arr[i, j, k, iBz(Eq)]
                    p = u_arr[i, j, k, iP(Eq)]

                    mass += rho * dV
                    mx_tot += mx * dV; my_tot += my * dV; mz_tot += mz * dV
                    eb = 0.5 * (bx * bx + by * by + bz * bz)
                    ek = 0.5 * (mx * mx + my * my + mz * mz) / max(1.0e-30, rho)
                    ei = phys.inv_gamma_m1 * p
                    if use_pe(Eq) && phys.use_electron_energy
                        ei += phys.inv_gamma_e_m1 * u_arr[i, j, k, iPe(Eq)]
                    end
                    b_energy += eb * dV
                    total_energy += (ei + ek + eb) * dV

                    db = 0.0
                    active[1] && (db += 0.5 * (u_arr[i + 1, j, k, iBx(Eq)] - u_arr[i - 1, j, k, iBx(Eq)]) * inv_dx[1])
                    active[2] && (db += 0.5 * (u_arr[i, j + 1, k, iBy(Eq)] - u_arr[i, j - 1, k, iBy(Eq)]) * inv_dx[2])
                    active[3] && (db += 0.5 * (u_arr[i, j, k + 1, iBz(Eq)] - u_arr[i, j, k - 1, iBz(Eq)]) * inv_dx[3])
                    adb = abs(db)
                    adb > max_div_b && (max_div_b = adb)
                end
                AMReX.next!(mfi)
            end
        finally
            AMReX.close!(mfi)
        end
    end

    mass = AMReX.parallel_reduce_sum_real(mass)
    mx_tot = AMReX.parallel_reduce_sum_real(mx_tot)
    my_tot = AMReX.parallel_reduce_sum_real(my_tot)
    mz_tot = AMReX.parallel_reduce_sum_real(mz_tot)
    b_energy = AMReX.parallel_reduce_sum_real(b_energy)
    total_energy = AMReX.parallel_reduce_sum_real(total_energy)
    max_div_b = AMReX.parallel_reduce_max_real(max_div_b)

    return (; mass, momentum = (mx_tot, my_tot, mz_tot), b_energy, total_energy, max_div_b)
end

function compute_totals(solver::FluidSolver{Eq}) where {Eq}
    mass = 0.0
    nf = nfluid(Eq)
    for lev in 0:(n_levels(solver.grid) - 1)
        dV = cell_volume(solver.grid, lev)
        u_mf = solver.state_new[lev + 1]
        cs_mf = solver.grid.cell_status[lev + 1]
        mfi = AMReX.JlMFIter(u_mf, false)
        try
            while AMReX.is_valid(mfi)
                vbx = AMReX.valid_box(mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                u_arr = AMReX.array4(u_mf, mfi)
                cs_arr = AMReX.iarray4(cs_mf, mfi)
                @inbounds for k in rz, j in ry, i in rx
                    Bit.is_true_leaf(cs_arr[i, j, k, 1]) || continue
                    for f in 1:nf
                        mass += u_arr[i, j, k, iFluidRho(Eq, f)] * dV
                    end
                end
                AMReX.next!(mfi)
            end
        finally
            AMReX.close!(mfi)
        end
    end
    mass = AMReX.parallel_reduce_sum_real(mass)
    return (; mass)
end

"""
    write_plotfile(solver::FluidSolver{Eq}, dirname::AbstractString)

Write an AMReX single-level or multi-level plotfile for `state_new`.
"""
function AMReX.write_plotfile(solver::FluidSolver{Eq}, dirname::AbstractString) where {Eq}
    vnames = collect(String, var_names(Eq))
    nlev = n_levels(solver.grid)
    geoms = [AMReX.geometry(solver.grid, l) for l in 0:(nlev - 1)]
    if nlev == 1
        AMReX.write_plotfile(
            String(dirname), solver.state_new[1], geoms[1];
            varnames = vnames, time = solver.time, step = solver.step,
        )
    else
        rrs = [AMReX.ref_ratio_tuple(solver.grid, l) for l in 0:(nlev - 2)]
        AMReX.write_plotfile(
            String(dirname), solver.state_new, geoms;
            varnames = vnames, time = solver.time, step = solver.step, ref_ratio = rrs,
        )
    end
    return dirname
end

"""
    write_idl_out(solver::FluidSolver{Eq}, filename::AbstractString; lev::Int=0)

Write a BATS-R-US / FLX ASCII IDL `.out` file for level `lev` (readable by `Batsrus.jl` and `flekspy`).
"""
function write_idl_out(solver::FluidSolver{Eq}, filename::AbstractString; lev::Int = 0) where {Eq}
    geom = AMReX.geometry(solver.grid, lev)
    dom = AMReX.domain(geom)
    rx_d, ry_d, rz_d = AMReX.bounds(dom)
    nx, ny, nz = length(rx_d), length(ry_d), length(rz_d)
    plo = AMReX.prob_lo(solver.grid, lev)
    dx = AMReX.cell_size(solver.grid, lev)
    nv = nvar(Eq)
    vnames = var_names(Eq)
    ndim = solver.grid.ndim

    # Assemble local patches across all ranks and sum-reduce to global array
    data = zeros(Float64, nx, ny, nz, nv)
    mf = solver.state_new[lev + 1]
    AMReX.each_fab(mf) do _, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            ii = i - first(rx_d) + 1
            jj = j - first(ry_d) + 1
            kk = k - first(rz_d) + 1
            for n in 1:nv
                data[ii, jj, kk, n] = arr[i, j, k, n]
            end
        end
    end
    AMReX.parallel_nprocs() > 1 && AMReX.parallel_reduce_sum_real_vec!(vec(data))
    AMReX.parallel_ioprocessor() || return filename

    open(filename, "w") do io
        println(io, "LingXiaoFluid.jl $(eq_name(Eq))")
        @printf(io, "%10d %18.10e %4d %4d %4d\n", solver.step, solver.time, ndim, 0, nv)
        if ndim == 1
            @printf(io, "%10d\n", nx)
            println(io, "x " * join(vnames, " "))
            for i in 1:nx
                xc = plo[1] + (i - 0.5) * dx[1]
                @printf(io, "%18.10e", xc)
                for n in 1:nv
                    @printf(io, " %18.10e", data[i, 1, 1, n])
                end
                println(io)
            end
        elseif ndim == 2
            @printf(io, "%10d %10d\n", nx, ny)
            println(io, "x y " * join(vnames, " "))
            for j in 1:ny, i in 1:nx
                xc = plo[1] + (i - 0.5) * dx[1]
                yc = plo[2] + (j - 0.5) * dx[2]
                @printf(io, "%18.10e %18.10e", xc, yc)
                for n in 1:nv
                    @printf(io, " %18.10e", data[i, j, 1, n])
                end
                println(io)
            end
        else
            @printf(io, "%10d %10d %10d\n", nx, ny, nz)
            println(io, "x y z " * join(vnames, " "))
            for k in 1:nz, j in 1:ny, i in 1:nx
                xc = plo[1] + (i - 0.5) * dx[1]
                yc = plo[2] + (j - 0.5) * dx[2]
                zc = plo[3] + (k - 0.5) * dx[3]
                @printf(io, "%18.10e %18.10e %18.10e", xc, yc, zc)
                for n in 1:nv
                    @printf(io, " %18.10e", data[i, j, k, n])
                end
                println(io)
            end
        end
    end
    return filename
end
