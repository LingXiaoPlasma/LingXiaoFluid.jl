# Extension hooks implemented by `ext/LingXiaoFluidKAExt.jl` when
# KernelAbstractions, Adapt, and Atomix are loaded.
#
# Every stub uses `::Any` for the solver/container dispatch slots with an explicit
# concrete return type so extension methods strictly specialize them without method
# overwriting, while CPU call sites remain 100% inferred (`0` Core.Box / `::Any`
# and `0 B` steady-state allocations).

@inline function _gpu_invalidate_cache!(solver::FluidSolver)::Nothing
    solver._gpu_cache[] = nothing
    return nothing
end

const _IN_GPU_STREAM = Ref(false)

@inline function _with_gpu_stream(f::F, grid::FluidGrid; sync_on_exit::Bool = false) where {F}
    if !grid.is_gpu || _IN_GPU_STREAM[]
        return f()
    end
    if Base.get_extension(AMReX, :AMReXCUDAExt) === nothing
        _ka_ext_missing("_with_gpu_stream")
    end
    _IN_GPU_STREAM[] = true
    try
        return AMReX.with_julia_stream(f; sync_on_exit = sync_on_exit)
    finally
        _IN_GPU_STREAM[] = false
    end
end

function _ka_ext_missing(fn::AbstractString)
    error(
        "GPU execution for `LingXiaoFluid.$fn` requires `KernelAbstractions`, `Adapt`, and `Atomix` " *
            "(and `using CUDA` for NVIDIA GPUs) to activate `LingXiaoFluidKAExt`.",
    )
end

@noinline function _gpu_compute_fluxes_dir_level!(
        ::Any, ::Int, ::Any, ::Any, ::Val{Dir},
    )::Nothing where {Dir}
    return _ka_ext_missing("_gpu_compute_fluxes_dir_level!")
end

@noinline function _gpu_update_cells_level!(
        ::Any, ::Int, ::Float64, ::StageInfo, ::Val{ActiveDirs},
    )::Int where {ActiveDirs}
    return _ka_ext_missing("_gpu_update_cells_level!")
end

@noinline function _gpu_after_step_level!(
        ::Any, ::Int, ::Float64, ::Val{NV},
    )::Nothing where {NV}
    return _ka_ext_missing("_gpu_after_step_level!")
end

@noinline function _gpu_compute_level_dt(::Any, ::Int)::Float64
    return _ka_ext_missing("_gpu_compute_level_dt")
end

@noinline function _gpu_max_resistivity_level(::Any, ::Int, ::Any)::Float64
    return _ka_ext_missing("_gpu_max_resistivity_level")
end

@noinline function _gpu_apply_outer_bc!(
        ::Any, ::Any, ::Int, ::BCConfig, ::Any, ::Float64, ::Any,
    )::Nothing
    return _ka_ext_missing("_gpu_apply_outer_bc!")
end

@noinline function _gpu_apply_body_bc!(
        ::Any, ::Any, ::Int, ::Any,
    )::Nothing
    return _ka_ext_missing("_gpu_apply_body_bc!")
end

@noinline function _gpu_add_hall_resistive_fluxes_level!(::Any, ::Int)::Nothing
    return _ka_ext_missing("_gpu_add_hall_resistive_fluxes_level!")
end

@noinline function _gpu_fill_face_B_ghosts_ct!(
        ::Any, ::Any, ::Int,
    )::Nothing
    return _ka_ext_missing("_gpu_fill_face_B_ghosts_ct!")
end

@noinline function _gpu_fill_flux_ghosts_ct!(::Any, ::Int)::Nothing
    return _ka_ext_missing("_gpu_fill_flux_ghosts_ct!")
end

@noinline function _gpu_compute_ct_edge_E_level!(::Any, ::Int)::Nothing
    return _ka_ext_missing("_gpu_compute_ct_edge_E_level!")
end

@noinline function _gpu_update_ct_face_B_level!(
        ::Any, ::Int, ::Float64, ::StageInfo,
    )::Nothing
    return _ka_ext_missing("_gpu_update_ct_face_B_level!")
end

@noinline function _gpu_sync_cell_B_from_face_B_level!(::Any, ::Int)::Nothing
    return _ka_ext_missing("_gpu_sync_cell_B_from_face_B_level!")
end

@noinline function _gpu_compute_ct_divb(::Any, ::Int)::Float64
    return _ka_ext_missing("_gpu_compute_ct_divb")
end

@noinline function _gpu_reflux_level!(::Any, ::Int)::Nothing
    return _ka_ext_missing("_gpu_reflux_level!")
end

@noinline function _gpu_correct_electron_fluid!(
        ::Any, ::Bool, ::Int,
    )::Nothing
    return _ka_ext_missing("_gpu_correct_electron_fluid!")
end

@noinline function _gpu_amr_build_tag_masks!(
        ::Any, ::Any, ::Int,
    )::Vector{AMReX.JliMultiFabAllocated}
    return _ka_ext_missing("_gpu_amr_build_tag_masks!")
end

@noinline function _gpu_semi_implicit_gmres!(
        ::Any, ::Float64,
    )::NamedTuple{(:iters, :converged), Tuple{Int, Bool}}
    return _ka_ext_missing("_gpu_semi_implicit_gmres!")
end

@noinline function _gpu_semi_implicit_mlmg!(
        ::Any, ::Float64,
    )::NamedTuple{(:iters, :converged), Tuple{Int, Bool}}
    return _ka_ext_missing("_gpu_semi_implicit_mlmg!")
end

@noinline function _gpu_advance_implicit!(
        ::Any, ::Float64,
    )::NamedTuple{(:gmres_iters, :converged, :n_impl_cells), Tuple{Int, Bool, Int}}
    return _ka_ext_missing("_gpu_advance_implicit!")
end

@noinline function _gpu_compute_totals_scalar(
        ::Any,
    )::NamedTuple{(:mass,), Tuple{Float64}}
    return _ka_ext_missing("_gpu_compute_totals_scalar")
end

@noinline function _gpu_compute_totals_mhd(
        ::Any,
    )::NamedTuple{(:mass, :momentum, :b_energy, :total_energy, :max_div_b), Tuple{Float64, NTuple{3, Float64}, Float64, Float64, Float64}}
    return _ka_ext_missing("_gpu_compute_totals_mhd")
end

@noinline function _gpu_compute_totals_moment(
        ::Any,
    )::NamedTuple{(:mass, :momentum, :fluid_energy, :em_energy, :total_energy, :max_div_b), Tuple{Float64, NTuple{3, Float64}, Float64, Float64, Float64, Float64}}
    return _ka_ext_missing("_gpu_compute_totals_moment")
end

@noinline function _gpu_compute_totals_generic(
        ::Any,
    )::NamedTuple{(:mass,), Tuple{Float64}}
    return _ka_ext_missing("_gpu_compute_totals_generic")
end

@noinline function _gpu_sample_point_interior(
        ::Any, ::NTuple{3, Float64}, ::Val{NV},
    )::SVector{NV, Float64} where {NV}
    return _ka_ext_missing("_gpu_sample_point_interior")
end

@noinline function _gpu_compute_ground_mag(
        ::Any, ::NTuple{3, Float64}, ::Float64,
    )::SVector{3, Float64}
    return _ka_ext_missing("_gpu_compute_ground_mag")
end

@noinline function _gpu_extract_pic_coupling_state!(
        ::Any, ::Any, ::Any, ::Int,
    )::Nothing
    return _ka_ext_missing("_gpu_extract_pic_coupling_state!")
end

@noinline function _gpu_inject_pic_feedback!(
        ::Any, ::Any, ::Any, ::Int, ::Float64,
    )::Nothing
    return _ka_ext_missing("_gpu_inject_pic_feedback!")
end

@noinline function _gpu_apply_exosphere_sources!(
        ::Any, ::Any, ::Float64,
    )::Nothing
    return _ka_ext_missing("_gpu_apply_exosphere_sources!")
end
