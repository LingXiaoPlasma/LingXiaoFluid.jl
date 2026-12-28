module LingXiaoFluidKAExt

using KernelAbstractions
using Adapt
using Atomix
using StaticArrays: SVector, MVector, SMatrix
using LinearAlgebra: I, norm
using AMReX
using LingXiaoBase: LingXiaoBase, _choose_wg, amrex_mf_descriptor, amrex_mf_descriptor_and_dims
using LingXiaoFluid

const KA = KernelAbstractions
const Bit = LingXiaoBase.Bit
const LF = LingXiaoFluid

include("ka/cache.jl")
include("ka/fv_kernels.jl")
include("ka/bc_ct_kernels.jl")
include("ka/physics_amr_kernels.jl")
include("ka/implicit_kernels.jl")
include("ka/diagnostics_coupling_kernels.jl")

end
