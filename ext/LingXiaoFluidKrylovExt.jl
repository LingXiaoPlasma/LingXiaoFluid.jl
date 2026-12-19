module LingXiaoFluidKrylovExt

using Krylov: Krylov
using LinearAlgebra: I
using LingXiaoFluid: LingXiaoFluid

function _create_gmres_workspace(n::Int, b)
    return Krylov.GmresWorkspace(n, n, typeof(b))
end

function _gmres_solve!(
        sol_out, A_op, b;
        ws = nothing,
        M = I,
        N = I,
        rtol::Float64 = 1.0e-6,
        atol::Float64 = 1.0e-12,
        itmax::Int = 100,
    )::Tuple{Int, Bool}
    if ws === nothing
        sol, stats = Krylov.gmres(A_op, b; M = M, N = N, rtol = rtol, atol = atol, itmax = itmax)
        copyto!(sol_out, sol)
        return (Int(stats.niter), Bool(stats.solved))
    end
    Krylov.gmres!(ws, A_op, b; M = M, N = N, rtol = rtol, atol = atol, itmax = itmax)
    copyto!(sol_out, ws.x)
    return (Int(ws.stats.niter), Bool(ws.stats.solved))
end

end # module LingXiaoFluidKrylovExt
