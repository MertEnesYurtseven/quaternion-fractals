using Quaternionic: Quaternion
using CUDA
using KernelAbstractions
using GLMakie

"""
    compare_backends(c::Quaternion, width::Int=1024, height::Int=1024, max_iter::Int=100; T=Float64)

Run the identical KernelAbstractions `escape_time!` kernel on both `CUDA.CUDABackend()`
and `KernelAbstractions.CPU()`, verify pixel-perfect agreement (`all(res_gpu .== res_cpu)`),
and report timing and speedup.
"""
function compare_backends(
    c::Quaternion,
    width::Int=1024,
    height::Int=1024,
    max_iter::Int=100;
    T::Type{F}=Float64
) where {F<:AbstractFloat}
    cpu_backend = KernelAbstractions.CPU()
    gpu_backend = default_backend()

    # Warmup
    render_gpu(c, 32, 32, max_iter, cpu_backend; T=T)
    render_gpu(c, 32, 32, max_iter, gpu_backend; T=T)

    t_ka_cpu = @elapsed res_cpu = render_gpu(c, width, height, max_iter, cpu_backend; T=T)
    t_ka_gpu = @elapsed res_gpu = render_gpu(c, width, height, max_iter, gpu_backend; T=T)

    exact_match = all(res_gpu .== res_cpu)
    mismatches = count(res_gpu .!= res_cpu)
    speedup = t_ka_cpu / max(t_ka_gpu, 1e-9)

    @info "KernelAbstractions backend comparison" width height T exact_match mismatches ka_cpu_ms=round(t_ka_cpu * 1000; digits=2) ka_gpu_ms=round(t_ka_gpu * 1000; digits=2) speedup=round(speedup; digits=2)

    return (
        exact_match=exact_match,
        mismatches=mismatches,
        t_ka_cpu=t_ka_cpu,
        t_ka_gpu=t_ka_gpu,
        speedup=speedup,
        result_gpu=res_gpu,
        result_cpu=res_cpu,
    )
end
