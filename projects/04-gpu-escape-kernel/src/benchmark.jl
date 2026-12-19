using Quaternionic: Quaternion
using CUDA
using KernelAbstractions
using GLMakie

"""
    benchmark(c::Quaternion, resolutions=[128, 256, 512, 1024, 2048]; max_iter=100, T=Float32, save_path=nothing, show_window=false)

Benchmark CPU vs. GPU (CUDA) escape-time rendering across multiple square resolutions
plus a 4K (3840×2160) GPU benchmark. Generates a speedup & runtime comparison figure.
"""
function benchmark(
    c::Quaternion,
    resolutions::AbstractVector{Int}=[128, 256, 512, 1024, 2048];
    max_iter::Int=100,
    T::Type{F}=Float32,
    save_path::Union{Nothing,AbstractString}=nothing,
    show_window::Bool=false
) where {F<:AbstractFloat}
    backend = default_backend()
    # Warmup both CPU and GPU kernels
    render_cpu(c, 32, 32, max_iter; T=T)
    render_gpu(c, 32, 32, max_iter, backend; T=T)

    cpu_times = Float64[]
    gpu_times = Float64[]
    speedups = Float64[]

    for res in resolutions
        t_cpu = @elapsed render_cpu(c, res, res, max_iter; T=T)
        t_gpu = @elapsed render_gpu(c, res, res, max_iter, backend; T=T)
        sp = t_cpu / max(t_gpu, 1e-9)
        push!(cpu_times, t_cpu)
        push!(gpu_times, t_gpu)
        push!(speedups, sp)
        @info "Benchmark $(res)×$(res)" cpu_ms=round(t_cpu * 1000; digits=2) gpu_ms=round(t_gpu * 1000; digits=2) speedup=round(sp; digits=2)
    end

    # 4K UHD (3840x2160) GPU timing
    t_4k_gpu = @elapsed render_gpu(c, 3840, 2160, max_iter, backend; T=T)
    fps_4k = 1.0 / max(t_4k_gpu, 1e-9)
    @info "4K (3840×2160) GPU render" gpu_ms=round(t_4k_gpu * 1000; digits=2) fps=round(fps_4k; digits=1)

    fig = Figure(size=(1100, 480))
    ax1 = Axis(fig[1, 1]; title="GPU Speedup vs. Resolution ($T, max_iter=$max_iter)", xlabel="Grid width/height (pixels)", ylabel="Speedup (CPU / GPU)")
    lines!(ax1, collect(resolutions), speedups; color=:royalblue, linewidth=2.5, label="Speedup")
    scatter!(ax1, collect(resolutions), speedups; color=:crimson, markersize=10)
    hlines!(ax1, [1.0]; color=:gray50, linestyle=:dash, label="Break-even (1×)")
    axislegend(ax1; position=:lt)

    ax2 = Axis(fig[1, 2]; title="Render Time (ms, log scale)", xlabel="Grid width/height (pixels)", ylabel="Time (ms)", yscale=log10)
    lines!(ax2, collect(resolutions), cpu_times .* 1000; color=:darkorange, linewidth=2.5, label="CPU")
    scatter!(ax2, collect(resolutions), cpu_times .* 1000; color=:darkorange, markersize=9)
    lines!(ax2, collect(resolutions), gpu_times .* 1000; color=:seagreen, linewidth=2.5, label="GPU (CUDA)")
    scatter!(ax2, collect(resolutions), gpu_times .* 1000; color=:seagreen, markersize=9)
    axislegend(ax2; position=:lt)

    if save_path !== nothing
        mkpath(dirname(save_path))
        save(save_path, fig)
    end
    if show_window
        display(fig)
    end

    return (
        resolutions=collect(resolutions),
        cpu_times=cpu_times,
        gpu_times=gpu_times,
        speedups=speedups,
        t_4k_gpu=t_4k_gpu,
        fps_4k=fps_4k,
        fig=fig,
    )
end
