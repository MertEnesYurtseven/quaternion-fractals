using Quaternionic: Quaternion
using CUDA
using KernelAbstractions
using GLMakie

"""
    explore_gpu(c0::Quaternion; width=1280, height=720, max_iter=100, show_window=true)

GPU-accelerated real-time GLMakie quaternion Julia set viewer using a pre-allocated
`GPURenderContext` and `Observable` updates for high-FPS parameter morphing.
"""
function explore_gpu(
    c0::Quaternion;
    width::Int=1280,
    height::Int=720,
    max_iter::Int=100,
    backend=default_backend(),
    show_window::Bool=true
)
    ctx_ref = Ref(GPURenderContext(width, height; backend=backend))
    c_re = Observable(Float64(c0[1]))
    c_i  = Observable(Float64(c0[2]))
    c_j  = Observable(Float64(c0[3]))
    c_k  = Observable(Float64(c0[4]))
    iter_obs = Observable(max_iter)
    fps_obs = Observable(0.0)

    c_obs = lift(c_re, c_i, c_j, c_k) do a, b, c, d
        Quaternion(a, b, c, d)
    end

    img_obs = Observable(zeros(Float32, width, height))

    function recompute!(c::Quaternion, mi::Int)
        t = @elapsed raw = render_into!(ctx_ref[], c, mi; T=Float32)
        fps_obs[] = 1.0 / max(t, 1e-6)
        buf = img_obs[]
        if size(buf) != size(raw)
            buf = Matrix{Float32}(undef, size(raw))
        end
        denom = Float32(max(mi, 1))
        @inbounds for idx in eachindex(raw)
            v = raw[idx]
            buf[idx] = v < 0 ? 0.0f0 : Float32(v) / denom
        end
        img_obs[] = buf
    end

    recompute!(c0, max_iter)
    on(c_obs) do c
        recompute!(c, iter_obs[])
    end
    on(iter_obs) do mi
        recompute!(c_obs[], mi)
    end

    fig = Figure(size=(1100, 760), backgroundcolor=:gray10)
    status_label = lift(c_obs, fps_obs) do c, fps
        bname = ctx_ref[].backend isa CUDA.CUDABackend ? "CUDA GPU" : "CPU"
        return "GPU Escape Kernel [$bname] $(ctx_ref[].width)×$(ctx_ref[].height) | $(round(fps; digits=1)) FPS | c = $(round(c[1];digits=3)) + $(round(c[2];digits=3))i + $(round(c[3];digits=3))j + $(round(c[4];digits=3))k"
    end
    Label(fig[0, 1], status_label; color=:white, fontsize=15, tellwidth=false)

    ax = Axis(fig[1, 1]; aspect=DataAspect(), backgroundcolor=:black)
    image!(ax, img_obs; colormap=:inferno, colorrange=(0.0f0, 1.0f0))
    hidedecorations!(ax)

    sg = SliderGrid(
        fig[2, 1],
        (label="Re(c)",    range=-2.0:0.005:2.0, startvalue=Float64(c0[1]), format="{:.3f}"),
        (label="i(c)",     range=-2.0:0.005:2.0, startvalue=Float64(c0[2]), format="{:.3f}"),
        (label="j(c)",     range=-2.0:0.005:2.0, startvalue=Float64(c0[3]), format="{:.3f}"),
        (label="k(c)",     range=-2.0:0.005:2.0, startvalue=Float64(c0[4]), format="{:.3f}"),
        (label="max_iter", range=20:10:400,      startvalue=max_iter),
    )
    on(sg.sliders[1].value) do v; c_re[] = v; end
    on(sg.sliders[2].value) do v; c_i[]  = v; end
    on(sg.sliders[3].value) do v; c_j[]  = v; end
    on(sg.sliders[4].value) do v; c_k[]  = v; end
    on(sg.sliders[5].value) do v; iter_obs[] = Int(v); end

    if show_window
        display(fig)
    end
    return fig, (ctx=ctx_ref, c=c_obs, c_re=c_re, c_i=c_i, fps=fps_obs, img=img_obs)
end
