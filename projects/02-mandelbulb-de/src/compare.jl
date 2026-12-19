using Quaternionic: Quaternion
using StaticArrays
using GLMakie
using Statistics

"""
    compare_de_methods(c::Quaternion; width=200, height=200, max_steps=96, max_iter=24, w_slice=0.0, save_path=nothing, show_window=false)

Render the same 3D quaternion Mandelbulb / Julia view using both the hand-coded quaternion
derivative DE and the ForwardDiff automatic differentiation DE, display them side-by-side
alongside a pixel-wise discrepancy map, and print timing & accuracy statistics.
"""
function compare_de_methods(
    c::Quaternion;
    width::Int=200,
    height::Int=200,
    max_steps::Int=96,
    max_iter::Int=24,
    bailout::Float64=4.0,
    hit_eps::Float64=2e-4,
    w_slice::Float64=0.0,
    save_path::Union{Nothing,AbstractString}=nothing,
    show_window::Bool=false
)
    origin = SVector(0.0, 0.0, -3.5)
    dirs = make_ray_grid(width, height; eye=origin, fov_deg=45.0)

    # Hand-coded DE (CPU + GPU timing)
    t_hand_cpu = @elapsed depth_hand = render_depth(
        dirs, c; origin=origin, de_fn=distance_hand,
        max_steps=max_steps, max_iter=max_iter, bailout=bailout,
        hit_eps=hit_eps, w_slice=w_slice, use_gpu=false
    )
    t_hand_gpu = CUDA.functional() ? (@elapsed depth_gpu = render_depth(
        dirs, c; origin=origin, de_fn=distance_hand,
        max_steps=max_steps, max_iter=max_iter, bailout=bailout,
        hit_eps=hit_eps, w_slice=w_slice, use_gpu=true
    )) : NaN

    t_autodiff = @elapsed depth_auto = render_depth(
        dirs, c; origin=origin, de_fn=distance_autodiff,
        max_steps=max_steps, max_iter=max_iter, bailout=bailout,
        hit_eps=hit_eps, w_slice=w_slice, use_gpu=false
    )

    shaded_hand = render_shaded(dirs, depth_hand, c; origin=origin, de_fn=distance_hand, max_iter=max_iter, bailout=bailout, w_slice=w_slice)
    shaded_auto = render_shaded(dirs, depth_auto, c; origin=origin, de_fn=distance_autodiff, max_iter=max_iter, bailout=bailout, w_slice=w_slice)

    # Pixel-wise depth discrepancy on mutually hit pixels
    diff_map = zeros(Float64, width, height)
    hit_diffs = Float64[]
    for idx in eachindex(depth_hand)
        dh = depth_hand[idx]
        da = depth_auto[idx]
        if isfinite(dh) && isfinite(da)
            d = abs(dh - da)
            diff_map[idx] = d
            push!(hit_diffs, d)
        elseif isfinite(dh) != isfinite(da)
            diff_map[idx] = 1.0
        end
    end

    max_diff = isempty(hit_diffs) ? 0.0 : maximum(hit_diffs)
    mean_diff = isempty(hit_diffs) ? 0.0 : mean(hit_diffs)
    @info "Project 02 DE comparison" width height t_hand_cpu=round(t_hand_cpu; digits=4) t_hand_gpu=round(t_hand_gpu; digits=4) t_autodiff=round(t_autodiff; digits=4) hit_pixels=length(hit_diffs) max_depth_diff=max_diff mean_depth_diff=mean_diff

    fig = Figure(size=(1350, 480), backgroundcolor=:gray10)
    Label(
        fig[0, 1:3],
        "Quaternion Distance Estimator Comparison — c = $(round(c[1];digits=3)) + $(round(c[2];digits=3))i + $(round(c[3];digits=3))j + $(round(c[4];digits=3))k";
        color=:white, fontsize=16, tellwidth=false
    )

    ax1 = Axis(fig[1, 1]; title="Hand-Coded DE ($(round(t_hand_cpu*1000;digits=1)) ms CPU / $(round(t_hand_gpu*1000;digits=1)) ms GPU)", aspect=DataAspect(), titlecolor=:white)
    image!(ax1, shaded_hand)
    hidedecorations!(ax1)

    ax2 = Axis(fig[1, 2]; title="ForwardDiff DE ($(round(t_autodiff*1000;digits=1)) ms CPU)", aspect=DataAspect(), titlecolor=:white)
    image!(ax2, shaded_auto)
    hidedecorations!(ax2)

    ax3 = Axis(fig[1, 3]; title="|Depth Diff| (max=$(round(max_diff; sigdigits=2)))", aspect=DataAspect(), titlecolor=:white)
    hi = max(maximum(diff_map), 1e-9)
    hm = heatmap!(ax3, diff_map; colormap=:viridis, colorrange=(0.0, hi))
    Colorbar(fig[1, 4], hm; label="Absolute depth difference", labelcolor=:white, ticklabelcolor=:white)
    hidedecorations!(ax3)

    if save_path !== nothing
        mkpath(dirname(save_path))
        save(save_path, fig)
    end
    if show_window
        display(fig)
    end

    return (
        fig=fig,
        depth_hand=depth_hand,
        depth_auto=depth_auto,
        diff_map=diff_map,
        t_hand_cpu=t_hand_cpu,
        t_hand_gpu=t_hand_gpu,
        t_autodiff=t_autodiff,
        max_diff=max_diff,
        mean_diff=mean_diff,
    )
end
