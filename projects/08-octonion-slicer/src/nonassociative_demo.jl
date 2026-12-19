using Octonions
using StaticArrays
using GLMakie
using Random

"""
    find_interesting_parameters(; n_trials=24, grid_size=64, max_iter=50, rng=MersenneTwister(42))

Search random 8D octonion parameters `(c, d)` and slice planes to maximize the
non-associative difference metric between `((o^2)*c)*d + c` and `(o^2)*(c*d) + c`.
"""
function find_interesting_parameters(;
    n_trials::Int=24,
    grid_size::Int=64,
    max_iter::Int=50,
    rng::AbstractRNG=MersenneTwister(42)
)
    best_score = -1.0
    best_params = (
        c=Octonion(-0.4, 0.5, 0.3, 0.0, 0.2, 0.0, 0.0, 0.0),
        d=Octonion(0.6, 0.0, 0.0, 0.2, 0.5, -0.3, 0.2, 0.1),
        dim_x=1, dim_y=2,
        fixed=SVector{8,Float64}(0.0, 0.0, 0.2, 0.0, 0.15, 0.0, 0.0, 0.0),
    )

    for _ in 1:n_trials
        c = Octonion((0.6 .* randn(rng, 8))...)
        d = Octonion(0.5 + 0.3 * randn(rng), (0.35 .* randn(rng, 7))...)
        # Normalize d near unit norm so orbits don't trivially blow up or collapse
        d = d / max(abs(d), 0.5)
        fixed = SVector{8,Float64}(ntuple(_ -> 0.25 * randn(rng), 8))
        dim_x = rand(rng, 1:4)
        dim_y = rand(rng, 5:8)

        g_left  = octonion_slice(c, grid_size, grid_size, (-1.8, 1.8), (-1.8, 1.8), dim_x, dim_y, fixed, max_iter; scheme=:assoc_left, d=d)
        g_right = octonion_slice(c, grid_size, grid_size, (-1.8, 1.8), (-1.8, 1.8), dim_x, dim_y, fixed, max_iter; scheme=:assoc_right, d=d)

        diff_frac = count(g_left .!= g_right) / length(g_left)
        # Prefer rich images with both bounded and escaping pixels
        bounded_frac = count(==(-1), g_left) / length(g_left)
        richness = 4.0 * bounded_frac * (1.0 - bounded_frac)
        score = diff_frac * (0.3 + richness)
        if score > best_score
            best_score = score
            best_params = (c=c, d=d, dim_x=dim_x, dim_y=dim_y, fixed=fixed)
        end
    end
    return (best_params..., score=best_score)
end

"""
    run_nonassociative_demo(; width=256, height=256, max_iter=60, save_path=nothing, show_window=false)

Compare:
1. Standard `f1(o, c) = o^2 + c`
2. Non-commutative mixed `f2(o, c) = (o * c) * o + c` (and confirm flexibility `f2 == f3`)
3. Genuine non-associative left vs right: `((o^2)*c)*d + c` vs `(o^2)*(c*d) + c`
Produces a 4-panel GLMakie comparison figure including the difference map highlighting
where octonion non-associativity alters escape behavior.
"""
function run_nonassociative_demo(;
    width::Int=256,
    height::Int=256,
    max_iter::Int=60,
    save_path::Union{Nothing,AbstractString}=nothing,
    show_window::Bool=false
)
    best = find_interesting_parameters(; n_trials=20, grid_size=64, max_iter=40)
    c, d, dim_x, dim_y, fixed = best.c, best.d, best.dim_x, best.dim_y, best.fixed

    g_f1    = octonion_slice(c, width, height, (-1.8, 1.8), (-1.8, 1.8), dim_x, dim_y, fixed, max_iter; scheme=:standard)
    g_f2    = octonion_slice(c, width, height, (-1.8, 1.8), (-1.8, 1.8), dim_x, dim_y, fixed, max_iter; scheme=:mixed_left)
    g_f3    = octonion_slice(c, width, height, (-1.8, 1.8), (-1.8, 1.8), dim_x, dim_y, fixed, max_iter; scheme=:mixed_right)
    g_left  = octonion_slice(c, width, height, (-1.8, 1.8), (-1.8, 1.8), dim_x, dim_y, fixed, max_iter; scheme=:assoc_left, d=d)
    g_right = octonion_slice(c, width, height, (-1.8, 1.8), (-1.8, 1.8), dim_x, dim_y, fixed, max_iter; scheme=:assoc_right, d=d)

    diff_assoc = abs.(Float32.(g_left) .- Float32.(g_right))
    diff_f1_f2 = abs.(Float32.(g_f1) .- Float32.(g_f2))
    flex_match = all(g_f2 .== g_f3)
    assoc_diff_pixels = count(>(0.0f0), diff_assoc)

    @info "Project 08 non-associativity demo" dim_x dim_y flex_match assoc_diff_pixels total_pixels=length(diff_assoc)

    fig = Figure(size=(1320, 720), backgroundcolor=:gray10)
    Label(fig[0, 1:2], "Octonion Non-Associativity Demo — Slice ($(OCT_DIM_NAMES[dim_x]), $(OCT_DIM_NAMES[dim_y]))"; color=:white, fontsize=16, tellwidth=false)

    ax1 = Axis(fig[1, 1]; title="f1: o² + c (Standard)", aspect=DataAspect(), titlecolor=:white)
    heatmap!(ax1, Float32.(g_f1); colormap=:inferno)
    hidedecorations!(ax1)

    ax2 = Axis(fig[1, 2]; title="Left-Assoc: ((o²)*c)*d + k", aspect=DataAspect(), titlecolor=:white)
    heatmap!(ax2, Float32.(g_left); colormap=:inferno)
    hidedecorations!(ax2)

    ax3 = Axis(fig[2, 1]; title="Right-Assoc: (o²)*(c*d) + k", aspect=DataAspect(), titlecolor=:white)
    heatmap!(ax3, Float32.(g_right); colormap=:inferno)
    hidedecorations!(ax3)

    ax4 = Axis(fig[2, 2]; title="|Left - Right| Non-Associativity Map ($assoc_diff_pixels diff px)", aspect=DataAspect(), titlecolor=:white)
    hi = max(maximum(diff_assoc), 1.0f0)
    hm = heatmap!(ax4, diff_assoc; colormap=:plasma, colorrange=(0.0f0, hi))
    Colorbar(fig[2, 3], hm; label="|Δ iter|", labelcolor=:white, ticklabelcolor=:white)
    hidedecorations!(ax4)

    if save_path !== nothing
        mkpath(dirname(save_path))
        save(save_path, fig)
    end
    if show_window
        display(fig)
    end
    return (
        fig=fig, g_f1=g_f1, g_f2=g_f2, g_f3=g_f3, g_left=g_left, g_right=g_right,
        diff_assoc=diff_assoc, diff_f1_f2=diff_f1_f2, flex_match=flex_match,
        assoc_diff_pixels=assoc_diff_pixels,
    )
end
