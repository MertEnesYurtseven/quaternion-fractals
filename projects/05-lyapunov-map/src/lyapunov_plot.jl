using Quaternionic: Quaternion
using GLMakie
using CUDA

"""
    plot_lyapunov_map(lambda_matrix::Matrix{Float64}, x_range, y_range=x_range; title, xlabel, ylabel, colorrange, save_path, show_window) -> Figure

Render a Lyapunov exponent map using a diverging `:coolwarm` colormap centered at `λ = 0`
(blue = stable negative λ, white/bright = edge of chaos λ ≈ 0, red = chaotic positive λ).
"""
function plot_lyapunov_map(
    lambda_matrix::Matrix{Float64},
    x_range::AbstractVector{<:Real},
    y_range::AbstractVector{<:Real}=x_range;
    title::AbstractString="Lyapunov Exponent Map of Quaternion Julia/Mandelbrot Set",
    xlabel::AbstractString="Re(c)",
    ylabel::AbstractString="Im_i(c)",
    colorrange::Tuple{Float64,Float64}=(-2.5, 2.5),
    save_path::Union{Nothing,AbstractString}=nothing,
    show_window::Bool=false
)::Figure
    xs = collect(range(Float64(first(x_range)), Float64(last(x_range)), length=size(lambda_matrix, 1)))
    ys = collect(range(Float64(first(y_range)), Float64(last(y_range)), length=size(lambda_matrix, 2)))

    fig = Figure(size=(820, 680), backgroundcolor=:gray10)
    ax = Axis(
        fig[1, 1];
        title=title,
        xlabel=xlabel,
        ylabel=ylabel,
        aspect=DataAspect(),
        titlecolor=:white,
        xlabelcolor=:white,
        ylabelcolor=:white,
        xticklabelcolor=:white,
        yticklabelcolor=:white,
    )
    hm = heatmap!(ax, xs, ys, lambda_matrix; colormap=:coolwarm, colorrange=colorrange)
    Colorbar(fig[1, 2], hm; label="Lyapunov exponent λ", labelcolor=:white, ticklabelcolor=:white)

    if save_path !== nothing
        mkpath(dirname(save_path))
        save(save_path, fig)
    end
    if show_window
        display(fig)
    end
    return fig
end

"""
    plot_escape_time_comparison(c_range_x, c_range_y=c_range_x; grid_size=256, n_iter=400, n_transient=100, max_escape_iter=100, save_path=nothing, show_window=false) -> Figure

Render the Lyapunov exponent map and the classic Mandelbrot escape-time map side by side
to highlight structure revealed by Lyapunov exponents (such as stability islands and parabolic necks).
"""
function plot_escape_time_comparison(
    c_range_x::AbstractVector{<:Real},
    c_range_y::AbstractVector{<:Real}=c_range_x;
    grid_size::Int=256,
    n_iter::Int=400,
    n_transient::Int=100,
    max_escape_iter::Int=100,
    save_path::Union{Nothing,AbstractString}=nothing,
    show_window::Bool=false
)::Figure
    q0 = Quaternion(0.0, 0.0, 0.0, 0.0)
    lm = lyapunov_field(c_range_x, c_range_y, q0, n_iter, n_transient, grid_size; mode=:parameter)

    xs = collect(range(Float64(first(c_range_x)), Float64(last(c_range_x)), length=grid_size))
    ys = collect(range(Float64(first(c_range_y)), Float64(last(c_range_y)), length=grid_size))

    esc = Matrix{Float64}(undef, grid_size, grid_size)
    Threads.@threads for j in 1:grid_size
        cy = ys[j]
        @inbounds for i in 1:grid_size
            cx = xs[i]
            qa, qb = 0.0, 0.0
            val = 0.0
            for iter in 1:max_escape_iter
                na = qa*qa - qb*qb + cx
                nb = 2.0*qa*qb + cy
                qa, qb = na, nb
                if qa*qa + qb*qb > 4.0
                    val = Float64(iter) / Float64(max_escape_iter)
                    break
                end
            end
            esc[i, j] = val
        end
    end

    fig = Figure(size=(1320, 560), backgroundcolor=:gray10)
    ax1 = Axis(fig[1, 1]; title="Lyapunov Exponent Map", xlabel="Re(c)", ylabel="Im_i(c)",
        aspect=DataAspect(), titlecolor=:white, xlabelcolor=:white, ylabelcolor=:white, xticklabelcolor=:white, yticklabelcolor=:white)
    hm1 = heatmap!(ax1, xs, ys, lm; colormap=:coolwarm, colorrange=(-2.5, 2.5))
    Colorbar(fig[1, 2], hm1; label="λ", labelcolor=:white, ticklabelcolor=:white)

    ax2 = Axis(fig[1, 3]; title="Escape-Time Map", xlabel="Re(c)", ylabel="Im_i(c)",
        aspect=DataAspect(), titlecolor=:white, xlabelcolor=:white, ylabelcolor=:white, xticklabelcolor=:white, yticklabelcolor=:white)
    hm2 = heatmap!(ax2, xs, ys, esc; colormap=:inferno, colorrange=(0.0, 1.0))
    Colorbar(fig[1, 4], hm2; label="Normalized escape iter", labelcolor=:white, ticklabelcolor=:white)

    if save_path !== nothing
        mkpath(dirname(save_path))
        save(save_path, fig)
    end
    if show_window
        display(fig)
    end
    return fig
end
