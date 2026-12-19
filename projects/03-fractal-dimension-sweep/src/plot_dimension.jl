using GLMakie

"""
    plot_dimension_sweep(params::AbstractVector{<:Real}, dimensions::AbstractVector{<:Real}; xlabel, title, save_path, show_window) -> Figure

Plot estimated fractal box-counting dimension vs. parameter `c`, filtering out NaN/Inf,
color-coding filled/interior points (`D >= 1.75`) vs. boundary/fractal/dust points, and
drawing the theoretical topological upper bound `D = 2.0`.
"""
function plot_dimension_sweep(
    params::AbstractVector{<:Real},
    dimensions::AbstractVector{<:Real};
    xlabel::AbstractString="Parameter",
    title::AbstractString="Quaternion Julia Set Box-Counting Dimension vs. Parameter",
    save_path::Union{Nothing,AbstractString}=nothing,
    show_window::Bool=false
)::Figure
    valid_idx = findall(i -> isfinite(params[i]) && isfinite(dimensions[i]), eachindex(params))
    px = Float64[params[i] for i in valid_idx]
    py = Float64[dimensions[i] for i in valid_idx]

    fig = Figure(size=(920, 520))
    ax = Axis(
        fig[1, 1];
        title=title,
        xlabel=xlabel,
        ylabel="Box-Counting Dimension D",
        limits=(nothing, (-0.05, 2.15))
    )

    hlines!(ax, [2.0]; color=:gray50, linestyle=:dash, linewidth=1.5, label="Topological dim = 2.0")
    hlines!(ax, [1.0]; color=:gray70, linestyle=:dot, linewidth=1.2, label="Line dim = 1.0")

    if !isempty(px)
        lines!(ax, px, py; color=:steelblue, linewidth=2.0, label="D(param)")
        inside_mask = py .>= 1.75
        outside_mask = .!inside_mask
        if any(inside_mask)
            scatter!(ax, px[inside_mask], py[inside_mask]; color=:royalblue, markersize=8, label="Filled / Interior (D ≥ 1.75)")
        end
        if any(outside_mask)
            scatter!(ax, px[outside_mask], py[outside_mask]; color=:darkorange, markersize=8, label="Boundary / Dust (D < 1.75)")
        end
    end

    axislegend(ax; position=:rb)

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
    plot_3d_landscape(masks::Vector{Matrix{Bool}}, params::AbstractVector{<:Real}, dims::AbstractVector{<:Real}; save_path, show_window) -> Figure

Render a 3D landscape where each slice along the parameter axis shows the 1D column density
profile of the 2D Julia set mask, weighted by fractal dimension.
"""
function plot_3d_landscape(
    masks::Vector{Matrix{Bool}},
    params::AbstractVector{<:Real},
    dims::AbstractVector{<:Real};
    save_path::Union{Nothing,AbstractString}=nothing,
    show_window::Bool=false
)::Figure
    n_p = length(masks)
    nx = size(masks[1], 1)
    xs = collect(range(-2.0, 2.0, length=nx))
    ps = Float64.(params)
    Z = Matrix{Float64}(undef, nx, n_p)
    for (k, m) in enumerate(masks)
        d_scale = isfinite(dims[k]) ? dims[k] : 0.0
        for i in 1:nx
            # Column occupancy profile weighted by dimension
            Z[i, k] = (sum(@view m[i, :]) / size(m, 2)) * d_scale
        end
    end

    fig = Figure(size=(900, 620))
    ax = Axis3(
        fig[1, 1];
        title="Julia Set Dimension Landscape",
        xlabel="Re(q) slice",
        ylabel="Parameter c",
        zlabel="Occupancy × Dimension"
    )
    sf = surface!(ax, xs, ps, Z; colormap=:plasma)
    Colorbar(fig[1, 2], sf; label="Height")

    if save_path !== nothing
        mkpath(dirname(save_path))
        save(save_path, fig)
    end
    if show_window
        display(fig)
    end
    return fig
end
