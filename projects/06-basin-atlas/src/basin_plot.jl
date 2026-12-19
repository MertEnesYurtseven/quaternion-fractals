using GLMakie

const BASIN_COLORS = [
    GLMakie.RGBf(0.05, 0.05, 0.07), # 0: boundary (black)
    GLMakie.RGBf(0.88, 0.22, 0.22), # 1: root r1 (red)
    GLMakie.RGBf(0.20, 0.78, 0.34), # 2: root r2 (green)
    GLMakie.RGBf(0.22, 0.44, 0.90), # 3: root r3 (blue)
]

"""
    plot_basins(bf::Matrix{Int}; xrange=(-2.0, 2.0), yrange=(-2.0, 2.0), title="Quaternion Basin of Attraction Atlas", save_path=nothing, show_window=false) -> Figure

Display a discrete basin atlas with black = boundary (0), red = r1 (1), green = r2 (2), blue = r3 (3).
"""
function plot_basins(
    bf::Matrix{Int};
    xrange::Tuple{Real,Real}=(-2.0, 2.0),
    yrange::Tuple{Real,Real}=(-2.0, 2.0),
    title::AbstractString="Quaternion Basin of Attraction Atlas",
    save_path::Union{Nothing,AbstractString}=nothing,
    show_window::Bool=false
)::Figure
    xs = collect(range(Float64(xrange[1]), Float64(xrange[2]), length=size(bf, 1)))
    ys = collect(range(Float64(yrange[1]), Float64(yrange[2]), length=size(bf, 2)))

    fig = Figure(size=(760, 700), backgroundcolor=:gray10)
    ax = Axis(
        fig[1, 1];
        title=title,
        xlabel="Re(q0)",
        ylabel="Im_i(q0)",
        aspect=DataAspect(),
        titlecolor=:white,
        xlabelcolor=:white,
        ylabelcolor=:white,
        xticklabelcolor=:white,
        yticklabelcolor=:white,
    )
    heatmap!(ax, xs, ys, Float32.(bf); colormap=BASIN_COLORS, colorrange=(-0.5f0, 3.5f0))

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
    plot_basin_pie(bf::Matrix{Int}; title="Basin Area Fractions", save_path=nothing, show_window=false) -> Figure

Plot a pie chart of basin area fractions.
"""
function plot_basin_pie(
    bf::Matrix{Int};
    title::AbstractString="Basin Area Fractions",
    save_path::Union{Nothing,AbstractString}=nothing,
    show_window::Bool=false
)::Figure
    stats = basin_statistics(bf)
    vals = Float64[stats[0], stats[1], stats[2], stats[3]]
    labels = ["Boundary", "Root r1 (1)", "Root r2 (e^{2πi/3})", "Root r3 (e^{-2πi/3})"]
    nz = findall(>(0.0), vals)

    fig = Figure(size=(680, 560))
    ax = Axis(fig[1, 1]; title=title, aspect=DataAspect())
    hidedecorations!(ax)
    hidespines!(ax)
    pie!(ax, vals[nz]; color=BASIN_COLORS[nz], radius=1.0, inner_radius=0.25)
    elems = [PolyElement(color=BASIN_COLORS[i]) for i in nz]
    Legend(fig[1, 2], elems, ["$(labels[i]) ($(round(100*vals[i]; digits=1))%)" for i in nz])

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
    plot_basin_entropy_vs_param(eps_values=range(0.0, 0.8, length=16); grid_size=256, max_iter=100, save_path=nothing, show_window=false)

Sweep perturbation `ε` in `q^3 - (1 - ε) = 0` and plot both spatial basin entropy `S_b(ε)`
and global basin entropy `S(ε)` vs `ε`.
"""
function plot_basin_entropy_vs_param(
    eps_values::AbstractVector{<:Real}=range(0.0, 0.8, length=16);
    grid_size::Int=256,
    max_iter::Int=100,
    save_path::Union{Nothing,AbstractString}=nothing,
    show_window::Bool=false
)
    sb_vals = Float64[]
    sg_vals = Float64[]
    for eps in eps_values
        nf = newton_basin_field(-2.0, 2.0, -2.0, 2.0, grid_size, :xy, max_iter, 1e-4; eps_pert=Float64(eps))
        push!(sb_vals, spatial_basin_entropy(nf; box_size=8))
        push!(sg_vals, basin_entropy(nf))
    end

    fig = Figure(size=(860, 480))
    ax = Axis(fig[1, 1]; title="Basin Entropy vs. Perturbation ε in q³ - (1 - ε) = 0",
        xlabel="Perturbation ε", ylabel="Entropy (nats)")
    lines!(ax, collect(eps_values), sb_vals; color=:crimson, linewidth=2.5, label="Spatial basin entropy S_b")
    scatter!(ax, collect(eps_values), sb_vals; color=:crimson, markersize=8)
    lines!(ax, collect(eps_values), sg_vals; color=:royalblue, linewidth=2.0, linestyle=:dash, label="Global basin entropy S")
    axislegend(ax; position=:rb)

    if save_path !== nothing
        mkpath(dirname(save_path))
        save(save_path, fig)
    end
    if show_window
        display(fig)
    end
    return (eps=collect(eps_values), spatial_entropy=sb_vals, global_entropy=sg_vals, fig=fig)
end
