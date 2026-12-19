using FractalDimensions
using GLMakie
using Statistics

"""
    fast_boxcount_dim(raw_escape::Matrix{Int32}) -> Tuple{Float64, Float64}

Compute box-counting dimension `D` and resolution-based uncertainty `±σ` from a raw escape
matrix (`v < 0` is inside the Julia set). Ultra-fast (< 0.3 ms) for real-time slider updates.
"""
function fast_boxcount_dim(raw_escape::Matrix{Int32})::Tuple{Float64,Float64}
    w, h = size(raw_escape)
    n_in = count(<(Int32(0)), raw_escape)
    unc = 1.0 / sqrt(Float64(min(w, h)))
    n_in == 0 && return NaN, unc
    n_in == length(raw_escape) && return 2.0, unc
    n_in <= 3 && return 0.0, unc

    min_dim = min(w, h)
    box_sizes = Int[]
    b = 1
    while b <= max(2, min_dim ÷ 4)
        push!(box_sizes, b)
        b *= 2
    end
    length(box_sizes) < 2 && return NaN, unc

    lx = Float64[]
    ly = Float64[]
    for bs in box_sizes
        nx = cld(w, bs)
        ny = cld(h, bs)
        occ = 0
        @inbounds for by in 0:(ny - 1), bx in 0:(nx - 1)
            x1 = bx * bs + 1; x2 = min((bx + 1) * bs, w)
            y1 = by * bs + 1; y2 = min((by + 1) * bs, h)
            found = false
            for j in y1:y2, i in x1:x2
                if raw_escape[i, j] < Int32(0)
                    found = true; break
                end
            end
            occ += found ? 1 : 0
        end
        if occ > 0
            push!(lx, log(Float64(min_dim) / Float64(bs)))
            push!(ly, log(Float64(occ)))
        end
    end
    length(ly) < 2 && return NaN, unc

    mx = mean(lx); my = mean(ly)
    num = sum((x - mx) * (y - my) for (x, y) in zip(lx, ly))
    den = sum((x - mx)^2 for x in lx)
    den <= 1e-15 && return NaN, unc
    slope = clamp(num / den, 0.0, 2.0)
    # Uncertainty from residual standard error of log-log regression + resolution floor
    res_var = mean((y - (my + slope * (x - mx)))^2 for (x, y) in zip(lx, ly))
    se = sqrt(max(res_var, 0.0) / max(den, 1e-12))
    return slope, max(se, unc * 0.25)
end

"""
    build_dimension_panel(fig, position, obs::DashboardObservables) -> NamedTuple

Build Panel 3: Live large-text box-counting dimension readout + uncertainty, theoretical
bounds `[0, 2]` shaded band, scrolling history plot of recent dimensions, and a
"Compute High-Res (512²)" refinement button.
"""
function build_dimension_panel(fig::Figure, position, obs::DashboardObservables)
    gl = position isa GridLayout ? position : GridLayout(position)

    readout_text = lift(obs.dim_value, obs.dim_uncertainty) do d, u
        if isnan(d)
            return "D = N/A (empty set)"
        else
            return "D = $(round(d; digits=3)) ± $(round(u; digits=3))"
        end
    end

    header = gl[1, 1] = GridLayout()
    Label(header[1, 1], "3. Box-Counting Dimension"; color=:white, fontsize=14, halign=:left)
    Label(header[1, 2], readout_text; color=:gold, fontsize=22, font=:bold, halign=:center)
    btn_refine = Button(header[1, 3]; label="Refine 512²")

    ax = Axis(
        gl[2, 1];
        title="Dimension History (last $(obs.state.history_length) updates)",
        xlabel="Update step",
        ylabel="Dimension D",
        limits=(nothing, (-0.1, 2.15)),
        backgroundcolor=:gray15,
        titlecolor=:white,
        xlabelcolor=:white,
        ylabelcolor=:white,
        xticklabelcolor=:white,
        yticklabelcolor=:white,
    )
    # Theoretical bounds D ∈ [0, 2] shaded band
    hspan!(ax, 0.0, 2.0; color=(:steelblue, 0.14))
    hlines!(ax, [1.0, 2.0]; color=(:gray70, 0.6), linestyle=:dash, linewidth=1.0)

    pts_obs = lift(obs.dim_step_history, obs.dim_history) do steps, vals
        [Point2f(Float32(s), Float32(v)) for (s, v) in zip(steps, vals) if isfinite(v)]
    end
    lines!(ax, pts_obs; color=:gold, linewidth=2.2)
    scatter!(ax, pts_obs; color=:darkorange, markersize=6)

    return (layout=gl, ax=ax, btn_refine=btn_refine)
end
