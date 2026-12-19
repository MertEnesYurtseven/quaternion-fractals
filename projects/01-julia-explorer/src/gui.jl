using Quaternionic: Quaternion
using GLMakie
using Dates
using CUDA

"""
    escape_to_color_values(grid::Matrix{Int}, max_iter::Int) -> Matrix{Float32}

Convert raw escape-time counts (`-1` for unescaped interior, `1..max_iter` for escaped)
into normalized `[0, 1]` float values for heatmap display, with interior mapped to `0.0f0`.
Handles degenerate cases where all pixels escape immediately or none escape.
"""
function escape_to_color_values(grid::Matrix{Int}, max_iter::Int)::Matrix{Float32}
    out = Matrix{Float32}(undef, size(grid))
    denom = Float32(max(max_iter, 1))
    @inbounds for i in eachindex(grid)
        v = grid[i]
        out[i] = v < 0 ? 0.0f0 : Float32(v) / denom
    end
    return out
end

"""
    save_julia_figure(fig::Figure; dir::AbstractString="output") -> String

Save the current GLMakie figure to `dir/julia_<timestamp>.png` and return the saved path.
"""
function save_julia_figure(fig::Figure; dir::AbstractString=joinpath(@__DIR__, "..", "output"))::String
    mkpath(dir)
    ts = Dates.format(now(), "yyyymmdd_HHMMSS")
    path = joinpath(dir, "julia_$(ts).png")
    save(path, fig)
    return path
end

"""
    explore(c0::Quaternion; width=512, height=512, max_iter=100, use_gpu=CUDA.functional(), show_window=true)

Launch an interactive GLMakie 2D slice explorer for 4D quaternion Julia sets.
Provides sliders for all 4 components of `c`, a slice plane dropdown, keyboard shortcuts
(arrow keys nudge `c`, space resets, `s` saves PNG), zoom/pan re-rendering, and GPU acceleration.
Returns `(fig, state)` where `state` holds the observables for programmatic testing.
"""
function explore(
    c0::Quaternion;
    width::Int=512,
    height::Int=512,
    max_iter::Int=100,
    use_gpu::Bool=CUDA.functional(),
    show_window::Bool=true
)
    fig = Figure(size=(1000, 760), backgroundcolor=:gray10)

    plane_options = [:xy, :xz, :xw, :yz, :yw, :zw]
    plane_obs = Observable(:xy)
    xlim_obs = Observable((-2.0, 2.0))
    ylim_obs = Observable((-2.0, 2.0))
    res_obs = Observable((width, height))
    use_gpu_obs = Observable(use_gpu && CUDA.functional())

    c_re_obs = Observable(Float64(c0[1]))
    c_i_obs  = Observable(Float64(c0[2]))
    c_j_obs  = Observable(Float64(c0[3]))
    c_k_obs  = Observable(Float64(c0[4]))

    c_obs = lift(c_re_obs, c_i_obs, c_j_obs, c_k_obs) do a, b, c, d
        Quaternion(a, b, c, d)
    end

    xs_obs = lift(xlim_obs, res_obs) do xr, wh
        collect(range(xr[1], xr[2], length=wh[1]))
    end
    ys_obs = lift(ylim_obs, res_obs) do yr, wh
        collect(range(yr[1], yr[2], length=wh[2]))
    end

    grid_obs = lift(plane_obs, c_obs, xlim_obs, ylim_obs, res_obs, use_gpu_obs) do pl, c, xr, yr, wh, gpu
        raw = generate_slice(pl, c, wh[1], wh[2], xr, yr, max_iter; use_gpu=gpu)
        escape_to_color_values(raw, max_iter)
    end

    ax = Axis(
        fig[1, 1];
        title="Quaternion Julia Set Explorer",
        xlabel="Axis 1",
        ylabel="Axis 2",
        aspect=DataAspect(),
        backgroundcolor=:black,
        titlecolor=:white,
        xlabelcolor=:white,
        ylabelcolor=:white,
        xticklabelcolor=:white,
        yticklabelcolor=:white,
    )

    hm = heatmap!(ax, xs_obs, ys_obs, grid_obs; colormap=:inferno, colorrange=(0.0f0, 1.0f0))
    Colorbar(fig[1, 2], hm; label="Normalized escape time", labelcolor=:white, ticklabelcolor=:white)

    overlay_text = lift(c_obs, plane_obs, use_gpu_obs) do c, pl, gpu
        mode = gpu ? "GPU (CUDA)" : "CPU"
        return "c = $(round(c[1]; digits=3)) + $(round(c[2]; digits=3))i + $(round(c[3]; digits=3))j + $(round(c[4]; digits=3))k  |  plane = :$pl  |  $mode"
    end
    Label(fig[0, 1:2], overlay_text; color=:white, fontsize=16, tellwidth=false)

    controls = fig[2, 1:2] = GridLayout()
    sg = SliderGrid(
        controls[1, 1],
        (label="Re(c)", range=-2.0:0.005:2.0, startvalue=Float64(c0[1]), format="{:.3f}"),
        (label="i(c)",  range=-2.0:0.005:2.0, startvalue=Float64(c0[2]), format="{:.3f}"),
        (label="j(c)",  range=-2.0:0.005:2.0, startvalue=Float64(c0[3]), format="{:.3f}"),
        (label="k(c)",  range=-2.0:0.005:2.0, startvalue=Float64(c0[4]), format="{:.3f}"),
    )

    on(sg.sliders[1].value) do v; c_re_obs[] = v; end
    on(sg.sliders[2].value) do v; c_i_obs[]  = v; end
    on(sg.sliders[3].value) do v; c_j_obs[]  = v; end
    on(sg.sliders[4].value) do v; c_k_obs[]  = v; end

    side_ctrl = controls[1, 2] = GridLayout()
    Label(side_ctrl[1, 1], "Slice Plane"; color=:white, halign=:left)
    menu = Menu(side_ctrl[2, 1]; options=[(string(p), p) for p in plane_options], default="xy")
    on(menu.selection) do sel
        if sel !== nothing
            plane_obs[] = sel isa Symbol ? sel : Symbol(sel)
        end
    end

    btn_reset = Button(side_ctrl[3, 1]; label="Reset (Space)")
    btn_save  = Button(side_ctrl[4, 1]; label="Save PNG (S)")

    function reset_all!()
        set_close_to!(sg.sliders[1], Float64(c0[1]))
        set_close_to!(sg.sliders[2], Float64(c0[2]))
        set_close_to!(sg.sliders[3], Float64(c0[3]))
        set_close_to!(sg.sliders[4], Float64(c0[4]))
        plane_obs[] = :xy
        xlim_obs[] = (-2.0, 2.0)
        ylim_obs[] = (-2.0, 2.0)
        reset_limits!(ax)
    end

    on(btn_reset.clicks) do _; reset_all!(); end
    on(btn_save.clicks) do _
        path = save_julia_figure(fig)
        @info "Saved Julia set snapshot" path
    end

    # Keyboard shortcuts: arrows nudge c_re / c_i, space resets, S saves
    on(events(fig).keyboardbutton) do event
        if event.action == Keyboard.press || event.action == Keyboard.repeat
            step = 0.02
            if event.key == Keyboard.left
                set_close_to!(sg.sliders[1], clamp(c_re_obs[] - step, -2.0, 2.0))
            elseif event.key == Keyboard.right
                set_close_to!(sg.sliders[1], clamp(c_re_obs[] + step, -2.0, 2.0))
            elseif event.key == Keyboard.down
                set_close_to!(sg.sliders[2], clamp(c_i_obs[] - step, -2.0, 2.0))
            elseif event.key == Keyboard.up
                set_close_to!(sg.sliders[2], clamp(c_i_obs[] + step, -2.0, 2.0))
            elseif event.key == Keyboard.space
                reset_all!()
            elseif event.key == Keyboard.s
                path = save_julia_figure(fig)
                @info "Saved Julia set snapshot" path
            end
        end
    end

    # Re-render on window resize (clamped for interactive performance)
    on(events(fig).window_area) do area
        w = clamp(round(Int, area.widths[1] * 0.65), 128, 1024)
        h = clamp(round(Int, area.widths[2] * 0.65), 128, 1024)
        if abs(w - res_obs[][1]) > 32 || abs(h - res_obs[][2]) > 32
            res_obs[] = (w, h)
        end
    end

    # Sync zoom/pan from Makie Axis interaction back to fractal bounds
    updating_limits = Ref(false)
    on(ax.finallimits) do rect
        if !updating_limits[]
            updating_limits[] = true
            try
                xmin = Float64(rect.origin[1])
                xmax = Float64(rect.origin[1] + rect.widths[1])
                ymin = Float64(rect.origin[2])
                ymax = Float64(rect.origin[2] + rect.widths[2])
                if isfinite(xmin) && isfinite(xmax) && xmax > xmin && isfinite(ymin) && isfinite(ymax) && ymax > ymin
                    if abs(xmin - xlim_obs[][1]) > 1e-3 || abs(xmax - xlim_obs[][2]) > 1e-3 ||
                       abs(ymin - ylim_obs[][1]) > 1e-3 || abs(ymax - ylim_obs[][2]) > 1e-3
                        xlim_obs[] = (xmin, xmax)
                        ylim_obs[] = (ymin, ymax)
                    end
                end
            finally
                updating_limits[] = false
            end
        end
    end

    if show_window
        display(fig)
    end

    state = (
        c=c_obs,
        c_re=c_re_obs,
        c_i=c_i_obs,
        c_j=c_j_obs,
        c_k=c_k_obs,
        plane=plane_obs,
        xlim=xlim_obs,
        ylim=ylim_obs,
        res=res_obs,
        use_gpu=use_gpu_obs,
        grid=grid_obs,
        sliders=sg.sliders,
        menu=menu,
        ax=ax,
    )
    return fig, state
end
