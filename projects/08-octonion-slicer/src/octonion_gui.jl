using Octonions
using StaticArrays
using GLMakie
using CUDA
using Random

"""
    explore_octonions(c0::Octonion; width=384, height=384, max_iter=80, show_window=true)

Interactive GLMakie explorer for 8D octonion fractals with 2D slice plane dropdowns
(all 28 planes), 6 fixed-dimension sliders, power slider `p`, iteration scheme toggle,
and a "Random Explore" button. GPU-accelerated via CUDA when available.
"""
function explore_octonions(
    c0::Octonion;
    width::Int=384,
    height::Int=384,
    max_iter::Int=80,
    use_gpu::Bool=CUDA.functional(),
    show_window::Bool=true
)
    c_obs = Observable(c0)
    dim_x_obs = Observable(1)
    dim_y_obs = Observable(2)
    fixed_obs = Observable(SVector{8,Float64}(0, 0, 0, 0, 0, 0, 0, 0))
    power_obs = Observable(2)
    mixed_obs = Observable(false)

    grid_obs = lift(c_obs, dim_x_obs, dim_y_obs, fixed_obs, power_obs, mixed_obs) do c, dx, dy, fv, p, use_mixed
        if dx == dy
            dy = dx == 8 ? 1 : dx + 1
        end
        scheme = use_mixed ? :mixed_left : (p == 2 ? :standard : :power)
        raw = octonion_slice(c, width, height, (-2.0, 2.0), (-2.0, 2.0), dx, dy, fv, max_iter; scheme=scheme, power=p, use_gpu=use_gpu)
        denom = Float32(max(max_iter, 1))
        return Float32[v < 0 ? 0.0f0 : Float32(v) / denom for v in raw]
    end

    fig = Figure(size=(1160, 760), backgroundcolor=:gray10)
    header_text = lift(c_obs, dim_x_obs, dim_y_obs, power_obs, mixed_obs) do c, dx, dy, p, m
        sc = m ? "(o*c)*o + c" : "o^$p + c"
        return "8D Octonion Slicer | Plane ($(OCT_DIM_NAMES[dx]), $(OCT_DIM_NAMES[dy])) | $sc | c = ($(round(c.s;digits=2)), $(round(c.v1;digits=2)), $(round(c.v2;digits=2)), $(round(c.v3;digits=2)), $(round(c.v4;digits=2)), $(round(c.v5;digits=2)), $(round(c.v6;digits=2)), $(round(c.v7;digits=2)))"
    end
    Label(fig[0, 1:2], header_text; color=:white, fontsize=13, tellwidth=false)

    ax = Axis(fig[1, 1]; aspect=DataAspect(), backgroundcolor=:black,
        xlabel="Axis X", ylabel="Axis Y", xlabelcolor=:white, ylabelcolor=:white, xticklabelcolor=:white, yticklabelcolor=:white)
    xs = collect(range(-2.0, 2.0, length=width))
    ys = collect(range(-2.0, 2.0, length=height))
    hm = heatmap!(ax, xs, ys, grid_obs; colormap=:inferno, colorrange=(0.0f0, 1.0f0))
    Colorbar(fig[1, 2], hm; label="Normalized escape time", labelcolor=:white, ticklabelcolor=:white)

    ctrl = fig[2, 1:2] = GridLayout()
    dim_opts = [(OCT_DIM_NAMES[k], k) for k in 1:8]

    left_col = ctrl[1, 1] = GridLayout()
    Label(left_col[1, 1], "Dim X"; color=:white)
    menu_x = Menu(left_col[1, 2]; options=dim_opts, default=OCT_DIM_NAMES[1])
    Label(left_col[2, 1], "Dim Y"; color=:white)
    menu_y = Menu(left_col[2, 2]; options=dim_opts, default=OCT_DIM_NAMES[2])
    Label(left_col[3, 1], "Mixed (o*c)*o"; color=:white)
    tog_mixed = Toggle(left_col[3, 2]; active=false)
    btn_rand = Button(left_col[4, 1:2]; label="Random Explore")

    on(menu_x.selection) do sel
        if sel !== nothing
            v = Int(sel)
            if v != dim_y_obs[]
                dim_x_obs[] = v
            end
        end
    end
    on(menu_y.selection) do sel
        if sel !== nothing
            v = Int(sel)
            if v != dim_x_obs[]
                dim_y_obs[] = v
            end
        end
    end
    on(tog_mixed.active) do a; mixed_obs[] = a; end

    # Two SliderGrids for the 6 fixed octonion coordinates + power p
    sg1 = SliderGrid(
        ctrl[1, 2],
        (label="Fixed e2", range=-1.5:0.05:1.5, startvalue=0.0, format="{:.2f}"),
        (label="Fixed e3", range=-1.5:0.05:1.5, startvalue=0.0, format="{:.2f}"),
        (label="Fixed e4", range=-1.5:0.05:1.5, startvalue=0.0, format="{:.2f}"),
        (label="Power p",  range=2:1:6,         startvalue=2),
    )
    sg2 = SliderGrid(
        ctrl[1, 3],
        (label="Fixed e5", range=-1.5:0.05:1.5, startvalue=0.0, format="{:.2f}"),
        (label="Fixed e6", range=-1.5:0.05:1.5, startvalue=0.0, format="{:.2f}"),
        (label="Fixed e7", range=-1.5:0.05:1.5, startvalue=0.0, format="{:.2f}"),
    )

    function update_fixed!()
        fixed_obs[] = SVector{8,Float64}(
            0.0, 0.0,
            Float64(sg1.sliders[1].value[]),
            Float64(sg1.sliders[2].value[]),
            Float64(sg1.sliders[3].value[]),
            Float64(sg2.sliders[1].value[]),
            Float64(sg2.sliders[2].value[]),
            Float64(sg2.sliders[3].value[]),
        )
    end
    for sl in (sg1.sliders[1], sg1.sliders[2], sg1.sliders[3], sg2.sliders[1], sg2.sliders[2], sg2.sliders[3])
        on(sl.value) do _; update_fixed!(); end
    end
    on(sg1.sliders[4].value) do p; power_obs[] = Int(p); end

    rng = MersenneTwister(2026)
    on(btn_rand.clicks) do _
        c_obs[] = Octonion((-0.4 + 0.5 * randn(rng)), (0.35 .* randn(rng, 7))...)
        planes = all_28_planes()
        px, py = rand(rng, planes)
        dim_x_obs[] = px
        dim_y_obs[] = py
    end

    if show_window
        display(fig)
    end

    return fig, (c=c_obs, dim_x=dim_x_obs, dim_y=dim_y_obs, fixed=fixed_obs, power=power_obs, mixed=mixed_obs, grid=grid_obs)
end
