using Quaternionic: Quaternion
using GLMakie
using CUDA
using Dates

"""
    build_dashboard(state::DashboardState=DashboardState(); compute_initial::Bool=true, synchronous_sliders::Bool=false)

Construct the unified 2×2 Chaos Explorer Dashboard integrating:
- Panel 1 (top-left): Quaternion Julia Set (GPU/CPU)
- Panel 2 (top-right): Lyapunov Parameter Map
- Panel 3 (bottom-left): Box-Counting Dimension Readout & History
- Panel 4 (bottom-right): Bifurcation Diagram & Quaternion Orbit Time Series
- Bottom control bar: 4 `c` sliders, `max_iter` slider, slice plane dropdown, GPU toggle, Capture/Save/Reset buttons.

Returns `(fig, dash)` where `dash` exposes `(obs, state, panels, controls)`.
"""
function build_dashboard(
    state::DashboardState=DashboardState();
    compute_initial::Bool=true,
    synchronous_sliders::Bool=false
)
    obs = DashboardObservables(state)
    fig = Figure(size=(1520, 980), backgroundcolor=:gray10)

    # Top title & live status bar
    top_bar = fig[0, 1:2] = GridLayout()
    Label(top_bar[1, 1], "Quaternion Chaos Explorer Dashboard"; color=:white, fontsize=18, font=:bold, halign=:left)
    Label(top_bar[1, 2], obs.status_text; color=:lightskyblue, fontsize=13, halign=:right)

    # 2x2 Panel Grid
    gl_julia = fig[1, 1] = GridLayout()
    gl_lyap  = fig[1, 2] = GridLayout()
    gl_dim   = fig[2, 1] = GridLayout()
    gl_bif   = fig[2, 2] = GridLayout()
    p_julia = build_julia_panel(fig, gl_julia, obs)
    p_lyap  = build_lyapunov_panel(fig, gl_lyap, obs)
    p_dim   = build_dimension_panel(fig, gl_dim, obs)
    p_bif   = build_bifurcation_panel(fig, gl_bif, obs)
    panels = (julia=p_julia, lyapunov=p_lyap, dimension=p_dim, bifurcation=p_bif)

    # Bottom control bar
    ctrl = fig[3, 1:2] = GridLayout()
    sg = SliderGrid(
        ctrl[1, 1],
        (label="Re(c)",    range=-2.0:0.005:2.0, startvalue=state.c[1], format="{:.3f}"),
        (label="i(c)",     range=-2.0:0.005:2.0, startvalue=state.c[2], format="{:.3f}"),
        (label="j(c)",     range=-2.0:0.005:2.0, startvalue=state.c[3], format="{:.3f}"),
        (label="k(c)",     range=-2.0:0.005:2.0, startvalue=state.c[4], format="{:.3f}"),
        (label="max_iter", range=20:10:400,      startvalue=state.max_iter),
    )
    for lbl in sg.labels; lbl.color = :white; end
    for lbl in sg.valuelabels; lbl.color = :lightskyblue; end

    right_ctrl = ctrl[1, 2] = GridLayout()
    plane_opts = [(string(p), p) for p in (:xy, :xz, :xw, :yz, :yw, :zw)]
    Label(right_ctrl[1, 1], "Plane"; color=:white, halign=:right)
    menu_plane = Menu(right_ctrl[1, 2]; options=plane_opts, default=string(state.slice_plane))

    Label(right_ctrl[2, 1], "Use GPU"; color=:white, halign=:right)
    tog_gpu = Toggle(right_ctrl[2, 2]; active=obs.use_gpu[])

    btn_capture = Button(right_ctrl[3, 1]; label="Capture 4K")
    btn_save    = Button(right_ctrl[3, 2]; label="Save State")
    btn_reset   = Button(right_ctrl[4, 1:2]; label="Reset All")

    function update_c_from_sliders!()
        obs.c[] = Quaternion(
            Float64(sg.sliders[1].value[]),
            Float64(sg.sliders[2].value[]),
            Float64(sg.sliders[3].value[]),
            Float64(sg.sliders[4].value[]),
        )
        async_recompute!(obs; synchronous=synchronous_sliders)
    end

    for k in 1:4
        on(sg.sliders[k].value) do _
            update_c_from_sliders!()
        end
    end
    on(sg.sliders[5].value) do mi
        obs.max_iter[] = Int(mi)
        async_recompute!(obs; synchronous=synchronous_sliders)
    end
    on(menu_plane.selection) do sel
        if sel !== nothing
            obs.slice_plane[] = sel isa Symbol ? sel : Symbol(sel)
            async_recompute!(obs; synchronous=synchronous_sliders)
        end
    end
    on(tog_gpu.active) do active
        obs.use_gpu[] = Bool(active) && CUDA.functional()
        async_recompute!(obs; synchronous=synchronous_sliders, force_lyap=true)
    end
    on(btn_capture.clicks) do _
        ts = Dates.format(now(), "yyyymmdd_HHMMSS")
        path = joinpath(obs.state.capture_dir, "dashboard_4k_$(ts).png")
        export_dashboard_image(fig, path; px_per_unit=2.5)
        obs.status_text[] = "Exported $(basename(path))"
        @info "Dashboard 4K capture saved" path
    end
    on(btn_save.clicks) do _
        path = joinpath(obs.state.capture_dir, "dashboard_state.toml")
        save_state(obs.state, path)
        obs.status_text[] = "Saved state TOML"
        @info "Dashboard state saved" path
    end
    on(btn_reset.clicks) do _
        handle_reset!(obs; sliders=sg.sliders, synchronous=synchronous_sliders)
    end

    controls = (
        sliders=sg.sliders,
        menu_plane=menu_plane,
        tog_gpu=tog_gpu,
        btn_capture=btn_capture,
        btn_save=btn_save,
        btn_reset=btn_reset,
    )

    wire_dashboard_interactions!(fig, obs, panels, controls)

    rowsize!(fig.layout, 1, Relative(0.40))
    rowsize!(fig.layout, 2, Relative(0.38))
    rowsize!(fig.layout, 3, Relative(0.22))

    if compute_initial
        recompute_panels!(obs; force_lyap=true, force_bif=true)
    end

    dash = (obs=obs, state=state, panels=panels, controls=controls)
    return fig, dash
end
