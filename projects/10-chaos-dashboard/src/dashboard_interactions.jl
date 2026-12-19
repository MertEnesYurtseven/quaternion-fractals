using Quaternionic: Quaternion
using GLMakie

"""
    handle_julia_click!(obs::DashboardObservables, qx::Float64, qy::Float64)

Interaction 1: Click on Julia Set -> place marker, compute orbit time series in Panel 4,
and compute orbit Lyapunov exponent in Panel 2.
"""
function handle_julia_click!(obs::DashboardObservables, qx::Float64, qy::Float64)
    q_sel = make_slice_quaternion(qx, qy, obs.slice_plane[])
    obs.selected_q[] = q_sel
    obs.selected_marker[] = Point2f[Point2f(Float32(qx), Float32(qy))]
    λ = compute_orbit_lyapunov(obs.c[], q_sel; n_iter=250, n_transient=60)
    obs.selected_lyap_text[] = isfinite(λ) ?
        "Selected q=($(round(qx;digits=2)),$(round(qy;digits=2))) -> λ = $(round(λ; digits=3))" :
        "Selected q=($(round(qx;digits=2)),$(round(qy;digits=2))) -> λ = $(λ < 0 ? "-∞" : "+∞")"
    v1, v2, v3, v4 = compute_orbit_timeseries(obs.c[], q_sel; n_steps=60)
    obs.orbit_re[] = v1; obs.orbit_i[] = v2; obs.orbit_j[] = v3; obs.orbit_k[] = v4
    @info "Dashboard interaction: Julia set clicked" qx qy λ
    return (q=q_sel, λ=λ)
end

"""
    handle_lyapunov_click!(obs::DashboardObservables, cx::Float64, cy::Float64; sliders=nothing, synchronous=true)

Interaction 2: Click on Lyapunov Map -> update `c` to `(cx, cy, c_j, c_k)` and refresh all panels.
"""
function handle_lyapunov_click!(obs::DashboardObservables, cx::Float64, cy::Float64; sliders=nothing, synchronous::Bool=true)
    old_c = obs.c[]
    new_c = Quaternion(clamp(cx, -2.0, 2.0), clamp(cy, -2.0, 2.0), old_c[3], old_c[4])
    obs.c[] = new_c
    if sliders !== nothing
        set_close_to!(sliders[1], new_c[1])
        set_close_to!(sliders[2], new_c[2])
    end
    async_recompute!(obs; synchronous=synchronous)
    @info "Dashboard interaction: Lyapunov map clicked" c=new_c
    return new_c
end

"""
    handle_julia_hover!(obs::DashboardObservables, qx::Float64, qy::Float64) -> String

Interaction 3: Hover over Julia Set -> update tooltip with quaternion value, escape count,
and inside/outside classification.
"""
function handle_julia_hover!(obs::DashboardObservables, qx::Float64, qy::Float64)::String
    q = make_slice_quaternion(qx, qy, obs.slice_plane[])
    esc = julia_escape_single(q, obs.c[], obs.max_iter[])
    status = esc < 0 ? "INSIDE" : "escaped @ iter $esc"
    txt = "q = ($(round(q[1];digits=3)), $(round(q[2];digits=3))i, $(round(q[3];digits=3))j, $(round(q[4];digits=3))k) | $status"
    obs.hover_text[] = txt
    return txt
end

"""
    handle_julia_zoom!(obs::DashboardObservables, new_xlim::Tuple{Float64,Float64}, new_ylim::Tuple{Float64,Float64}; synchronous=true)

Interaction 4: Zoom rectangle on Julia Set -> update bounds and refresh Julia set + Dimension readout.
"""
function handle_julia_zoom!(
    obs::DashboardObservables,
    new_xlim::Tuple{Float64,Float64},
    new_ylim::Tuple{Float64,Float64};
    synchronous::Bool=true
)
    obs.xlim[] = new_xlim
    obs.ylim[] = new_ylim
    async_recompute!(obs; synchronous=synchronous)
    @info "Dashboard interaction: Julia set zoomed" new_xlim new_ylim
    return (xlim=new_xlim, ylim=new_ylim)
end

"""
    handle_reset!(obs::DashboardObservables; sliders=nothing, synchronous=true)

Interaction 5: Double-click or Reset button -> restore default `c`, plane `:xy`, and `[-2, 2]^2` zoom.
"""
function handle_reset!(obs::DashboardObservables; sliders=nothing, synchronous::Bool=true)
    c0 = obs.default_c
    obs.c[] = c0
    obs.slice_plane[] = :xy
    obs.xlim[] = (-2.0, 2.0)
    obs.ylim[] = (-2.0, 2.0)
    if sliders !== nothing
        set_close_to!(sliders[1], c0[1])
        set_close_to!(sliders[2], c0[2])
        set_close_to!(sliders[3], c0[3])
        set_close_to!(sliders[4], c0[4])
    end
    async_recompute!(obs; synchronous=synchronous, force_lyap=true, force_bif=true)
    @info "Dashboard interaction: Reset to defaults" c=c0
    return c0
end

"""
    wire_dashboard_interactions!(fig::Figure, obs::DashboardObservables, panels, controls)

Attach mouse click, hover, zoom, and double-click callbacks connecting all 4 panels.
"""
function wire_dashboard_interactions!(fig::Figure, obs::DashboardObservables, panels, controls)
    ax_j = panels.julia.ax
    ax_l = panels.lyapunov.ax

    last_click_t = Ref(0.0)
    on(events(fig).mousebutton) do event
        if event.button == Mouse.left && event.action == Mouse.press
            t_now = time()
            is_dbl = (t_now - last_click_t[]) < 0.30
            last_click_t[] = t_now
            if is_dbl
                handle_reset!(obs; sliders=controls.sliders, synchronous=false)
                reset_limits!(ax_j)
                return
            end
            if is_mouseinside(ax_j.scene)
                mp = mouseposition(ax_j.scene)
                handle_julia_click!(obs, Float64(mp[1]), Float64(mp[2]))
            elseif is_mouseinside(ax_l.scene)
                mp = mouseposition(ax_l.scene)
                handle_lyapunov_click!(obs, Float64(mp[1]), Float64(mp[2]); sliders=controls.sliders, synchronous=false)
            end
        end
    end

    on(events(fig).mouseposition) do _
        if is_mouseinside(ax_j.scene)
            mp = mouseposition(ax_j.scene)
            handle_julia_hover!(obs, Float64(mp[1]), Float64(mp[2]))
        end
    end

    # Sync axis zoom/pan on Panel 1 to Julia bounds & dimension readout
    updating_zoom = Ref(false)
    on(ax_j.finallimits) do rect
        if !updating_zoom[]
            updating_zoom[] = true
            try
                xmin = Float64(rect.origin[1]); xmax = xmin + Float64(rect.widths[1])
                ymin = Float64(rect.origin[2]); ymax = ymin + Float64(rect.widths[2])
                if isfinite(xmin) && isfinite(xmax) && xmax > xmin && isfinite(ymin) && isfinite(ymax) && ymax > ymin
                    if abs(xmin - obs.xlim[][1]) > 1e-2 || abs(xmax - obs.xlim[][2]) > 1e-2 ||
                       abs(ymin - obs.ylim[][1]) > 1e-2 || abs(ymax - obs.ylim[][2]) > 1e-2
                        handle_julia_zoom!(obs, (xmin, xmax), (ymin, ymax); synchronous=false)
                    end
                end
            finally
                updating_zoom[] = false
            end
        end
    end

    # Refine high-res dimension button in Panel 3
    on(panels.dimension.btn_refine.clicks) do _
        refine_dimension_highres!(obs; res=512)
    end

    return nothing
end
