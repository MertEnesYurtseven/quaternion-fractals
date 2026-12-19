using Quaternionic: Quaternion
using CUDA

"""
    recompute_panels!(obs::DashboardObservables; force_lyap::Bool=false, force_bif::Bool=false, token::Int=0)

Priority-ordered recomputation pipeline across all 4 dashboard panels:
1. Priority 1: Julia Set slice (GPU-accelerated, pre-allocated buffer)
2. Priority 2: Lyapunov map (when `c_j/c_k` changed or `force_lyap=true`) + selected orbit λ
3. Priority 3: Box-counting dimension readout & scrolling history
4. Priority 4: Bifurcation diagram (when `c` imaginary parts shift substantially or `force_bif=true`) + orbit time series

Checks `obs.cancel_token[]` between stages so rapid slider drags cancel stale work cleanly.
"""
function recompute_panels!(
    obs::DashboardObservables;
    force_lyap::Bool=false,
    force_bif::Bool=false,
    token::Int=obs.cancel_token[]
)
    st = obs.state
    c = obs.c[]
    mi = obs.max_iter[]
    pl = obs.slice_plane[]
    xl = obs.xlim[]
    yl = obs.ylim[]
    gpu = obs.use_gpu[] && CUDA.functional()

    # Keep DashboardState struct synchronized
    st.c = c
    st.max_iter = mi
    st.slice_plane = pl
    st.xlim = xl
    st.ylim = yl
    st.use_gpu = gpu

    obs.status_text[] = "Computing Julia set..."

    # Priority 1: Julia Set
    gs = st.grid_size
    if size(obs.julia_raw) != (gs, gs)
        obs.julia_raw = zeros(Int32, gs, gs)
    end
    img_buf = Matrix{Float32}(undef, gs, gs)
    compute_julia_into!(obs.julia_raw, img_buf, c, xl, yl, pl, mi; use_gpu=gpu)
    token != obs.cancel_token[] && return false
    obs.julia_xs[] = collect(range(xl[1], xl[2], length=gs))
    obs.julia_ys[] = collect(range(yl[1], yl[2], length=gs))
    obs.julia_img[] = img_buf

    # Priority 2: Lyapunov Map (recompute full parameter map only when needed) + orbit λ
    token != obs.cancel_token[] && return false
    if force_lyap
        obs.status_text[] = "Computing Lyapunov map..."
        obs.lyap_grid[] = compute_lyapunov_param_map(obs.lyap_xs[], obs.lyap_ys[]; cj=c[3], ck=c[4], use_gpu=gpu)
    end
    λ_orb = compute_orbit_lyapunov(c, obs.selected_q[]; n_iter=200, n_transient=60)
    obs.selected_lyap_text[] = isfinite(λ_orb) ?
        "Selected orbit λ(q0) = $(round(λ_orb; digits=3))" :
        "Selected orbit λ(q0) = $(λ_orb < 0 ? "-∞ (superstable)" : "+∞ (escaping)")"

    # Priority 3: Dimension readout & scrolling history
    token != obs.cancel_token[] && return false
    obs.status_text[] = "Computing dimension..."
    d_val, d_unc = fast_boxcount_dim(obs.julia_raw)
    obs.dim_value[] = d_val
    obs.dim_uncertainty[] = d_unc
    hist = obs.dim_history[]
    steps = obs.dim_step_history[]
    next_step = isempty(steps) ? 1.0 : steps[end] + 1.0
    push!(hist, d_val)
    push!(steps, next_step)
    if length(hist) > st.history_length
        popfirst!(hist)
        popfirst!(steps)
    end
    notify(obs.dim_history)
    notify(obs.dim_step_history)

    # Priority 4: Bifurcation diagram (if c_imag changed substantially) + orbit time series
    token != obs.cancel_token[] && return false
    cur_imag = (c[2], c[3], c[4])
    last_imag = obs.bif_last_imag
    imag_changed = any(isnan, last_imag) ||
                   abs(cur_imag[1] - last_imag[1]) > 0.08 ||
                   abs(cur_imag[2] - last_imag[2]) > 0.08 ||
                   abs(cur_imag[3] - last_imag[3]) > 0.08
    if force_bif || imag_changed
        # Use real-axis bifurcation cascade (c_j, c_k from current c) so the full period-doubling structure is visible
        bx, by = compute_bifurcation_diagram(range(-2.0, 0.35, length=320); c_imag=(0.0, c[3], c[4]), n_transient=250, n_plot=60)
        token != obs.cancel_token[] && return false
        obs.bif_x[] = bx
        obs.bif_y[] = by
        obs.bif_last_imag = cur_imag
    end

    v1, v2, v3, v4 = compute_orbit_timeseries(c, obs.selected_q[]; n_steps=60)
    obs.orbit_re[] = v1
    obs.orbit_i[]  = v2
    obs.orbit_j[]  = v3
    obs.orbit_k[]  = v4

    obs.status_text[] = "Ready (D=$(isnan(d_val) ? "N/A" : round(d_val; digits=3)))"
    return true
end

"""
    async_recompute!(obs::DashboardObservables; synchronous::Bool=false, force_lyap::Bool=false, force_bif::Bool=false, throttle_s::Float64=0.02)

Trigger a priority-ordered recomputation with in-flight cancellation and throttling.
When `synchronous=true`, runs inline (deterministic for automated testing).
"""
function async_recompute!(
    obs::DashboardObservables;
    synchronous::Bool=false,
    force_lyap::Bool=false,
    force_bif::Bool=false,
    throttle_s::Float64=0.02
)
    tok = Threads.atomic_add!(obs.cancel_token, 1) + 1
    if synchronous
        return recompute_panels!(obs; force_lyap=force_lyap, force_bif=force_bif, token=tok)
    end
    now_t = time()
    obs.last_trigger_time = now_t
    @async begin
        if throttle_s > 0.0
            sleep(throttle_s)
        end
        if tok == obs.cancel_token[]
            recompute_panels!(obs; force_lyap=force_lyap, force_bif=force_bif, token=tok)
        end
    end
    return tok
end

"""
    refine_dimension_highres!(obs::DashboardObservables; res::Int=512) -> Float64

Recompute the Julia set at higher resolution (`res × res`) to refine the box-counting
dimension estimate and lower its uncertainty.
"""
function refine_dimension_highres!(obs::DashboardObservables; res::Int=512)::Float64
    obs.status_text[] = "Refining dimension at $(res)×$(res)..."
    raw_hi = zeros(Int32, res, res)
    img_hi = zeros(Float32, res, res)
    compute_julia_into!(raw_hi, img_hi, obs.c[], obs.xlim[], obs.ylim[], obs.slice_plane[], obs.max_iter[]; use_gpu=obs.use_gpu[])
    d_val, d_unc = fast_boxcount_dim(raw_hi)
    obs.dim_value[] = d_val
    obs.dim_uncertainty[] = d_unc
    obs.status_text[] = "Refined ($(res)²): D=$(isnan(d_val) ? "N/A" : round(d_val; digits=3))"
    return d_val
end
