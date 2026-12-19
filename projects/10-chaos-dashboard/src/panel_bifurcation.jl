using Quaternionic: Quaternion
using DynamicalSystems
using StaticArrays
using GLMakie

"""
    compute_bifurcation_diagram(r_values; c_imag=(0.0, 0.0, 0.0), n_transient=300, n_plot=60) -> Tuple{Vector{Float64}, Vector{Float64}}

Sweep `Re(c)` across `r_values` (with fixed imaginary components `c_imag`) for the
quaternion quadratic map `q -> q^2 + c`, discarding `n_transient` steps and collecting the
real component of the next `n_plot` bounded iterates.
"""
function compute_bifurcation_diagram(
    r_values::AbstractVector{<:Real}=range(-2.0, 0.35, length=320);
    c_imag::Tuple{Float64,Float64,Float64}=(0.0, 0.0, 0.0),
    n_transient::Int=300,
    n_plot::Int=60
)::Tuple{Vector{Float64},Vector{Float64}}
    xs = Float64[]
    ys = Float64[]
    sizehint!(xs, length(r_values) * n_plot)
    sizehint!(ys, length(r_values) * n_plot)
    cb, cc, cd = c_imag

    for r in r_values
        ca = Float64(r)
        qa, qb, qc, qd = 0.0, 0.0, 0.0, 0.0
        escaped = false
        for _ in 1:n_transient
            a2 = qa*qa; b2 = qb*qb; c2 = qc*qc; d2 = qd*qd
            if a2 + b2 + c2 + d2 > 16.0
                escaped = true; break
            end
            two_a = 2.0 * qa
            qa, qb, qc, qd = a2 - b2 - c2 - d2 + ca, two_a*qb + cb, two_a*qc + cc, two_a*qd + cd
        end
        escaped && continue
        for _ in 1:n_plot
            a2 = qa*qa; b2 = qb*qb; c2 = qc*qc; d2 = qd*qd
            if a2 + b2 + c2 + d2 > 16.0
                break
            end
            two_a = 2.0 * qa
            qa, qb, qc, qd = a2 - b2 - c2 - d2 + ca, two_a*qb + cb, two_a*qc + cc, two_a*qd + cd
            push!(xs, ca)
            push!(ys, qa)
        end
    end
    return xs, ys
end

"""
    compute_orbit_timeseries(c::Quaternion, q0::Quaternion; n_steps=60) -> NTuple{4,Vector{Float64}}

Compute the 4-component quaternion orbit time series `(Re, i, j, k)` using `DynamicalSystems`.
Clamps escaped values for clean plotting.
"""
function compute_orbit_timeseries(c::Quaternion, q0::Quaternion; n_steps::Int=60)
    rule(u::SVector{4,Float64}, p::SVector{4,Float64}, n) = begin
        a, b, cc, d = u[1], u[2], u[3], u[4]
        if a*a + b*b + cc*cc + d*d > 25.0
            return u
        end
        two_a = 2.0 * a
        SVector{4,Float64}(a*a - b*b - cc*cc - d*d + p[1], two_a*b + p[2], two_a*cc + p[3], two_a*d + p[4])
    end
    u0 = SVector{4,Float64}(q0[1], q0[2], q0[3], q0[4])
    p  = SVector{4,Float64}(c[1], c[2], c[3], c[4])
    ds = DeterministicIteratedMap(rule, u0, p)
    tr, _ = trajectory(ds, n_steps - 1)
    v1 = Float64[clamp(u[1], -4.0, 4.0) for u in tr]
    v2 = Float64[clamp(u[2], -4.0, 4.0) for u in tr]
    v3 = Float64[clamp(u[3], -4.0, 4.0) for u in tr]
    v4 = Float64[clamp(u[4], -4.0, 4.0) for u in tr]
    return v1, v2, v3, v4
end

"""
    build_bifurcation_panel(fig, position, obs::DashboardObservables) -> NamedTuple

Build Panel 4: Bifurcation diagram along `Re(c)` with a live vertical cursor tracking
current `Re(c)`, stacked above a 4-component quaternion orbit time series for the clicked `q0`.
"""
function build_bifurcation_panel(fig::Figure, position, obs::DashboardObservables)
    gl = position isa GridLayout ? position : GridLayout(position)

    ax_bif = Axis(
        gl[1, 1];
        title="4. Bifurcation Diagram (Re(q_n) vs Re(c))",
        xlabel="Re(c)",
        ylabel="Re(q_n)",
        limits=((-2.05, 0.4), (-2.1, 2.1)),
        backgroundcolor=:gray15,
        titlecolor=:white,
        xlabelcolor=:white,
        ylabelcolor=:white,
        xticklabelcolor=:white,
        yticklabelcolor=:white,
    )
    bif_pts = lift(obs.bif_x, obs.bif_y) do xs, ys
        [Point2f(Float32(x), Float32(y)) for (x, y) in zip(xs, ys)]
    end
    scatter!(ax_bif, bif_pts; color=(:deepskyblue, 0.5), markersize=2.0)
    cursor_x = lift(obs.c) do c; Float64[c[1]]; end
    vlines!(ax_bif, cursor_x; color=:crimson, linewidth=2.0)

    ax_orb = Axis(
        gl[2, 1];
        title="Selected Orbit Components (Re, i, j, k)",
        xlabel="Iteration n",
        ylabel="Value",
        backgroundcolor=:gray15,
        titlecolor=:white,
        xlabelcolor=:white,
        ylabelcolor=:white,
        xticklabelcolor=:white,
        yticklabelcolor=:white,
    )
    steps = collect(1:60)
    lines!(ax_orb, steps, obs.orbit_re; color=:crimson, linewidth=1.8, label="Re")
    lines!(ax_orb, steps, obs.orbit_i;  color=:limegreen, linewidth=1.5, label="i")
    lines!(ax_orb, steps, obs.orbit_j;  color=:dodgerblue, linewidth=1.5, label="j")
    lines!(ax_orb, steps, obs.orbit_k;  color=:gold, linewidth=1.5, label="k")
    axislegend(ax_orb; position=:rt, labelsize=9, orientation=:horizontal, nbanks=1)

    rowsize!(gl, 1, Relative(0.62))
    rowsize!(gl, 2, Relative(0.38))
    return (layout=gl, ax_bif=ax_bif, ax_orb=ax_orb)
end
