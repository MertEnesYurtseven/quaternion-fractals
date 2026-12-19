using Quaternionic: Quaternion
using GLMakie
using CUDA
using TOML
using Dates

"""
    DashboardState

Serializable state for the unified Chaos Explorer Dashboard.
"""
Base.@kwdef mutable struct DashboardState
    c::Quaternion{Float64} = Quaternion(-0.8, 0.156, 0.0, 0.0)
    grid_size::Int = 256
    max_iter::Int = 100
    slice_plane::Symbol = :xy
    xlim::Tuple{Float64,Float64} = (-2.0, 2.0)
    ylim::Tuple{Float64,Float64} = (-2.0, 2.0)
    use_gpu::Bool = CUDA.functional()
    capture_dir::String = joinpath(@__DIR__, "..", "output")
    history_length::Int = 100
end

"""
    save_state(state::DashboardState, path::AbstractString) -> String

Serialize `DashboardState` to a TOML file on disk.
"""
function save_state(state::DashboardState, path::AbstractString)::String
    mkpath(dirname(abspath(path)))
    data = Dict{String,Any}(
        "c" => Float64[state.c[1], state.c[2], state.c[3], state.c[4]],
        "grid_size" => state.grid_size,
        "max_iter" => state.max_iter,
        "slice_plane" => String(state.slice_plane),
        "xlim" => Float64[state.xlim[1], state.xlim[2]],
        "ylim" => Float64[state.ylim[1], state.ylim[2]],
        "use_gpu" => state.use_gpu,
        "capture_dir" => state.capture_dir,
        "history_length" => state.history_length,
    )
    open(path, "w") do io
        TOML.print(io, data)
    end
    return String(path)
end

"""
    load_state(path::AbstractString) -> DashboardState

Deserialize `DashboardState` from a TOML file saved with `save_state`.
"""
function load_state(path::AbstractString)::DashboardState
    d = TOML.parsefile(path)
    cv = d["c"]
    xl = d["xlim"]
    yl = d["ylim"]
    return DashboardState(
        c = Quaternion(Float64(cv[1]), Float64(cv[2]), Float64(cv[3]), Float64(cv[4])),
        grid_size = Int(d["grid_size"]),
        max_iter = Int(d["max_iter"]),
        slice_plane = Symbol(d["slice_plane"]),
        xlim = (Float64(xl[1]), Float64(xl[2])),
        ylim = (Float64(yl[1]), Float64(yl[2])),
        use_gpu = Bool(d["use_gpu"]) && CUDA.functional(),
        capture_dir = String(d["capture_dir"]),
        history_length = Int(d["history_length"]),
    )
end

"""
    export_dashboard_image(fig::Figure, path::AbstractString; px_per_unit::Real=2.0) -> String

Export the dashboard figure to a high-resolution PNG (default `px_per_unit=2.0` yields ~4K
for a 1920×1080 layout, or configurable).
"""
function export_dashboard_image(fig::Figure, path::AbstractString; px_per_unit::Real=2.0)::String
    mkpath(dirname(abspath(path)))
    save(path, fig; px_per_unit=px_per_unit)
    return String(path)
end

"""
    DashboardObservables

Reactive `Observable` bundle synchronized across all 4 dashboard panels and bottom controls.
"""
mutable struct DashboardObservables
    state::DashboardState
    default_c::Quaternion{Float64}
    c::Observable{Quaternion{Float64}}
    max_iter::Observable{Int}
    slice_plane::Observable{Symbol}
    xlim::Observable{Tuple{Float64,Float64}}
    ylim::Observable{Tuple{Float64,Float64}}
    use_gpu::Observable{Bool}
    julia_raw::Matrix{Int32}
    julia_img::Observable{Matrix{Float32}}
    julia_xs::Observable{Vector{Float64}}
    julia_ys::Observable{Vector{Float64}}
    hover_text::Observable{String}
    selected_q::Observable{Quaternion{Float64}}
    selected_marker::Observable{Vector{Point2f}}
    lyap_grid::Observable{Matrix{Float64}}
    lyap_xs::Observable{Vector{Float64}}
    lyap_ys::Observable{Vector{Float64}}
    selected_lyap_text::Observable{String}
    dim_value::Observable{Float64}
    dim_uncertainty::Observable{Float64}
    dim_history::Observable{Vector{Float64}}
    dim_step_history::Observable{Vector{Float64}}
    status_text::Observable{String}
    orbit_re::Observable{Vector{Float64}}
    orbit_i::Observable{Vector{Float64}}
    orbit_j::Observable{Vector{Float64}}
    orbit_k::Observable{Vector{Float64}}
    bif_x::Observable{Vector{Float64}}
    bif_y::Observable{Vector{Float64}}
    bif_last_imag::Tuple{Float64,Float64,Float64}
    cancel_token::Threads.Atomic{Int}
    last_trigger_time::Float64
end

function DashboardObservables(state::DashboardState)
    gs = state.grid_size
    xs = collect(range(state.xlim[1], state.xlim[2], length=gs))
    ys = collect(range(state.ylim[1], state.ylim[2], length=gs))
    lyap_gs = 160
    lxs = collect(range(-2.0, 0.6, length=lyap_gs))
    lys = collect(range(-1.3, 1.3, length=lyap_gs))
    return DashboardObservables(
        state,
        state.c,
        Observable(state.c),
        Observable(state.max_iter),
        Observable(state.slice_plane),
        Observable(state.xlim),
        Observable(state.ylim),
        Observable(state.use_gpu && CUDA.functional()),
        zeros(Int32, gs, gs),
        Observable(zeros(Float32, gs, gs)),
        Observable(xs),
        Observable(ys),
        Observable("Hover over Julia set to inspect pixel"),
        Observable(Quaternion(0.0, 0.0, 0.0, 0.0)),
        Observable(Point2f[Point2f(0.0, 0.0)]),
        Observable(zeros(Float64, lyap_gs, lyap_gs)),
        Observable(lxs),
        Observable(lys),
        Observable("Orbit λ: click Julia set"),
        Observable(NaN),
        Observable(1.0 / sqrt(Float64(gs))),
        Observable(Float64[]),
        Observable(Float64[]),
        Observable("Ready"),
        Observable(zeros(Float64, 60)),
        Observable(zeros(Float64, 60)),
        Observable(zeros(Float64, 60)),
        Observable(zeros(Float64, 60)),
        Observable(Float64[]),
        Observable(Float64[]),
        (NaN, NaN, NaN),
        Threads.Atomic{Int}(0),
        0.0,
    )
end
