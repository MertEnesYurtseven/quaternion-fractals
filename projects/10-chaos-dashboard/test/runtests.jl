using Test
using Quaternionic
using Quaternionic: Quaternion
using DynamicalSystems, ChaosTools, FractalDimensions, GLMakie, CUDA, KernelAbstractions, StaticArrays

include(joinpath(@__DIR__, "..", "src", "dashboard_state.jl"))
include(joinpath(@__DIR__, "..", "src", "panel_julia.jl"))
include(joinpath(@__DIR__, "..", "src", "panel_lyapunov.jl"))
include(joinpath(@__DIR__, "..", "src", "panel_dimension.jl"))
include(joinpath(@__DIR__, "..", "src", "panel_bifurcation.jl"))
include(joinpath(@__DIR__, "..", "src", "compute_pipeline.jl"))
include(joinpath(@__DIR__, "..", "src", "dashboard_interactions.jl"))
include(joinpath(@__DIR__, "..", "src", "dashboard_layout.jl"))
include(joinpath(@__DIR__, "..", "src", "dashboard_profile.jl"))

@testset "Project 10 — Chaos Explorer Dashboard" begin
    @testset "All 4 panels render cleanly with default state" begin
        st = DashboardState(grid_size=128, max_iter=80)
        fig, dash = build_dashboard(st; compute_initial=true, synchronous_sliders=true)
        obs = dash.obs

        @test size(obs.julia_img[]) == (128, 128)
        @test any(>(0.0f0), obs.julia_img[])
        @test size(obs.lyap_grid[]) == (160, 160)
        @test !any(isnan, obs.lyap_grid[])
        @test isfinite(obs.dim_value[]) && 0.0 <= obs.dim_value[] <= 2.0
        @test length(obs.dim_history[]) == 1
        @test !isempty(obs.bif_x[]) && length(obs.bif_x[]) == length(obs.bif_y[])
        @test length(obs.orbit_re[]) == 60
    end

    @testset "Slider drags update all panels & 100-drag memory stability" begin
        st = DashboardState(grid_size=128, max_iter=60)
        fig, dash = build_dashboard(st; compute_initial=true, synchronous_sliders=true)
        obs = dash.obs

        initial_dim = obs.dim_value[]
        set_close_to!(dash.controls.sliders[1], 0.0)
        set_close_to!(dash.controls.sliders[2], 0.0)
        @test isapprox(obs.c[][1], 0.0; atol=0.01)
        @test obs.dim_value[] != initial_dim
        @test length(obs.dim_history[]) >= 3

        # 100 slider drags stress test (memory stability + history length cap)
        mem_before = CUDA.functional() ? CUDA.used_memory() : 0
        for k in 1:100
            val = -1.2 + 0.01 * k
            set_close_to!(dash.controls.sliders[1], val)
        end
        @test length(obs.dim_history[]) <= st.history_length
        if CUDA.functional()
            CUDA.reclaim()
            mem_after = CUDA.used_memory()
            @test mem_after - mem_before < 64 * 1024 * 1024
        end
    end

    @testset "Cross-panel click, hover, zoom, refine, and reset interactions" begin
        st = DashboardState(grid_size=128, max_iter=80)
        fig, dash = build_dashboard(st; compute_initial=true, synchronous_sliders=true)
        obs = dash.obs

        # 1. Click Julia set -> updates selected_q, orbit series, orbit λ
        res_j = handle_julia_click!(obs, 0.25, -0.35)
        @test res_j.q == Quaternion(0.25, -0.35, 0.0, 0.0)
        @test occursin("Selected", obs.selected_lyap_text[])

        # 2. Click Lyapunov map -> updates c across all panels
        c_new = handle_lyapunov_click!(obs, -0.4, 0.6; sliders=dash.controls.sliders, synchronous=true)
        @test isapprox(obs.c[][1], -0.4; atol=0.01)
        @test isapprox(obs.c[][2], 0.6; atol=0.01)

        # 3. Hover over Julia set -> tooltip updates
        tip = handle_julia_hover!(obs, 0.0, 0.0)
        @test occursin("q =", tip)

        # 4. Zoom rectangle on Julia set -> updates xlim/ylim & dimension
        handle_julia_zoom!(obs, (-1.0, 1.0), (-1.0, 1.0); synchronous=true)
        @test obs.xlim[] == (-1.0, 1.0)
        @test obs.ylim[] == (-1.0, 1.0)

        # 5. Refine high-res dimension
        d_hi = refine_dimension_highres!(obs; res=256)
        @test isnan(d_hi) || (0.0 <= d_hi <= 2.0)

        # 6. Double-click / Reset restores defaults
        handle_reset!(obs; sliders=dash.controls.sliders, synchronous=true)
        @test obs.xlim[] == (-2.0, 2.0)
        @test obs.ylim[] == (-2.0, 2.0)
        @test isapprox(obs.c[], obs.default_c; atol=0.01)
    end

    @testset "GPU toggle switches between CPU and GPU paths cleanly" begin
        st = DashboardState(grid_size=128, max_iter=60)
        fig, dash = build_dashboard(st; compute_initial=true, synchronous_sliders=true)
        obs = dash.obs

        dash.controls.tog_gpu.active[] = false
        img_cpu = copy(obs.julia_img[])
        @test obs.use_gpu[] == false

        if CUDA.functional()
            dash.controls.tog_gpu.active[] = true
            img_gpu = copy(obs.julia_img[])
            @test obs.use_gpu[] == true
            @test img_cpu == img_gpu
        end
    end

    @testset "Save/Load TOML round-trip, PNG export, and profiling" begin
        out_dir = joinpath(@__DIR__, "..", "output")
        mkpath(out_dir)
        st = DashboardState(
            c=Quaternion(-0.35, 0.55, -0.1, 0.2),
            grid_size=128,
            max_iter=140,
            slice_plane=:xz,
            xlim=(-1.5, 1.5),
            ylim=(-1.2, 1.2),
            history_length=75,
        )
        toml_path = joinpath(out_dir, "test_state_roundtrip.toml")
        save_state(st, toml_path)
        st2 = load_state(toml_path)
        @test isapprox(st2.c, st.c; atol=1e-12)
        @test st2.grid_size == st.grid_size
        @test st2.max_iter == st.max_iter
        @test st2.slice_plane == st.slice_plane
        @test st2.xlim == st.xlim
        @test st2.ylim == st.ylim
        @test st2.history_length == st.history_length
        rm(toml_path)

        fig, dash = build_dashboard(st; compute_initial=true, synchronous_sliders=true)
        png_path = joinpath(out_dir, "test_dashboard_export.png")
        export_dashboard_image(fig, png_path; px_per_unit=1.5)
        @test isfile(png_path) && filesize(png_path) > 5000
        rm(png_path)

        prof = profile_dashboard([128, 256])
        @test length(prof) == 2
        @test all(r -> r.julia_ms >= 0.0 && r.lyapunov_ms >= 0.0, prof)
    end
end
