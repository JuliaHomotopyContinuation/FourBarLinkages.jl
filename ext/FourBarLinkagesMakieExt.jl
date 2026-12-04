module FourBarLinkagesMakieExt

using FourBarLinkages
using FourBarLinkages: FourBar, configurations
using LinearAlgebra: norm
using Makie

to_point(z::Number) = Point2f(reim(z)...)

function four_bar_positions(F::FourBar, angles)
    A = to_point(F.A)
    B = to_point(F.B)
    map(angles) do (λ, μ, θ)
        (A=A, B=B, C=to_point(F.A + F.u * λ), D=to_point(F.B + F.v * μ),
            P=to_point(F.A + F.u * λ - F.x * θ))
    end
end

function compute_limits(positions)
    xmin = ymin = Inf32
    xmax = ymax = -Inf32
    for pos in positions, p in (pos.A, pos.B, pos.C, pos.D, pos.P)
        xmin = min(xmin, p[1]); xmax = max(xmax, p[1])
        ymin = min(ymin, p[2]); ymax = max(ymax, p[2])
    end
    w = xmax - xmin
    h = ymax - ymin
    (xmin - 0.1w, xmax + 0.1w, ymin - 0.1h, ymax + 0.1h)
end

function setup_axis(limits, coupler_points, F::FourBar; show_axis=true)
    fig = Figure(size=(800, 800))
    ax = Axis(fig[1, 1]; aspect=DataAspect(), limits=limits)
    if !show_axis
        hidedecorations!(ax)
        hidespines!(ax)
    end
    scatter!(ax, [to_point(F.A), to_point(F.B)]; color=:black,
             markersize=20, marker=:utriangle)
    if coupler_points !== nothing
        scatter!(ax, to_point.(coupler_points); marker=:xcross, markersize=15,
                 color=:indianred)
    end
    fig, ax
end

# maps t ∈ [0, 1] to an index into `positions` such that the coupler point
# moves with constant speed along its curve
function arclength_index(positions)
    P = map(pos -> pos.P, positions)
    partials = cumsum([0.0; [norm(P[i] - P[i-1]) for i in 2:length(P)]])
    partials ./= max(partials[end], eps())
    t -> clamp(searchsortedfirst(partials, t), 1, length(P))
end

function add_mechanism!(ax, positions; color=:cadetblue)
    loop_closed = Ref(false)
    source = Observable(1)
    P = map(pos -> pos.P, positions)
    curve_at(t) = loop_closed[] ? P : P[1:t]
    lines!(ax, lift(curve_at, source); color=color, linewidth=5)
    fourbar_at = t -> begin
        pos = positions[t]
        [pos.A, pos.C, pos.P, pos.D, pos.B, pos.D, pos.C]
    end
    lines!(ax, lift(fourbar_at, source); color=:black, linewidth=3)
    scatter!(ax, lift(i -> [P[i]], source); color=color, markersize=12)
    scatter!(ax, lift(i -> [positions[i].D, positions[i].C], source);
             color=:black, markersize=8)
    source, loop_closed
end

function FourBarLinkages.animate(F::FourBar, coupler_points::AbstractVector{<:Number};
                                 Δt=1e-3, kwargs...)
    curves = configurations(F, coupler_points; Δt=Δt)
    FourBarLinkages.animate(F, curves, ComplexF64.(coupler_points); kwargs...)
end

"""
    animate(F, curves::Vector{<:Vector}, coupler_points=nothing; kwargs...)

Animate one or more traced configuration curves of `F` (as returned by `configurations`).
"""
function FourBarLinkages.animate(F::FourBar,
        curves::AbstractVector{<:AbstractVector{NTuple{3,ComplexF64}}},
        coupler_points=nothing;
        show_axis=true,
        fps=24, seconds=5,
        color=:cadetblue,
        color2=:dodgerblue,
        loop::Union{Int,Bool}=false,
        filename::Union{String,Nothing}=nothing)

    positions = [four_bar_positions(F, angles) for angles in curves]
    limits = compute_limits(reduce(vcat, positions))
    fig, ax = setup_axis(limits, coupler_points, F; show_axis=show_axis)

    colors = [color, color2]
    mechanisms = [add_mechanism!(ax, pos; color=colors[mod1(i, 2)])
                  for (i, pos) in enumerate(positions)]
    itps = [arclength_index(pos) for pos in positions]

    N = seconds * fps
    step!(k) = for ((source, _), itp) in zip(mechanisms, itps)
        source[] = itp(k / N)
    end

    if filename !== nothing
        record(step!, fig, filename, 0:N; framerate=fps)
    else
        display(fig)
        nloops = loop === false ? 1 : loop === true ? typemax(Int) : loop
        for _ in 1:nloops
            for k in 0:N
                step!(k)
                sleep(1 / fps)
            end
            for (_, loop_closed) in mechanisms
                loop_closed[] = true
            end
        end
    end
    fig
end

end # module
