module FourBarLinkages

export compute_generic_solutions, save_generic_solutions, load_generic_solutions,
    solve_instance, four_bars, FourBar, animate, configurations

using HomotopyContinuation, LinearAlgebra
using StaticArrays
import JLD2

struct FourBar
    A::ComplexF64
    B::ComplexF64
    x::ComplexF64
    a::ComplexF64
    u::ComplexF64
    y::ComplexF64
    b::ComplexF64
    v::ComplexF64
    P₀::ComplexF64
end

function FourBar(x, a, y, b, P₀::Number)
    u = x - a
    v = y - b
    A = P₀ + a
    B = P₀ + b
    FourBar(A, B, x, a, u, y, b, v, P₀)
end
function FourBar(solution::AbstractVector{<:Number}, P₀::Number)
    x, a, y, b = solution
    FourBar(x, a, y, b, P₀)
end

Base.show(io::IO, F::FourBar) = print_fieldnames(io, F)

"""
    print_fieldnames(io::IO, obj)

A better default printing for structs.
"""
function print_fieldnames(io::IO, obj)
    println(io, typeof(obj), ":")
    for name in fieldnames(typeof(obj))
        if getfield(obj, name) !== nothing
            println(io, " • ", name, " → ", getfield(obj, name))
        end
    end
end

function equations()
    @var x a y b x̂ â ŷ b̂
    @var γ[1:8] γ̂[1:8] δ[1:8] δ̂[1:8]
    #system of polynomials
    D1 = [(â*x-δ̂[i]*x)*γ[i]+(a*x̂-δ[i]*x̂)*γ̂[i]+(â-x̂)*δ[i]+(a-x)*δ̂[i]-δ[i]*δ̂[i] for i in 1:8]
    D2 = [(b̂*y-δ̂[i]*y)*γ[i]+(b*ŷ-δ[i]*ŷ)*γ̂[i]+(b̂-ŷ)*δ[i]+(b-y)*δ̂[i]-δ[i]*δ̂[i] for i in 1:8]
    D3 = [γ[i]*γ̂[i]+γ[i]+γ̂[i] for i in 1:8]
    xayb = [x, a, y, b, x̂, â, ŷ, b̂]
    # The variable ordering must be given explicitly: HomotopyContinuation 2 would
    # otherwise sort the variables alphabetically, which does not match the stored data.
    system = System([D1; D2; D3]; variables=[xayb; γ; γ̂], parameters=[δ; δ̂])
    (F=[D1;D2;D3], system=system, xayb=xayb, γ=γ, γ̂=γ̂, δ=δ, δ̂=δ̂)
end

function compute_start_pair()
    eqs = equations()
    α = rand(8)
    Γ, Γ̂ = cis.(α.*2π) .- 1, cis.(α.*(-2).*π) .- 1
    xayb₀ = randn(ComplexF64,8)

    start_help = map(1:8) do i
        Dᵢ = [eqs.F[i], eqs.F[i+8]]
        Gᵢ = [subs(f, eqs.xayb => xayb₀, eqs.γ => Γ, eqs.γ̂ => Γ̂) for f in Dᵢ]
        sols = solutions(solve(System(Gᵢ; variables=[eqs.δ[i], eqs.δ̂[i]]);
                               show_progress=false))
        first(sols)
    end

    δ₀, δ̂₀ = first.(start_help), last.(start_help)
    [xayb₀;Γ;Γ̂], [δ₀; δ̂₀]
end

function compute_γ_γ̂(x, a, y, b, δ, x̂, â, ŷ, b̂, δ̂)
    γ = @MVector zeros(ComplexF64, 8)
    γ̂ = @MVector zeros(ComplexF64, 8)
    for j in 1:8
        Aⱼ = @SMatrix [(â-δ̂[j])*x (a-δ[j])*x̂; (b̂-δ̂[j])*y (b-δ[j])*ŷ]
        cⱼ = -@SVector [δ[j]*(â-x̂)+δ̂[j]*(a-x)-δ[j]*δ̂[j],
                       δ[j]*(b̂-ŷ)+δ̂[j]*(b-y)-δ[j]*δ̂[j]]
        γⱼ, γ̂ⱼ = Aⱼ \ cⱼ
        γ[j] = γⱼ
        γ̂[j] = γ̂ⱼ
    end
    SVector(γ), SVector(γ̂)
end

r(x,a,y,b) = ((x-a)*y/(x-y), (b*x - a*y)/(x-y), a-x, a)
function roberts_cognates(v, δ, δ̂)
    x, a, y, b, x̂, â, ŷ, b̂ = v
    xayb₁ = r(x, a, y, b)
    x̂âŷb̂₁ = r(x̂, â, ŷ, b̂)
    γ₁, γ̂₁ = compute_γ_γ̂(xayb₁..., δ, x̂âŷb̂₁..., δ̂)
    xayb₂ = r(xayb₁...)
    x̂âŷb̂₂ = r(x̂âŷb̂₁...)
    γ₂, γ̂₂ = compute_γ_γ̂(xayb₂..., δ, x̂âŷb̂₂..., δ̂)
    v₁ = Vector(SVector(xayb₁..., x̂âŷb̂₁..., γ₁..., γ̂₁...))
    v₂ = Vector(SVector(xayb₂..., x̂âŷb̂₂..., γ₂..., γ̂₂...))
    (v₁, v₂)
end
# switch roles of (x,a) and (y,b)
# We have the variable ordering x a y b x̂ â ŷ b̂
# So we need to switch to y b x a ŷ b̂ x̂ â
symmetry(s) = ([[s[3],s[4],s[1],s[2],s[7],s[8],s[5],s[6]]; s[9:24]],)

compute_generic_solutions(;kwargs...) = compute_generic_solutions(compute_start_pair()...;kwargs...)

jld2_file(filename) = endswith(filename, ".jld2") ? filename : filename * ".jld2"

function write_generic_solutions(filename, δ₀, δ̂₀, sols)
    JLD2.jldopen(jld2_file(filename), "w") do file
        file["δ₀"] = δ₀
        file["δ̂₀"] = δ̂₀
        file["solutions"] = sols
    end
end

function compute_generic_solutions(x₀, p₀; filename=nothing, kwargs...)
    eqs = equations()
    δ₀, δ̂₀ = p₀[1:8], p₀[9:16]
    @info "Computing all 1442 generic solutions..."
    result = monodromy_solve(eqs.system, x₀, p₀;
                group_actions=GroupActions(symmetry, s -> roberts_cognates(s, δ₀, δ̂₀)),
                target_solutions_count=1442,
                equivalence_classes=true, kwargs...)
    p = parameters(result)
    δ₀, δ̂₀ = p[1:8], p[9:16]
    sols = reduce(hcat, solutions(result))
    data = Dict("δ₀" => δ₀, "δ̂₀" => δ̂₀, "solutions" => sols)
    if filename !== nothing
        write_generic_solutions(filename, δ₀, δ̂₀, sols)
    end
    data
end

function save_generic_solutions(result::MonodromyResult, filename::String)
    p = parameters(result)
    write_generic_solutions(filename, p[1:8], p[9:16], reduce(hcat, solutions(result)))
end

const GENERIC_SOLUTIONS_PATH = joinpath(@__DIR__, "..", "data", "four_bar_start_solutions.jld2")

function load_generic_solutions(filename=GENERIC_SOLUTIONS_PATH)
    data = JLD2.load(jld2_file(filename))
    (solutions=data["solutions"], δ₀=data["δ₀"], δ̂₀=data["δ̂₀"])
end

function solve_instance(δ::AbstractVector{<:Number}, filename::String=GENERIC_SOLUTIONS_PATH; kwargs...)
    eqs = equations()
    δ = ComplexF64.(δ)
    δ̂ = conj.(δ)
    generic_sols, δ₀, δ̂₀ = load_generic_solutions(filename)
    start_sols = [generic_sols[:, i] for i in 1:size(generic_sols,2)]
    solve(eqs.system, start_sols;
          start_parameters=[δ₀;δ̂₀],
          target_parameters=[δ;δ̂], kwargs...)
end

is_conjugated_pair(u, v, tol) = abs(u - conj(v)) < tol
is_physical_solution(s, tol) = all(j -> is_conjugated_pair(s[j], s[j+4], tol), 1:4)
function physical_four_bars(solutions; tol=1e-10)
    filter(s -> is_physical_solution(s, tol), solutions)
end

function four_bars(points::AbstractVector{<:Number}, filename::String=GENERIC_SOLUTIONS_PATH;
                   real_tol=1e-10, kwargs...)
    @assert length(points) == 9 "Expected 9 points"
    points = ComplexF64.(points)
    P₀ = points[1]
    δ = points[2:9] .- P₀
    result = solve_instance(δ, filename; kwargs...)
    four_bars(result, points; real_tol=real_tol)
end
function four_bars(result::HomotopyContinuation.Result, points; real_tol=1e-10)
    P₀ = ComplexF64(points[1])
    fourbars = FourBar[]
    for s in solutions(result; only_nonsingular=true)
        if is_physical_solution(s, real_tol)
            push!(fourbars, FourBar(s, P₀))
        end
    end
    fourbars
end

function is_valid_loop_solution(r)
    is_conjugated_pair(r[3], r[4], 1e-4) || return false
    abs(abs(r[1])-1) < 1e-4 && abs(abs(r[2]) - 1) < 1e-4
end

function loop_equations(F::FourBar)
    (; x, a, y, b) = F
    x̂, â, ŷ, b̂ = conj.((x,a,y,b))
    @var λ μ θ τ τ̂ # and offsets
    vars = (λ, μ, θ, τ, τ̂)
    [(x-a)*λ-x*θ-τ+a,
     (x̂-â)*θ-x̂*λ-(τ̂-â)*λ*θ,
     (y-b)*μ-y*θ-τ+b,
     (ŷ-b̂)*θ-ŷ*μ-(τ̂-b̂)*μ*θ], vars
end

"""
    trace_points(F, λ₀, x₀; Δt=1e-3, max_steps=20_000)

Trace the configuration curve of the four-bar `F` by moving the crank angle `λ = cis(ϕ)`
around the unit circle, starting at `λ₀` with the solution `x₀ = [μ, θ, τ, τ̂]`.
"""
function trace_points(F::FourBar, λ₀, x₀; Δt = 1e-3, max_steps=20_000)
    loop, (λ, μ, θ, τ, τ̂) = loop_equations(F)
    ϕ = ϕ₀ = angle(λ₀)
    angles = [(cis(ϕ₀), ComplexF64(x₀[1]), ComplexF64(x₀[2]))]
    # λ is the parameter of the homotopy, (μ, θ, τ, τ̂) are the variables
    H = ParameterHomotopy(System(loop; variables=[μ, θ, τ, τ̂], parameters=[λ]),
                          [cis(ϕ)], [cis(ϕ+Δt)])
    tracker = Tracker(H)
    y = ComplexF64.(x₀)
    for i in 2:max_steps
        start_parameters!(tracker, [cis(ϕ)])
        target_parameters!(tracker, [cis(ϕ+Δt)])
        res = track(tracker, y, 1.0, 0.0)

        if !is_success(res)
            @warn "Tracker failed with $(res.return_code)"
            break
        end
        x = solution(res)

        if is_valid_loop_solution(x)
            ϕ += Δt
            y .= x
            push!(angles, (cis(ϕ), y[1], y[2]))
        else
            # jump to different branch
            sys_ϕ = System([subs(f, λ => cis(ϕ)) for f in loop]; variables=[μ, θ, τ, τ̂])
            branch_solutions = solutions(solve(sys_ϕ; show_progress=false))
            y .= branch_solutions[last(findmax(norm.([s - y for s in branch_solutions])))]
            Δt = -Δt
            push!(angles, (cis(ϕ), y[1], y[2]))
        end
        if ϕ > π
            ϕ -= 2π
        elseif ϕ < -π
            ϕ += 2π
        end
        if abs(ϕ - ϕ₀) < 0.5abs(Δt) &&
           abs(x₀[1] - y[1]) < 1e-3 &&
           abs(x₀[2] - y[2]) < 1e-3
                break
        end
    end
    angles
end

function δ_angles_pairs(F::FourBar, δ)
    loop, (λ, μ, θ, τ, τ̂) = loop_equations(F)
    pairs = Tuple{ComplexF64, NTuple{3, ComplexF64}}[]
    for δᵢ in δ
        eqs = [subs(f, τ => δᵢ, τ̂ => conj(δᵢ)) for f in loop]
        # solve the square subsystem of the first 3 equations (overdetermined systems
        # are sensitive to the randomization) and check the 4th equation afterwards
        sols = solutions(solve(System(eqs[1:3]; variables=[λ, μ, θ]); show_progress=false))
        fourth = System(eqs[4:4]; variables=[λ, μ, θ])
        # filter out non physical solutions
        for s in sols
            λᵢ, μᵢ, θᵢ = s
            if isapprox(abs(λᵢ), 1; atol=1e-6) &&
               isapprox(abs(μᵢ), 1; atol=1e-6) &&
               isapprox(abs(θᵢ), 1; atol=1e-6) &&
               abs(fourth(s)[1]) < 1e-6
                push!(pairs, (δᵢ, (λᵢ, μᵢ, θᵢ)))
            end
        end
    end
    pairs
end

function missed_coupler_points(δ_angles_pairs, angles)
    filter(δ_angles_pairs) do (δ, (λ, μ, θ))
        α = SVector(λ, μ, θ)
        for s in angles
            if norm(α - SVector(s)) < 1e-1
                return false
            end
        end
        true
    end
end

function configurations(F::FourBar, coupler_points::AbstractVector{<:Number}; kwargs...)
    coupler_points = ComplexF64.(coupler_points)
    δ = coupler_points[2:9] .- coupler_points[1]
    pairs = δ_angles_pairs(F, δ)
    # by the computation is (λ, μ, θ) = (1,1,1) with τ = 0 a valid angle configuration
    angles₁ = trace_points(F, 1.0, [1.0, 1.0, 0.0, 0.0]; kwargs...)
    curves = [angles₁]
    pairs₂ = missed_coupler_points(pairs, angles₁)
    if !isempty(pairs₂)
        δ, (λ, μ, θ) = pairs₂[1]
        angles₂ = trace_points(F, λ, [μ, θ, δ, conj(δ)]; kwargs...)
        push!(curves, angles₂)
    end
    curves
end

"""
    animate(F::FourBar, coupler_points; kwargs...)

Animate the four-bar `F`. Requires a Makie backend, e.g. `using GLMakie`
(interactive window) or `using CairoMakie` (to save a gif with `filename="four-bar.gif"`).
"""
function animate end

end # module
