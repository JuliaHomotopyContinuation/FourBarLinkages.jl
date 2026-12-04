using Test
using FourBarLinkages
using HomotopyContinuation

@testset "FourBarLinkages system definition" begin
    eqs = FourBarLinkages.equations()

    @test length(eqs.F) == 24
    @test length(eqs.variables) == 24
    @test length(eqs.parameters) == 16

    F = System(
        eqs.F;
        variables=eqs.variables,
        parameters=eqs.parameters
    )

    @test size(F) == (24, 24)
end

@testset "HomotopyContinuation group-action contract" begin
    transformed = FourBarLinkages.symmetry(collect(1.0:24.0))

    @test transformed isa Tuple
    @test length(transformed) == 1
    @test length(first(transformed)) == 24
end

@testset "HomotopyContinuation API availability" begin
    @test isdefined(HomotopyContinuation, :System)
    @test isdefined(HomotopyContinuation, :monodromy_solve)
    @test isdefined(HomotopyContinuation, :GroupActions)
    @test isdefined(HomotopyContinuation, :solutions)
    @test isdefined(HomotopyContinuation, :parameters)
end
