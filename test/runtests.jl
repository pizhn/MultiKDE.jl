using Test, MultiKDE, Distributions, Random

@testset "MultiKDE" begin
    include("reference_values.jl")
    include("fixtures.jl")
    include("kde.jl")
    include("regressions.jl")
end
