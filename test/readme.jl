@testset "README examples (#7)" begin
    readme = read(joinpath(@__DIR__, "..", "README.md"), String)
    examples = collect(eachmatch(r"```julia\r?\n(.*?)\r?\n```"s, readme))
    @test !isempty(examples)
    for (i, example) in enumerate(examples)
        @testset "Example $i" begin
            # A fresh module catches missing imports and accidental dependencies on earlier snippets.
            @test isnothing(Base.include_string(Module(), example.captures[1] * "\nnothing", "README.md example $i"))
        end
    end
end
