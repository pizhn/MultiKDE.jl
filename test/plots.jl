# Render headlessly and load the PNG backend used by ReferenceTests via FileIO.
ENV["GKSwstype"] = "100"
using Plots, ReferenceTests, FileIO, ImageIO

# The original categorical figures use mass / h, sum over observed levels
# only and round unordered queries. Reproduce those plotting conventions
# from today's CDF increments without changing the reference images.
function reference_curves(kde, x)
    y = [MultiKDE.pdf(kde, t; keep_all=false) for t in x]
    cumulative(t) = MultiKDE.cdf(kde, t; keep_all=false)
    if kde.type isa ContinuousDim
        return y, cumulative.(x)
    end
    levels = sort(unique(kde.data))
    steps = cumsum([cumulative(v) - cumulative(v - 1) for v in levels])
    thresholds = kde.type isa UnorderedCategoricalDim ? round.(x) : x
    y_cdf = [steps[searchsortedlast(levels, t)] for t in thresholds]
    return y ./ kde.bandwidth, y_cdf ./ kde.bandwidth
end

@testset "KDEUniv reference plots" begin
    for (dim, bw) in ((ContinuousDim(), 0.5), (CategoricalDim(categorical_level), 0.3),
                      (UnorderedCategoricalDim(unordered_level), 0.3))
        # The PNG fixtures were generated with Julia 1.6's default RNG.
        data = gen_batch_data(dim, num_obs, MersenneTwister(1000))
        if dim isa ContinuousDim
            data = filter(v -> isolated(v, data), data)
        elseif dim isa UnorderedCategoricalDim
            dim = UnorderedCategoricalDim(length(unique(data)))
        end
        kde = KDEUniv(dim, bw, data)
        x = LinRange(minimum(data), maximum(data), 20000)
        y, y_cdf = reference_curves(kde, x)
        figure = plot(x, y_cdf, label="cdf", size=(900, 450), legend=:topright)
        scatter!(figure, data, fill(maximum(y) + 0.05, length(data)), label="pdf")
        reference = "refs/KDEUniv_plot_$(nameof(typeof(dim))).png"
        @test isfile(joinpath(@__DIR__, reference))
        @test_reference reference figure
    end
end
