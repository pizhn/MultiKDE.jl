using ForwardDiff

@testset "KDEMulti inputs and label mapping (#1, #6)" begin
    labels = ["red", "green", "blue"]
    dims = [UnorderedCategoricalDim(3)]
    data = [["red"], ["green"]]
    for candidates in ((labels,), Dict(1 => labels))
        kde = KDEMulti(dims, [0.2], data, candidates)
        @test kde.observations == [[1, 2]]
        @test MultiKDE.pdf(kde, ["red"]) ≈ 0.9
        @test MultiKDE.pdf(kde, ["blue"]) ≈ 0.2
        @test MultiKDE.cdf(kde, ["green"]) ≈ 1.8
        @test MultiKDE.cdf(kde, ["blue"]) ≈ 2.0
        @test_throws KeyError MultiKDE.pdf(kde, ["purple"])
        @test MultiKDE.pdf(KDEMulti(dims, data, candidates), ["red"]) == 1
    end

    dims = [ContinuousDim(), UnorderedCategoricalDim(3)]
    points = [[0.0, "red"], [1.0, "green"]]
    matrix = hcat(points...)
    by_tuple = KDEMulti(dims, [0.5, 0.2], points, (nothing, labels))
    by_dict = KDEMulti(dims, [0.5, 0.2], matrix, Dict(2 => labels))
    expected = 0.8 * Distributions.pdf(Normal(0, 0.5), 0) + 0.1 * Distributions.pdf(Normal(1, 0.5), 0)
    @test MultiKDE.pdf(by_tuple, points[1]) ≈ expected
    @test MultiKDE.pdf(by_dict, points[1]) ≈ expected
    @test MultiKDE.pdf(KDEMulti(dims, matrix, Dict(2 => labels)), points[1]) > 0
    @test MultiKDE.pdf(KDEMulti(dims, points, (nothing, labels)), points[1]) > 0
    @test_throws ArgumentError KDEMulti(dims, points)
    @test_throws ArgumentError KDEMulti(dims, points, Dict(2 => ["red", "blue", "blue"]))
    @test_throws ArgumentError KDEMulti(dims, points, Dict(2 => ["red", "blue", "white"]))
    @test_throws ArgumentError KDEMulti(dims, points, Dict(2 => labels[1:2]))
    @test_throws ArgumentError KDEMulti(dims, points, Dict(3 => labels))
    @test_throws DimensionMismatch KDEMulti(dims, points, (labels,))
    @test_throws DimensionMismatch KDEMulti(dims, [0.5], points, (nothing, labels))
    @test_throws DimensionMismatch KDEMulti(dims, [[1, 2], [1]])
    @test_throws DimensionMismatch KDEMulti(dims, zeros(3, 4))
    @test_throws DimensionMismatch MultiKDE.pdf(by_tuple, [0.0])
    @test_throws DimensionMismatch MultiKDE.cdf(by_tuple, [0.0, "green", 1])
    @test_throws ArgumentError KDEMulti(dims, [])
    @test_throws ArgumentError KDEMulti(dims, zeros(2, 0))

    # A single observation can contain several differently typed fields.
    single = KDEMulti([UnorderedCategoricalDim(2), ContinuousDim()], [0.1, 1.0],
                      [Any[:a, 1.0]], Dict(1 => [:a, :b]))
    @test MultiKDE.pdf(single, Any[:b, 1.0]) ≈ 0.1 / sqrt(2π)
end

@testset "Continuous bandwidth, PDF and CDF" begin
    data = [1.0, 2.0, 3.0, 4.0]
    kde = KDEMulti([ContinuousDim()], [[v] for v in data])
    h = 1.06 * std(data) * 4^(-1/5)
    @test only(kde.KDEs).bandwidth ≈ h
    legacy = KDEUniv(ContinuousDim(), h, data, MultiKDE.gaussian)
    @test MultiKDE.pdf(legacy, 1.0) ≈ MultiKDE.pdf(only(kde.KDEs), 1.0)
    @test MultiKDE.cdf(legacy, 1.0) ≈ MultiKDE.cdf(only(kde.KDEs), 1.0)
    @test_throws ArgumentError KDEMulti([ContinuousDim()], [[1.0], [1.0]])
    @test_throws ArgumentError KDEUniv(ContinuousDim(), 0.0, data)
    @test_throws ArgumentError KDEUniv(ContinuousDim(), Inf, data)
    for x in (-1.0, 1.5, 5.0)
        for f in (:pdf, :cdf)
            expected = [getfield(Distributions, f)(Normal(v, h), x) for v in data]
            evaluate = getfield(MultiKDE, f)
            @test evaluate(only(kde.KDEs), x) ≈ h .* expected
            @test evaluate(only(kde.KDEs), x; keep_all=false) ≈ mean(expected)
            @test evaluate(kde, [x]) ≈ sum(expected)
        end
    end
    @test MultiKDE.cdf(kde, [Inf]) ≈ length(data)
    @test MultiKDE.cdf(kde, [-Inf]) == 0
end

@testset "Categorical probability masses and cumulative sums" begin
    unord = KDEUniv(UnorderedCategoricalDim(3), 0.2, [1, 1])
    mass(x) = MultiKDE.pdf(unord, x; keep_all=false)
    @test mass.(1:3) ≈ [0.8, 0.1, 0.1]
    @test sum(mass, 1:3) ≈ 1
    @test MultiKDE.cdf(unord, 1.9; keep_all=false) ≈ 0.8
    @test MultiKDE.cdf(unord, 3; keep_all=false) ≈ 1
    singleton = KDEUniv(UnorderedCategoricalDim(1), 0.3, [1])
    @test MultiKDE.pdf(singleton, 1) == [1.0]
    @test MultiKDE.pdf(singleton, 2) == [0.0]
    @test_throws ArgumentError KDEUniv(UnorderedCategoricalDim(1), 0.3, [1, 2])
    @test_throws ArgumentError KDEUniv(CategoricalDim(4), -0.2, [1])
    @test MultiKDE.pdf(KDEUniv(CategoricalDim(4), 0.0, [1, 2]), 2; keep_all=false) == 0.5
    ordered = KDEUniv(CategoricalDim(4), 0.4, [1, 3])
    cumulative(x) = MultiKDE.cdf(ordered, x; keep_all=false)
    @test cumulative(-Inf) == 0
    @test cumulative(Inf) == 1
    for x in -2:6
        @test cumulative(x) - cumulative(x-1) ≈ MultiKDE.pdf(ordered, x; keep_all=false)
    end
end

@testset "Continuous derivatives (#3)" begin
    kde = KDEUniv(ContinuousDim(), 0.4, [-1.0, 1.0])
    for x in (-1.0, 0.0, 0.2, 2.0)
        @test ForwardDiff.derivative(t -> MultiKDE.cdf(kde, t; keep_all=false), x) ≈
              MultiKDE.pdf(kde, x; keep_all=false)
    end
    for d in 1:5
        center = collect(1.0:d)
        bw = fill(0.5, d)
        multi = KDEMulti(fill(ContinuousDim(), d), bw, [center])
        density(x) = MultiKDE.pdf(multi, x)
        @test iszero(ForwardDiff.gradient(density, center))
        x = center .+ 0.1
        @test ForwardDiff.gradient(density, x) ≈ -(x .- center) .* density(x) ./ bw.^2
    end
end

pdf_allocations(kde, x) = @allocated MultiKDE.pdf(kde, x)

@testset "Threaded grid evaluation (#12)" begin
    rng = MersenneTwister(120)
    data = [randn(rng, 3) for _ in 1:1000]
    kde = KDEMulti(fill(ContinuousDim(), 3), [0.2, 0.3, 0.4], data)
    grid = [randn(rng, 3) for _ in 1:64]
    serial = [MultiKDE.pdf(kde, point) for point in grid]
    threaded = similar(serial)
    Threads.@threads for i in eachindex(grid)
        threaded[i] = MultiKDE.pdf(kde, grid[i])
    end
    @test threaded == serial
    @test serial[1] ≈ sum(prod(Distributions.pdf(Normal(v, h), x)
        for (v, h, x) in zip(row, [0.2, 0.3, 0.4], grid[1])) for row in data)
    # Allow overhead beyond the Float64 accumulator, but catch the old boxed matrix.
    pdf_allocations(kde, first(grid))  # compile before measuring
    @test pdf_allocations(kde, first(grid)) < 64 * length(data)
end

@testset "Multivariate sampling (#11)" begin
    dims = [ContinuousDim(), UnorderedCategoricalDim(2), CategoricalDim(2)]
    data = [Any[-10.0, "left", 1], Any[10.0, "right", 2]]
    kde = KDEMulti(dims, [0.1, 0.0, 0.0], data, Dict(2 => ["left", "right"]))
    draws = rand(MersenneTwister(11), kde, 100)
    @test draws == rand(MersenneTwister(11), kde, 100)
    @test length(draws) == 100
    @test Set(x[2] for x in draws) == Set(["left", "right"])
    @test all(x -> (x[1] < 0) == (x[2] == "left") == (x[3] == 1), draws)
    @test length(rand(kde)) == 3
    @test isempty(rand(kde, 0))
    @test_throws ArgumentError rand(kde, -1)

    mixed = KDEMulti([ContinuousDim(), UnorderedCategoricalDim(3), CategoricalDim(5)],
                     [0.5, 0.4, 0.3], [Any[1.5, :a, 3]], Dict(2 => [:a, :b, :c]))
    draws = rand(MersenneTwister(110), mixed, 10000)
    @test mean(first, draws) ≈ 1.5 atol=0.03
    @test std(first.(draws)) ≈ 0.5 atol=0.03
    for (label, p) in zip((:a, :b, :c), (0.6, 0.2, 0.2))
        @test mean(x -> x[2] == label, draws) ≈ p atol=0.03
    end
    @test mean(x -> x[3] == 3, draws) ≈ 0.7 atol=0.03
    @test mean(x -> x[3] == 2, draws) ≈ 0.105 atol=0.02
    @test_throws ArgumentError rand(KDEMulti([CategoricalDim(3)], [1.0], [[1]]))
end

@testset "Distribution kernels (#5)" begin
    for kernel in (Laplace(), Logistic(), Uniform(-1, 2))
        dim = ContinuousDim(kernel)
        kde = KDEUniv(dim, 0.5, [1.0, 2.0])
        multi = KDEMulti([dim], [0.5], [[1.0], [2.0]])
        for x in (0.0, 1.25, 3.0)
            z = (x .- [1.0, 2.0]) ./ 0.5
            densities = Distributions.pdf.(Ref(kernel), z) ./ 0.5
            probabilities = Distributions.cdf.(Ref(kernel), z)
            @test MultiKDE.pdf(kde, x; keep_all=false) ≈ mean(densities)
            @test MultiKDE.cdf(kde, x; keep_all=false) ≈ mean(probabilities)
            @test MultiKDE.pdf(multi, [x]) ≈ sum(densities)
            @test MultiKDE.cdf(multi, [x]) ≈ sum(probabilities)
        end
    end
    bounded = KDEMulti([ContinuousDim(Uniform(-1, 1))], [0.5], [[2.0]])
    @test all(x -> 1.5 <= only(x) <= 2.5, rand(MersenneTwister(5), bounded, 100))
end

@testset "Exact precomputed grids (#8)" begin
    one = KDEMulti([ContinuousDim()], [0.7], [[0.5]])
    @test pdf_grid(one, 0:2) ≈ [MultiKDE.pdf(one, [x]) for x in 0:2]
    dims = [ContinuousDim(Laplace()), UnorderedCategoricalDim(2), CategoricalDim(3)]
    data = [Any[0.0, :a, 1], Any[0.5, :b, 3]]
    kde = KDEMulti(dims, [0.5, 0.1, 0.2], data, Dict(2 => [:a, :b]))
    xs, ys, zs = -1.0:0.5:1.0, [:b, :a], 1:3
    grid = pdf_grid(kde, xs, ys, zs)
    @test size(grid) == (5, 2, 3)
    @test grid ≈ [MultiKDE.pdf(kde, Any[x, y, z]) for x in xs, y in ys, z in zs]
    @test_throws DimensionMismatch pdf_grid(kde, xs, ys)
    @test_throws ArgumentError pdf_grid(kde, xs, Symbol[], zs)
end

@testset "Shared labels with per-dimension ordering" begin
    dims = fill(UnorderedCategoricalDim(2), 2)
    data = [["a", "b"], ["b", "a"]]
    labels = (["a", "b"], ["b", "a"])
    kde = KDEMulti(dims, [0.0, 0.0], data, labels)
    @test kde.observations == [[1, 2], [1, 2]]
    @test MultiKDE.pdf(kde, ["a", "a"]) == 0
    @test MultiKDE.cdf(kde, ["a", "b"]) == 1
    @test pdf_grid(kde, labels...) == [1 0; 0 1]
    @test all(point -> point in data, rand(MersenneTwister(6), kde, 50))
end
