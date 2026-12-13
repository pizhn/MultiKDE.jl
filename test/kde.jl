# At a narrow bandwidth, well-separated observations should be local peaks.
function is_maximum(kde::KDEUniv, x; delta=0.2)
    f(t) = MultiKDE.pdf(kde, t; keep_all=false)
    f(x) >= max(f(x - delta), f(x + delta))
end

function is_maximum(kde::KDEMulti, x; delta=0.2)
    shifted(step) = [dim isa UnorderedCategoricalDim ? v : v + step
                     for (dim, v) in zip(kde.dims, x)]
    MultiKDE.pdf(kde, x) >= max(MultiKDE.pdf(kde, shifted(-delta)), MultiKDE.pdf(kde, shifted(delta)))
end

# Preserve the finite-difference checks alongside the independent AD tests.
function outward_difference(kde::KDEUniv, x, center; delta=0.2)
    offset = kde.type isa UnorderedCategoricalDim ? 0 : delta * (x - center)
    f(t) = MultiKDE.pdf(kde, t; keep_all=false)
    (f(x + offset) - f(x - offset)) / (2 * delta)
end

function outward_difference(kde::KDEMulti, x, center; delta=0.2)
    shifted(step) = [dim isa UnorderedCategoricalDim ? v : v + step * (v - c)
                     for (dim, v, c) in zip(kde.dims, x, center)]
    (MultiKDE.pdf(kde, shifted(delta)) - MultiKDE.pdf(kde, shifted(-delta))) / (2 * delta)
end

function outside_coordinate(rng, dim, lo, hi)
    dim isa UnorderedCategoricalDim && return rand(rng, (first(unordered_objs), last(unordered_objs)))
    distance = dim isa ContinuousDim ? rand(rng) * min(hi - lo, 1) : 1
    rand(rng, Bool) ? lo - distance : hi + distance
end

@testset "KDEUniv peaks and tails" begin
    rng = MersenneTwister(1000)
    for _ in 1:5
        dim = rand(rng, test_dims)
        data = gen_batch_data(dim, num_obs, rng)
        peaks = dim isa ContinuousDim ? filter(v -> isolated(v, data), data) : data
        kde = KDEUniv(dim, 0.1, data)
        @test count(x -> is_maximum(kde, x), peaks) >= length(peaks) - 1

        lo, hi = extrema(data)
        margin = min(hi - lo, 1)
        points = [rand(rng, (lo - margin, hi + margin)) for _ in 1:100]
        @test all(x -> outward_difference(kde, x, (lo + hi) / 2) <= 0, points)
    end
end

@testset "KDEMulti peaks and tails" begin
    rng = MersenneTwister(1000)
    for d in 1:5
        dims = rand(rng, test_dims, d)
        data = [[gen_data(rng, dim) for dim in dims] for _ in 1:num_obs]
        candidates = Dict(i => unordered_objs for (i, dim) in enumerate(dims)
                          if dim isa UnorderedCategoricalDim)
        continuous = findall(dim -> dim isa ContinuousDim, dims)
        peaks = filter(data) do x
            all(i -> isolated(x[i], (v[i] for v in data)), continuous)
        end
        narrow = KDEMulti(dims, fill(0.1, d), peaks, candidates)
        @test all(x -> is_maximum(narrow, x), peaks)

        kde = KDEMulti(dims, fill(0.1, d), data, candidates)
        bounds = extrema.(kde.observations)
        center = [(lo + hi) / 2 for (lo, hi) in bounds]
        points = [[outside_coordinate(rng, dims[i], bounds[i]...) for i in 1:d] for _ in 1:100]
        @test all(x -> outward_difference(kde, x, center) <= 0, points)
    end
end
