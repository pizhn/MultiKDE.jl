# Resolve the support once per batch, even when some levels are unobserved.
function sampling_levels(component::KDEUniv)
    dim = component.type
    if dim isa UnorderedCategoricalDim && !iszero(component.bandwidth)
        return unordered_levels(component.data, dim.level)
    end
    nothing
end

# Draw from one component of the mixture, conditional on observation j.
function draw_kernel(rng, dim::ContinuousDim, kde, j, levels)
    noise = isnothing(dim.kernel) ? randn(rng) : rand(rng, dim.kernel)
    kde.data[j] + kde.bandwidth * noise
end

function draw_kernel(rng, dim::CategoricalDim, kde, j, levels)
    h = kde.bandwidth
    h < 1 || throw(ArgumentError("Wang–Ryzin sampling requires bandwidth < 1"))
    iszero(h) && return kde.data[j]
    distance = rand(rng, Geometric(1 - h))
    kde.data[j] + (rand(rng, Bool) ? distance : -distance)
end

function draw_kernel(rng, dim::UnorderedCategoricalDim, kde, j, levels)
    center = kde.data[j]
    (dim.level == 1 || iszero(kde.bandwidth) || rand(rng) >= kde.bandwidth) && return center
    # Choose uniformly among all levels except the center.
    i = rand(rng, 1:(dim.level - 1))
    levels[i] == center ? last(levels) : levels[i]
end

function draw_point(rng, kde, levels)
    j = rand(rng, axes(kde.mat_observations, 2))
    map(eachindex(kde.KDEs)) do i
        component = kde.KDEs[i]
        value = draw_kernel(rng, component.type, component, j, levels[i])
        kde.mapped[i] ? kde.index_to_unordered[component][value] : value
    end
end

"""
    rand([rng], kde::KDEMulti[, n])

Draw one point or a vector of `n` points from the equally weighted mixture.
All coordinates of a point share one randomly selected observation, then
each kernel adds independent noise. Mapped labels are decoded.
"""
function Random.rand(rng::AbstractRNG, kde::KDEMulti)
    draw_point(rng, kde, sampling_levels.(kde.KDEs))
end

function Random.rand(rng::AbstractRNG, kde::KDEMulti, n::Integer)
    n >= 0 || throw(ArgumentError("sample count must be nonnegative"))
    levels = sampling_levels.(kde.KDEs)
    [draw_point(rng, kde, levels) for _ in 1:n]
end

Random.rand(kde::KDEMulti) = rand(Random.default_rng(), kde)
Random.rand(kde::KDEMulti, n::Integer) = rand(Random.default_rng(), kde, n)
