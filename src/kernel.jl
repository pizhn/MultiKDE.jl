@enum PDF_TYPE begin
    PDF
    CDF
end

# Aitchison–Aitken spreads the remaining mass over all other declared
# levels, including candidates absent from the sample.
function aitchison_aitken(bandwidth::Real, observations::Vector, x::Real; num_levels=length(unique(observations)))
    same = num_levels == 1 ? 1.0 : 1 - bandwidth
    other = num_levels == 1 ? 0.0 : bandwidth / (num_levels - 1)
    [v == x ? same : other for v in observations]
end

# Candidate maps use integer codes. Other numeric labels need a complete
# observed support when their ordering or a draw from other levels is needed.
function unordered_levels(observations, num_levels)
    if all(v -> isinteger(v) && 1 <= v <= num_levels, observations)
        return 1:num_levels
    end
    levels = unique(observations)
    length(levels) == num_levels ||
        throw(ArgumentError("specify all candidates for unobserved unordered levels"))
    levels
end

function aitchison_aitken_cdf(bandwidth::Real, observations::Vector, x::Real; num_levels=length(unique(observations)))
    levels = unordered_levels(observations, num_levels)
    count_below = levels isa UnitRange ? clamp(floor(x), 0, num_levels) : count(v -> v <= x, levels)
    other = num_levels == 1 ? 0.0 : bandwidth / (num_levels - 1)
    same = num_levels == 1 ? 1.0 : 1 - bandwidth
    [count_below * other + (v <= x ? same - other : 0) for v in observations]
end

const aitchison_aitken_kernel = Dict(PDF=>aitchison_aitken, CDF=>aitchison_aitken_cdf)

# Wang–Ryzin weights on the integer lattice.
function wang_ryzin(bandwidth::Real, observations::Vector, x::Real)
    [(1 - bandwidth) * (v == x ? 1 : 0.5 * bandwidth^abs(v - x)) for v in observations]
end

function wang_ryzin_cdf(bandwidth::Real, observations::Vector, x::Real)
    bandwidth < 1 || throw(ArgumentError("Wang–Ryzin CDF requires bandwidth < 1"))
    k = floor(x)
    [k < v ? 0.5 * bandwidth^(v - k) : 1 - 0.5 * bandwidth^(k - v + 1) for v in observations]
end

const wang_ryzin_kernel = Dict(PDF=>wang_ryzin, CDF=>wang_ryzin_cdf)

gaussian_weight(v, x, h) = exp(-0.5 * ((v - x) / h)^2) / sqrt(2π)
gaussian(bandwidth::Real, observations::Vector, x::Real) = gaussian_weight.(observations, x, bandwidth)

# Reuse the scratch vector only when multiplication cannot widen its element type.
gaussian_product(products, h, observations, x) = products .* gaussian_weight.(observations, x, h)

function gaussian_product(products::Vector{Float64}, bandwidth::Float64, observations::Vector{Float64}, x::Float64)
    products .*= gaussian_weight.(observations, x, bandwidth)
end

function gaussian_cdf(bandwidth::Real, observations::Vector, x::Real)
    0.5 .* bandwidth .* erfc.((observations .- x) ./ (bandwidth * sqrt(2)))
end

const gaussian_kernel = Dict(PDF=>gaussian, CDF=>gaussian_cdf)

function distribution_kernels(dist::ContinuousUnivariateDistribution)
    density(h, data, x) = Distributions.pdf.(Ref(dist), (x .- data) ./ h)
    cumulative(h, data, x) = h .* Distributions.cdf.(Ref(dist), (x .- data) ./ h)
    Dict(PDF => density, CDF => cumulative)
end
