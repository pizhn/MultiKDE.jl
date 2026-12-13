default_kernels(dim::ContinuousDim) = isnothing(dim.kernel) ? gaussian_kernel : distribution_kernels(dim.kernel)
default_kernels(::CategoricalDim) = wang_ryzin_kernel
default_kernels(::UnorderedCategoricalDim) = aitchison_aitken_kernel

"""
    KDEUniv(dim, bandwidth, observations)

Fit a one-dimensional kernel estimator to a vector of numeric observations.
Use `pdf(kde, x; keep_all=false)` to average the kernel contributions.
"""
Base.@kwdef mutable struct KDEUniv
    type::DimensionType
    bandwidth::Real
    data::Vector
    kernel::Dict
end

function validate_bandwidth(::ContinuousDim, h)
    isfinite(h) && h > 0 || throw(ArgumentError("continuous bandwidth must be finite and positive"))
end

function validate_bandwidth(dim::Union{CategoricalDim, UnorderedCategoricalDim}, h)
    dim.level > 0 || throw(ArgumentError("the number of levels must be positive"))
    0 <= h <= 1 || throw(ArgumentError("categorical bandwidth must be in [0, 1]"))
end

function KDEUniv(dim::DimensionType, bandwidth::Real, data::Vector)
    isempty(data) && throw(ArgumentError("at least one observation is required"))
    validate_bandwidth(dim, bandwidth)
    if dim isa UnorderedCategoricalDim && length(unique(data)) > dim.level
        throw(ArgumentError("more distinct observations than declared levels"))
    end
    KDEUniv(dim, bandwidth, data, default_kernels(dim))
end

# Accept the function argument used before the CDF API was added in PR #13.
function KDEUniv(dim::DimensionType, bandwidth::Real, data::Vector, kernel::Function)
    kde = KDEUniv(dim, bandwidth, data)
    if kernel !== kde.kernel[PDF]
        kde.kernel = Dict(PDF => kernel)
    end
    kde
end

# Only continuous coordinates have a bandwidth Jacobian.
kernel_scale(kde::KDEUniv) = kde.type isa ContinuousDim ? kde.bandwidth : 1

kernel_values(kernel, kde, x) = kernel(kde.bandwidth, kde.data, x)
function kernel_values(kernel::Union{typeof(aitchison_aitken), typeof(aitchison_aitken_cdf)}, kde, x)
    kernel(kde.bandwidth, kde.data, x; num_levels=kde.type.level)
end

function pdf(kde::KDEUniv, x::Real; pdf_type::PDF_TYPE=PDF, keep_all=true)
    values = kernel_values(kde.kernel[pdf_type], kde, x)
    keep_all ? values : mean(values) / kernel_scale(kde)
end

function cdf(kde::KDEUniv, x::Real; keep_all=true)
    pdf(kde, x; pdf_type=CDF, keep_all=keep_all)
end

"""
    KDEMulti(dims, [bandwidths,] observations[, candidates])

Fit a product kernel estimator. Supply one vector per observation or a
dimensions-by-observations matrix. For nonnumeric unordered labels, supply
a dictionary keyed by dimension or a tuple with one entry per dimension.
Use `nothing` for tuple entries that need no mapping.
"""
Base.@kwdef mutable struct KDEMulti
    dims::Vector
    KDEs::Vector{KDEUniv}
    observations::Vector  # one encoded vector per dimension
    mat_observations::Matrix
    mapped::Vector{Bool}
    unordered_to_index::Dict{KDEUniv, Dict{Any, Int}}
    index_to_unordered::Dict{KDEUniv, Dict{Int, Any}}
end

const Observations = Union{Vector, Matrix}
const Candidates = Union{AbstractDict, Tuple, Nothing}

KDEMulti(dims::Vector, data::Observations) = KDEMulti(dims, nothing, data, nothing)
KDEMulti(dims::Vector, bws::Union{Vector, Nothing}, data::Observations) = KDEMulti(dims, bws, data, nothing)
KDEMulti(dims::Vector, data::Observations, candidates::Candidates) = KDEMulti(dims, nothing, data, candidates)

# Normalize every candidate format before fitting individual dimensions.
get_dict_candidates(dims, ::Nothing) = Dict{Int, Vector}()

function get_dict_candidates(dims::AbstractVector, candidates::Tuple)
    length(dims) == length(candidates) ||
        throw(DimensionMismatch("expected one candidate entry per dimension"))
    Dict(i => candidates[i] for i in eachindex(dims)
         if dims[i] isa UnorderedCategoricalDim && !isnothing(candidates[i]))
end

function get_dict_candidates(dims::AbstractVector, candidates::AbstractDict)
    for i in keys(candidates)
        i isa Integer && checkbounds(Bool, dims, i) && dims[i] isa UnorderedCategoricalDim ||
            throw(ArgumentError("candidate key $i must refer to an unordered dimension"))
    end
    candidates
end

function encode_observations(dim, values, ::Nothing, i)
    all(v -> v isa Real, values) ||
        throw(ArgumentError("nonnumeric values in dimension $i require unordered candidates"))
    values, nothing
end

function encode_observations(dim, values, labels, i)
    labels isa AbstractVector && length(labels) == dim.level ||
        throw(ArgumentError("expected $(dim.level) candidate labels for dimension $i"))
    indices = Dict{Any, Int}(label => j for (j, label) in enumerate(labels))
    length(indices) == dim.level || throw(ArgumentError("duplicate labels in dimension $i"))
    codes = map(values) do v
        get(indices, v) do
            throw(ArgumentError("observed label missing from candidates for dimension $i"))
        end
    end
    codes, indices
end

function KDEMulti(dims::Vector, bws::Union{Vector, Nothing}, data::Vector, candidates::Candidates)
    isempty(data) && throw(ArgumentError("at least one observation is required"))
    all(x -> length(x) == length(dims), data) ||
        throw(DimensionMismatch("each observation must have one value per dimension"))
    KDEMulti(dims, bws, hcat(data...), candidates)
end

function KDEMulti(dims::Vector, bws::Union{Vector, Nothing}, data::Matrix, candidates::Candidates)
    d, n = size(data)
    d > 0 && n > 0 || throw(ArgumentError("at least one dimension and observation are required"))
    d == length(dims) || throw(DimensionMismatch("expected $d dimensions"))
    isnothing(bws) || length(bws) == d || throw(DimensionMismatch("expected $d bandwidths"))
    labels = get_dict_candidates(dims, candidates)
    kdes = Vector{KDEUniv}(undef, d)
    forward = Dict{KDEUniv, Dict{Any, Int}}()
    reverse = Dict{KDEUniv, Dict{Int, Any}}()
    for (i, dim) in enumerate(dims)
        values, indices = encode_observations(dim, data[i, :], get(labels, i, nothing), i)
        bw = isnothing(bws) ? default_bandwidth(dim, values, d) : bws[i]
        component = KDEUniv(dim, bw, values)
        kdes[i] = component
        if !isnothing(indices)
            forward[component] = indices
            reverse[component] = Dict(j => label for (label, j) in indices)
        end
    end
    mapped = [haskey(forward, component) for component in kdes]
    KDEMulti(dims, kdes, [component.data for component in kdes], data, mapped, forward, reverse)
end

function encode_coordinate(kde::KDEMulti, i, value)
    kde.mapped[i] ? kde.unordered_to_index[kde.KDEs[i]][value] : value
end

# Normal reference rule for continuous data. Category codes have no intrinsic scale.
default_bandwidth(::ContinuousDim, values, d) = 1.06 * std(values) * length(values)^(-1 / (4 + d))
default_bandwidth(::Union{CategoricalDim, UnorderedCategoricalDim}, values, d) = 0.0

# GPKE and kernel code refers to Nonparametric part of ['statsmodels'](https://github.com/statsmodels/statsmodels)
# 
# Copyright of statsmodels: 
# 
#     Copyright (C) 2006, Jonathan E. Taylor
#     All rights reserved.
#     
#     Copyright (c) 2006-2008 Scipy Developers.
#     All rights reserved.
#     
#     Copyright (c) 2009-2018 statsmodels Developers.
#     All rights reserved.

# The Gaussian method can reuse the accumulator. Other kernels can promote
# its element type, for example when differentiating a mixed query.
kernel_product(products, kernel, kde, x) = products .* kernel_values(kernel, kde, x)
kernel_product(products, ::typeof(gaussian), kde, x) = gaussian_product(products, kde.bandwidth, kde.data, x)

function gpke(kde::KDEMulti, x::AbstractVector, pdf_type::PDF_TYPE)
    length(x) == length(kde.dims) || throw(DimensionMismatch("expected $(length(kde.dims)) coordinates"))
    products = 1
    scale = 1
    for (i, component) in enumerate(kde.KDEs)
        value = encode_coordinate(kde, i, x[i])
        products = kernel_product(products, component.kernel[pdf_type], component, value)
        scale *= kernel_scale(component)
    end
    sum(products) / scale
end

"""
    pdf(kde::KDEMulti, x)

Sum product-kernel contributions at one point. Divide by the number of
observations to obtain the sample average.
"""
pdf(kde::KDEMulti, x::AbstractVector; pdf_type::PDF_TYPE=PDF) = gpke(kde, x, pdf_type)
cdf(kde::KDEMulti, x::AbstractVector) = gpke(kde, x, CDF)
