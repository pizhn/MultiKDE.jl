# Multivariate Lazy Kernel Density Estimator ====================================================================

module MultiKDE

export KDEMulti, KDEUniv, pdf, gpke, pdf_grid
export DimensionType, ContinuousDim, CategoricalDim, UnorderedCategoricalDim

using Distributions, SpecialFunctions, Random

abstract type DimensionType end

"""A continuous coordinate with an optional standardized Distributions.jl kernel."""
struct ContinuousDim <: DimensionType
    kernel::Union{Nothing, ContinuousUnivariateDistribution}
end
ContinuousDim() = ContinuousDim(nothing)

"""An ordered integer coordinate with a Wang–Ryzin kernel."""
struct CategoricalDim <: DimensionType
    level::Int
end

"""An unordered coordinate with the declared number of possible labels."""
struct UnorderedCategoricalDim <: DimensionType
    level::Int
end

include("kernel.jl")
include("kde.jl")
include("sampling.jl")
include("grid.jl")

end
