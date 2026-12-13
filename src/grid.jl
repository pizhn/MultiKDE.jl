"""
    pdf_grid(kde::KDEMulti, axes...)

Precompute the exact product-kernel sum on a Cartesian grid. Each axis is
a vector or range. The returned array uses the same scale as `pdf` and has
one dimension per axis, in argument order.
"""
function pdf_grid(kde::KDEMulti, axes::AbstractVector...)
    length(axes) == length(kde.dims) ||
        throw(DimensionMismatch("expected $(length(kde.dims)) grid axes"))
    any(isempty, axes) && throw(ArgumentError("grid axes must be nonempty"))
    # Cache each one-dimensional evaluation once, including for mixed grids.
    factors = map(eachindex(axes)) do i
        component = kde.KDEs[i]
        scale = kernel_scale(component)
        map(axes[i]) do x
            pdf(component, encode_coordinate(kde, i, x)) ./ scale
        end
    end
    map(grid_sum, Iterators.product(factors...))
end

# A function barrier keeps the inner sum specialized on the vectors' types.
function grid_sum(columns)
    sum(j -> prod(column -> column[j], columns), eachindex(first(columns)))
end
