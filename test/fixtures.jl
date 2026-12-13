# Keep the original mixed label set, including Julia types as category labels.
const unordered_objs = Any[Vector{Int}, Vector{Float64}, Vector{Array}, Vector{Vector},
                           Vector{Pair}, Vector{ErrorException}, Vector{Tuple}, (1:10)...]
const categorical_level = 10
const unordered_level = length(unordered_objs)
const num_obs = 20
const test_dims = [ContinuousDim(), CategoricalDim(categorical_level),
                   UnorderedCategoricalDim(unordered_level)]

gen_data(rng, ::ContinuousDim) = rand(rng, Uniform(0, 200))
gen_data(rng, dim::CategoricalDim) = rand(rng, 1:dim.level)
gen_data(rng, ::UnorderedCategoricalDim) = rand(rng, unordered_objs)

function gen_batch_data(dim, n, rng)
    # Univariate and plot fixtures use the original numeric encoding.
    map(1:n) do _
        value = gen_data(rng, dim)
        value isa Real ? value : findfirst(isequal(value), unordered_objs)
    end
end

isolated(x, values) = all(v -> v == x || abs(v - x) > 2, values)
