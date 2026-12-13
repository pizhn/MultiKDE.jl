# From the repository root, run
# julia --project=test/visual -e 'using Pkg; Pkg.develop(path="."); include("test/visual/runtests.jl")'
using Test, MultiKDE, Distributions, Random

include("../fixtures.jl")
include("../plots.jl")
include("../readme.jl")
