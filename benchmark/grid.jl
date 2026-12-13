using MultiKDE
function grid_eval(kde, grid, threaded)
    result = zeros(size(grid))
    if threaded
        Threads.@threads for i in eachindex(grid)
            result[i] = MultiKDE.pdf(kde, grid[i])
        end
    else
        for i in eachindex(grid)
            result[i] = MultiKDE.pdf(kde, grid[i])
        end
    end
    result
end
function main()
    data = [[sin(i), cos(i), i / 1000] for i in 1:1000]
    kde = KDEMulti(fill(ContinuousDim(), 3), fill(0.3, 3), data)
    xs = range(-1, 1; length=50)
    ys = range(-1, 1; length=40)
    zs = range(0, 1; length=5)
    grid = [[x, y, z] for x in xs, y in ys, z in zs]

    # Compile on a small subset before measuring the same 10,000 points.
    grid_eval(kde, grid[1:2, 1:2, 1:2], false)
    grid_eval(kde, grid[1:2, 1:2, 1:2], true)
    pdf_grid(kde, xs[1:2], ys[1:2], zs[1:2])
    @show VERSION Threads.nthreads()
    @show @allocated MultiKDE.pdf(kde, first(grid))
    print("Serial    ")
    serial = @time grid_eval(kde, grid, false)
    print("Threaded  ")
    threaded = @time grid_eval(kde, grid, true)
    print("Grid      ")
    cached = @time pdf_grid(kde, xs, ys, zs)
    @assert serial == threaded
    @assert all(serial .≈ cached)
end

main()
