using Oceananigans
using Statistics
using Plots

function load_case(case, B::Symbol; norm=1.0)
    return (
        u = FieldTimeSeries("$(case).jld2", "u"),
        v = FieldTimeSeries("$(case).jld2", "v"),
        w = FieldTimeSeries("$(case).jld2", "w"),
        b = Array(FieldTimeSeries("$(case).jld2", "$B")) * norm
    )
end

function plot_error(case1, case2, title, filename; fixed_step=false)
    times1 = case1.u.times;
    times2 = case2.u.times;
    @assert times1 ≈ times2 "Time points in the two simulations do not match."

    # w is defined on the staggered grid, with points 1 and Nz being zero-value BCs
    # u and v on their staggered grids are periodic, and thus not zero.
    b_err = (case2.b .- case1.b) ./ case1.b;
    u_err = (case2.u .- case1.u) ./ case1.u;
    v_err = (case2.v .- case1.v) ./ case1.v;
    w_err = (case2.w[:, :, 2:63, :] .- case1.w[:, :, 2:63, :]) ./ case1.w[:, :, 2:63, :];

    # b_min = vec(minimum(abs, b_err, dims=(1, 2, 3)));
    b_avg = vec(mean(abs, b_err, dims=(1, 2, 3)));
    b_max = vec(maximum(abs, b_err, dims=(1, 2, 3)));

    b_avg[isnan.(b_avg)] .= 0.0
    b_max[isnan.(b_max)] .= 0.0

    # u_min = vec(minimum(abs, u_err, dims=(1, 2, 3)));
    u_avg = vec(mean(abs, u_err, dims=(1, 2, 3)));
    u_max = vec(maximum(abs, u_err, dims=(1, 2, 3)));

    # v_min = vec(minimum(abs, v_err, dims=(1, 2, 3)));
    v_avg = vec(mean(abs, v_err, dims=(1, 2, 3)));
    v_max = vec(maximum(abs, v_err, dims=(1, 2, 3)));

    # w_min = vec(minimum(abs, w_err, dims=(1, 2, 3)));
    w_avg = vec(mean(abs, w_err, dims=(1, 2, 3)));
    w_max = vec(maximum(abs, w_err, dims=(1, 2, 3)));

    yscale = :log10
    
    y_max = maximum(maximum, [b_max, u_max, v_max, w_max])
    y_min = minimum(minimum, [b_avg[2:end], u_avg[2:end], v_avg[2:end], w_avg[2:end]])
    
    ytlo = floor(log10(y_min))
    ythi = ceil(log10(y_max))
    ylims = 10.0 .^(ytlo, ythi)

    if ytlo == -Inf
        @info "$title\n has zero maximum error in all fields!"
        yscale = :identity
        yticks = :auto 
        legend = :topright
    else
        yticks = 10.0 .^ (Int(ytlo) + 1 : 2 : Int(ythi) - 1)
    end

    if !fixed_step
        t = times1 / 3600.0
        xlabel = "time (hours)"
        legend = :best
    else
        t = 0:10
        xlabel = "Iterations"
        legend = :best
    end

    dpi = 300
    figsize = Int.((2.0, 1.75) .* dpi)

    plot(t, u_max; color=:blue, linestyle=:solid, linewidth=1.5, marker=:none, label="u max",
        title, xlabel, ylabel="Pointwise Abs Rel Error", legend, 
        yscale, ylims, yticks, minorgrid=false, size=figsize, dpi)
    
    plot!(t, u_avg; color=:blue, linestyle=:dash, linewidth=2, marker=:none, label="u avg")
    plot!(t, v_max; color=:purple, linestyle=:solid, linewidth=1.5, marker=:none, label="v max")
    plot!(t, v_avg; color=:purple, linestyle=:dash, linewidth=2, marker=:none, label="v avg")
    plot!(t, w_max; color=:green, linestyle=:solid, linewidth=1.5, marker=:none, label="w max")
    plot!(t, w_avg; color=:green, linestyle=:dash, linewidth=2, marker=:none, label="w avg")
    plot!(t, b_max; color=:red, linestyle=:solid, linewidth=1.5, marker=:none, label="b max")
    plot!(t, b_avg; color=:red, linestyle=:dash, linewidth=2, marker=:none, label="b avg")
    savefig(filename)
end
