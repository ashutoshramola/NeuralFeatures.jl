# Convolution and pooling. Our weights follow PyTorch's cross-correlation, `flipped=true` in NNlib.

function conv_reference(x, w, b; relu=false, conv=NNlib.conv, flipped=true, stride, padding, dilation)
    run(x, w) = conv(x, w; stride, pad=padding, dilation, flipped)
    taps = length(w) ÷ size(w, 4)
    shift = b === nothing ? 0.0 : reshape(f64(b), 1, 1, :, 1)
    y = run(f64(x), f64(w)) .+ shift
    return relu ? NNlib.relu.(y) : y, γ(taps + 2) .* (run(abs.(f64(x)), abs.(f64(w))) .+ abs.(shift))
end

function conv_ours(x, w, b; relu=false, tile=256, stride, padding, dilation)
    dims = NF.conv2d_out_size(size(x, 1), size(x, 2), size(w, 1), size(w, 2); stride, padding, dilation)
    out = fill(NaN32, dims..., size(w, 4), size(x, 4))
    return NF.conv2d!(out, x, w, b, Float32[]; stride, padding, dilation, relu, tile_positions=tile)
end

function depthwise_ours(x, w, b; relu=false, stride, padding, dilation)
    dims = NF.conv2d_out_size(size(x, 1), size(x, 2), size(w, 1), size(w, 2); stride, padding, dilation)
    return NF.depthwise_conv2d!(fill(NaN32, dims..., size(x, 3), size(x, 4)), x, w, b; stride, padding, dilation, relu)
end

function pool_ours(pool!, x, kernel, stride, padding; kw...)
    dims = NF.conv2d_out_size(size(x, 1), size(x, 2), kernel...; stride, padding)
    return pool!(fill(NaN32, dims..., size(x, 3), size(x, 4)), x; kernel, stride, padding, kw...)
end

maxpool_reference(x, kernel, stride, padding) = NNlib.maxpool(f64(x), kernel; stride, pad=padding), 0.0

function meanpool_reference(x, kernel, stride, padding, count_include_pad)
    run(x) = NNlib.meanpool(x, kernel; stride, pad=padding, count_include_pad)
    return run(f64(x)), γ(prod(kernel) + 2) .* run(abs.(f64(x)))
end

# Interpolation. NNlib's resizes take `align_corners` like PyTorch. Its `grid_sample` is always
# aligned, bilinear and zero-padded, so our unaligned grids are first moved to the same pixels.

linear_tolerance(x, W, H) = (2 * 3U * (W + H + 6) + 12U) * maximum(abs, x)
cubic_tolerance(x, W, H) = (6 * 3U * (W + H + 6) + 305U) * maximum(abs, x)

bilinear_reference(x, dims; align_corners) =
    NNlib.upsample_bilinear(f64(x); size=dims, align_corners), linear_tolerance(x, size(x, 1), size(x, 2))
bicubic_reference(x, dims; antialias=false) =
    NNlib.upsample_bicubic(f64(x); size=dims, align_corners=false, antialias), cubic_tolerance(x, size(x, 1), size(x, 2))

# Zero-based pixel coordinate of a normalized one.
pixel(g, n, align_corners) = align_corners ? (g + 1) / 2 * (n - 1) : ((g + 1) * n - 1) / 2

function grid_reference(x, grid, b; align_corners)
    W, H, C, _ = size(x)
    g = f64(grid)
    if !align_corners
        g[1, :] .= 2 .* pixel.(g[1, :], W, false) ./ (W - 1) .- 1
        g[2, :] .= 2 .* pixel.(g[2, :], H, false) ./ (H - 1) .- 1
    end
    y = NNlib.grid_sample(f64(x[:, :, :, b:b]), reshape(g, 2, :, 1, 1); padding_mode=:zeros)
    return permutedims(reshape(y, :, C)), linear_tolerance(x, W, H)
end

function grid_ours(x, grid, b; kw...)
    return NF.grid_sample_2d!(fill(NaN32, size(x, 3), size(grid, 2)), x, grid, b; kw...)
end

# INDEPENDENT REFERENCE, no package: a slow Float64 sum over the taps around (u, v), for what
# NNlib lacks. That is explicit scales, bicubic and nearest sampling, and unaligned one-pixel axes.
# Outside the image, taps repeat the edge (resizing) or count as zero (sampling).
linear_weight(s) = max(1 - abs(s), 0.0)
function cubic_weight(s)
    s = abs(s)
    return s < 1 ? 5 / 4 * s^3 - 9 / 4 * s^2 + 1 : s < 2 ? -3 / 4 * (s - 1) * (s - 2)^2 : 0.0
end

function slow_sample(x, u, v, c, b, weight, edge)
    W, H = size(x, 1), size(x, 2)
    total = 0.0
    for iy in (floor(Int, v) - 1):(floor(Int, v) + 2), ix in (floor(Int, u) - 1):(floor(Int, u) + 2)
        edge === :zero && !(0 <= ix < W && 0 <= iy < H) && continue
        total += weight(u - ix) * weight(v - iy) * x[clamp(ix, 0, W - 1) + 1, clamp(iy, 0, H - 1) + 1, c, b]
    end
    return total
end

function slow_resize(x, (Wout, Hout), sx, sy, weight)
    W, H, C, B = size(x)
    # Linear interpolation clamps the coordinate. For cubic, repeating the edge is enough.
    limit(u, n) = weight === linear_weight ? clamp(u, 0, n - 1) : u
    return [slow_sample(x, limit((ox - 0.5) / sx - 0.5, W), limit((oy - 0.5) / sy - 0.5, H), c, b, weight, :repeat)
            for ox in 1:Wout, oy in 1:Hout, c in 1:C, b in 1:B]
end

slow_grid(x, grid, b, weight; align_corners) =
    [slow_sample(x, pixel(Float64(grid[1, j]), size(x, 1), align_corners),
                 pixel(Float64(grid[2, j]), size(x, 2), align_corners), c, b, weight, :zero)
     for c in axes(x, 3), j in axes(grid, 2)]

# Normalization, activations and attention

function layernorm_reference(x, g, b, eps)
    d = size(x, 1)
    X, G, B = f64(x), f64(g), f64(b)
    z = NNlib.layernorm(ones(d), zeros(d), X; dims=1, eps)
    σ = sqrt.(sum(abs2, X .- sum(X; dims=1) ./ d; dims=1) ./ d .+ eps)
    e = γ(d + 1) .* sum(abs, X; dims=1) ./ d ./ σ
    tol = abs.(G) .* (e .+ abs.(z) .* (γ(d + 12) .+ e .^ 2)) .+ 2U .* (abs.(G .* z) .+ abs.(B))
    return NNlib.layernorm(G, B, X; dims=1, eps), tol
end

gelu_tolerance(x) = 3U .* abs.(f64(x)) .+ TINY

# Relative error of a softmax whose sum rounds `terms` times.
softmax_error(A, δ, terms) = 2 * (expm1(δ + 4U * A) + 2U) + γ(terms + 3)

function attention_reference(q, k, v, heads; scale=nothing, split=x -> reshape(f64(x), :, heads, size(x, 2)))
    Q, K, V = split(q), split(k), split(v)
    hd, nk = size(Q, 1), size(K, 3)
    s = something(scale, 1 / sqrt(hd))
    y = NNlib.scaled_dot_product_attention(Q, K, V; scale)
    spread = NNlib.scaled_dot_product_attention(Q, K, abs.(V); scale)
    tol = similar(y)
    for h in axes(Q, 2)
        # Largest sum of absolute products over the keys, for each query.
        A = s .* maximum(abs.(K[:, h, :])' * abs.(Q[:, h, :]); dims=1)
        rel = softmax_error.(A, γ(hd + 3) .* A, 0) .+ γ(nk + 1)
        tol[:, h, :] .= spread[:, h, :] .* rel .+ nk * TINY * maximum(abs, V)
    end
    return reshape(y, size(q)), reshape(tol, size(q))
end

function attention_ours(q, k, v, heads; tile=size(q, 2), kw...)
    return NF.sdpa!(fill(NaN32, size(q)), q, k, v, fill(NaN32, size(k, 2), tile); num_heads=heads, kw...)
end

function attention_softmax(scores, scale)
    p = copy(scores)
    NF._attention_softmax!(p, size(p, 1), size(p, 2), scale)
    return p
end

# LoFTR's dual softmax, with the similarities it is computed from.
function loftr_ours(a, b, grid_a, grid_b; temperature=0.1f0)
    La, Lb = prod(grid_a), prod(grid_b)
    conf, sim, rows, cols = zeros(Float32, La, Lb), zeros(Float32, La, Lb), zeros(Float32, La), zeros(Float32, Lb)
    NF.loftr_dual_softmax_match!(zeros(Int32, La), zeros(Int32, La), zeros(Float32, La), conf, sim, rows, cols,
                                 a, b, grid_a..., grid_b...; temperature, threshold=0.0f0, border_rm=0)
    return conf, rows, cols
end

function loftr_reference(a, b)
    D = size(a, 1)
    scale = 1 / (D * Float64(0.1f0))
    sim = scale .* (f64(a)' * f64(b))
    p, q = NNlib.softmax(sim; dims=1), NNlib.softmax(sim; dims=2)
    δ = γ(D + 2) * scale * maximum(abs.(f64(a))' * abs.(f64(b)))
    rounded(terms) = 1 + softmax_error(maximum(abs, sim), δ, terms)
    return p .* q, p .* q .* (rounded(size(sim, 1)) * rounded(size(sim, 2)) * (1 + U) - 1) .+ TINY
end

# LightGlue's log assignment is a dual log softmax plus matchability. Each of its log sums takes
# 4 roundings a term and 3 of the largest score, its log sigmoids and additions the rest.
function lightglue_ours(sim, za, zb)
    m, n = size(sim)
    return NF.lightglue_log_assignment!(fill(NaN32, m + 1, n + 1), sim, za, zb, zeros(Float32, m), zeros(Float32, n))
end

function lightglue_reference(sim, za, zb)
    m, n = size(sim)
    S, a, b = f64(sim), f64(za), f64(zb)
    y = zeros(m + 1, n + 1)
    y[1:m, 1:n] .= NNlib.logsoftmax(S; dims=1) .+ NNlib.logsoftmax(S; dims=2) .+ NNlib.logsigmoid.(a) .+ NNlib.logsigmoid.(b)'
    y[1:m, n + 1] .= NNlib.logsigmoid.(.-a)
    y[m + 1, 1:n] .= NNlib.logsigmoid.(.-b)
    A, Z = maximum(abs, S), max(maximum(abs, a), maximum(abs, b))
    return y, U * (4 * (m + n) + 18A + 12 * log(max(m, n)) + 6Z + 20)
end

# XFeat's keypoint softmax drops the last of 65 channels and spreads the others over 8x8 pixels.
function heatmap_ours(logits)
    W, H, _, B = size(logits)
    return NF.unpack_keypoint_heatmap!(fill(NaN32, 8W, 8H, 1, B), logits)
end

function heatmap_reference(logits)
    p = NNlib.pixel_shuffle(NNlib.softmax(f64(logits); dims=3)[:, :, 1:64, :], 8)
    return p, p .* softmax_error(maximum(abs, logits), 0.0, 65) .+ TINY
end

normal(rng, dims...) = randn(rng, Float32, dims...)

@testset "Operators against NNlib" begin
    @testset "Convolution" begin
        rng = Xoshiro(1)
        cases = [  # input size, channels out, kernel, stride, padding, dilation
            ((1, 1, 1, 1), 1, (1, 1), (1, 1), (0, 0), (1, 1)),
            ((5, 7, 3, 2), 4, (1, 1), (1, 1), (0, 0), (1, 1)),
            ((40, 30, 16, 1), 24, (1, 1), (1, 1), (0, 0), (1, 1)),
            ((5, 7, 3, 2), 4, (1, 1), (2, 3), (1, 0), (1, 1)),
            ((33, 24, 1, 1), 16, (7, 7), (2, 2), (3, 3), (1, 1)),   # LoFTR stem
            ((7, 5, 2, 2), 3, (3, 2), (2, 1), (1, 2), (2, 2)),
            ((9, 9, 2, 1), 3, (3, 3), (1, 1), (0, 0), (1, 1)),
            ((9, 8, 2, 1), 3, (3, 3), (3, 3), (1, 1), (2, 2)),
            ((4, 3, 2, 1), 2, (6, 5), (1, 1), (1, 1), (1, 1)),      # one output position
            ((8, 6, 2, 1), 2, (2, 1), (4, 5), (0, 0), (1, 1)),      # stride beyond the kernel
        ]
        # The direct 3x3 paths, for every small border shape and for sizes that use the threads.
        # Four output channels at a time have their own path at stride 2.
        for s in (1, 2), Cout in (3, 4), W in 1:6, H in 1:4
            push!(cases, ((W, H, 2, 2), Cout, (3, 3), (s, s), (1, 1), (1, 1)))
        end
        for s in (1, 2), Cout in (6, 16)
            push!(cases, ((61, 48, 16, 1), Cout, (3, 3), (s, s), (1, 1), (1, 1)))
        end
        while length(cases) < 200
            W, H, KW, KH = rand(rng, 1:12), rand(rng, 1:12), rand(rng, 1:5), rand(rng, 1:5)
            stride, dilation = Tuple(rand(rng, 1:3, 2)), Tuple(rand(rng, 1:3, 2))
            padding = Tuple(rand(rng, 0:3, 2))
            all((W, H) .+ 2 .* padding .> dilation .* ((KW, KH) .- 1)) || continue
            push!(cases, ((W, H, rand(rng, 1:4), rand(rng, 1:2)), rand(rng, 1:5), (KW, KH), stride, padding, dilation))
        end
        for (dims, Cout, kernel, stride, padding, dilation) in cases
            x, w, shift = normal(rng, dims...), normal(rng, kernel..., dims[3], Cout), normal(rng, Cout)
            for b in (nothing, shift), relu in (false, true)
                geometry = (; stride, padding, dilation)
                tile = rand(rng, (1, 7, 256))
                @test agrees("conv2d!", conv_ours(x, w, b; relu, tile, geometry...),
                             conv_reference(x, w, b; relu, geometry...); dims, Cout, kernel, geometry, tile)
            end
        end
    end

    @testset "Depthwise convolution" begin
        rng = Xoshiro(2)
        cases = [((W, H, 2, 2), (5, 5), (1, 1), (2, 2), (1, 1)) for W in 1:7 for H in (1, 2, 5)]
        append!(cases, [((40, 30, 8, 1), (5, 5), (1, 1), (2, 2), (1, 1)),
                        ((40, 30, 8, 1), (3, 3), (1, 1), (1, 1), (1, 1)),
                        ((9, 8, 3, 2), (3, 2), (2, 3), (1, 2), (2, 1)),
                        ((9, 8, 1, 1), (1, 1), (1, 1), (0, 0), (1, 1)),
                        ((9, 8, 3, 1), (5, 5), (1, 1), (4, 4), (2, 2))])
        for (dims, kernel, stride, padding, dilation) in cases
            x, w, shift = normal(rng, dims...), normal(rng, kernel..., 1, dims[3]), normal(rng, dims[3])
            for b in (nothing, shift), relu in (false, true)
                geometry = (; stride, padding, dilation)
                @test agrees("depthwise_conv2d!", depthwise_ours(x, w, b; relu, geometry...),
                             conv_reference(x, w, b; relu, conv=NNlib.depthwiseconv, geometry...); dims, kernel, geometry)
            end
        end
    end

    @testset "Pooling" begin
        rng = Xoshiro(3)
        cases = [((W, H, 2, 2), (5, 5), (1, 1), (2, 2)) for W in 1:6 for H in 1:6]  # separable path
        append!(cases, [((64, 65, 4, 1), (5, 5), (1, 1), (2, 2)), ((8, 6, 2, 2), (2, 2), (2, 2), (0, 0)),
                        ((9, 7, 2, 1), (3, 3), (2, 2), (1, 1)), ((9, 7, 2, 1), (4, 3), (4, 3), (0, 0)),
                        ((9, 7, 2, 1), (3, 2), (2, 3), (1, 1)), ((5, 5, 1, 1), (5, 5), (1, 1), (0, 0)),
                        ((6, 6, 1, 1), (1, 1), (3, 2), (0, 0))])
        # A negative image shows whether padding counts as zero.
        for (dims, kernel, stride, padding) in cases, x in (normal(rng, dims...), -1 .- rand(rng, Float32, dims...))
            @test agrees("maxpool2d!", pool_ours(NF.maxpool2d!, x, kernel, stride, padding),
                         maxpool_reference(x, kernel, stride, padding); dims, kernel, stride, padding)
            for count_include_pad in (false, true)
                @test agrees("avgpool2d!", pool_ours(NF.avgpool2d!, x, kernel, stride, padding; count_include_pad),
                             meanpool_reference(x, kernel, stride, padding, count_include_pad);
                             dims, kernel, stride, padding, count_include_pad)
            end
        end
        # INDEPENDENT REFERENCE: PyTorch propagates NaN and keeps -Inf. NNlib's CPU maxpool skips
        # NaN and starts at the lowest finite number.
        x = fill(-Inf32, 7, 6, 1, 1)
        x[2, 2], x[6, 5] = NaN32, 1.0f0
        for (kernel, stride, padding) in (((5, 5), (1, 1), (2, 2)), ((2, 2), (2, 2), (0, 0)))
            out = pool_ours(NF.maxpool2d!, x, kernel, stride, padding)
            for I in CartesianIndices(out)
                window(i, d) = max(1, (I[i] - 1) * stride[i] - padding[i] + 1):min(d, (I[i] - 1) * stride[i] - padding[i] + kernel[i])
                @test isequal(out[I], maximum(x[window(1, 7), window(2, 6), 1, 1]))
            end
        end
    end

    @testset "Resizing" begin
        rng = Xoshiro(4)
        sizes = [((7, 5, 2, 2), (4, 9)), ((7, 5, 2, 2), (14, 10)), ((7, 5, 2, 2), (7, 3)), ((7, 5, 2, 2), (3, 5)),
                 ((7, 5, 2, 2), (1, 1)), ((1, 1, 2, 1), (4, 3)), ((1, 6, 1, 1), (5, 1)), ((2, 2, 1, 1), (9, 9)),
                 ((6, 4, 1, 1), (6, 4)), ((40, 30, 4, 1), (80, 60)), ((80, 60, 4, 2), (55, 47))]
        for (dims, target) in sizes
            x = normal(rng, dims...)
            out() = fill(NaN32, target..., dims[3], dims[4])
            for align_corners in (false, true)
                @test agrees("resize_bilinear!", NF.resize_bilinear!(out(), x; align_corners),
                             bilinear_reference(x, target; align_corners); dims, target, align_corners)
            end
            @test agrees("resize_bicubic!", NF.resize_bicubic!(out(), x), bicubic_reference(x, target); dims, target)
            sx, sy = (target .+ 0.1) ./ dims[1:2]  # DINO's position embeddings are resized like this
            @test agrees("resize_bicubic! scale (slow)", NF.resize_bicubic!(out(), x; scale_x=sx, scale_y=sy),
                         (slow_resize(x, target, sx, sy, cubic_weight), cubic_tolerance(x, dims[1], dims[2])); dims, target)
            sx, sy = Float32(sx), Float32(sy)
            @test agrees("resize_bilinear! scale (slow)", NF.resize_bilinear!(out(), x; scale_x=sx, scale_y=sy),
                         (slow_resize(x, target, Float64(sx), Float64(sy), linear_weight),
                          linear_tolerance(x, dims[1], dims[2])); dims, target)
        end
    end

    @testset "Grid sampling" begin
        rng = Xoshiro(5)
        for dims in ((7, 5, 3, 2), (2, 2, 1, 1), (40, 30, 4, 1), (1, 1, 2, 1), (1, 6, 2, 1), (6, 1, 2, 1))
            x = normal(rng, dims...)
            edges = Float32[-1 1 -1 1 0 -1.5 3 0; -1 -1 1 1 0 0 0 -40]
            grid = hcat(edges, 2.6f0 .* rand(rng, Float32, 2, 60) .- 1.3f0)
            for b in 1:dims[4], align_corners in (false, true)
                case = (; dims, b, align_corners)
                ours = grid_ours(x, grid, b; align_corners)
                if align_corners || min(dims[1], dims[2]) > 1
                    ref = grid_reference(x, grid, b; align_corners)
                    @test agrees("grid_sample_2d! bilinear", ours, ref; case...)
                    # The slow reference has to match NNlib where both exist.
                    @test misfit(slow_grid(x, grid, b, linear_weight; align_corners), ref[1], 1e-11) <= 1
                end
                @test agrees("grid_sample_2d! bilinear (slow)", ours,
                             (slow_grid(x, grid, b, linear_weight; align_corners), linear_tolerance(x, dims[1], dims[2])); case...)
                @test agrees("grid_sample_2d! bicubic (slow)", grid_ours(x, grid, b; mode=:bicubic, align_corners),
                             (slow_grid(x, grid, b, cubic_weight; align_corners), cubic_tolerance(x, dims[1], dims[2])); case...)
            end
        end
        # On axes of 8 and 16 pixels and a grid in steps of 1/32, unaligned coordinates are exact
        # in Float32. So the pixel must match even on ties, which go to the even one as in PyTorch.
        x = normal(rng, 8, 16, 2, 1)
        grid = Float32.(rand(rng, -40:40, 2, 400) .// 32)
        nearest = map(CartesianIndices((2, 400))) do I
            c, j = Tuple(I)
            ix, iy = round.(Int, pixel.(Float64.(grid[:, j]), (8, 16), false), RoundNearest)
            0 <= ix < 8 && 0 <= iy < 16 ? Float64(x[ix + 1, iy + 1, c, 1]) : 0.0
        end
        @test agrees("grid_sample_2d! nearest (slow)", grid_ours(x, grid, 1; mode=:nearest), (nearest, 0.0))
        @test size(grid_ours(x, zeros(Float32, 2, 0), 1)) == (2, 0)
    end

    @testset "Layer norm" begin
        rng = Xoshiro(6)
        for d in (1, 2, 5, 64, 256), n in (1, 17), eps in (1.0f-5, 1.0f-6), (spread, offset) in ((1, 0), (30, 100), (1e-3, 0), (0, 3))
            x = Float32(spread) .* normal(rng, d, n) .+ Float32(offset)
            g, b = normal(rng, d), normal(rng, d)
            ref, tol = layernorm_reference(x, g, b, eps)
            @test agrees("layernorm!", NF.layernorm!(similar(x), x, g, b; eps), (ref, tol); d, n, eps, spread, offset)
            # The slope of gelu is at most 1.13.
            @test agrees("layernorm_gelu!", NF.layernorm_gelu!(similar(x), x, g, b; eps),
                         (NNlib.gelu_erf.(ref), 1.13 .* tol .+ gelu_tolerance(ref)); d, n, eps, spread, offset)
        end
    end

    @testset "erf and gelu" begin
        positive = reinterpret(Float32, 0x00000000:0x00000fff:0x7f7fffff)
        x = vcat(positive, -positive)
        # Our approximation is good to Float64 precision, which 2^-10 of a rounding covers.
        @test agrees("erff", NF.erff.(x), (erf.(f64(x)), (1 + 2.0^-10) .* U .* abs.(erf.(f64(x))) .+ TINY))
        X = reshape(x, 2, :)
        @test agrees("gelu!", NF.gelu!(similar(X), X), (NNlib.gelu_erf.(f64(X)), gelu_tolerance(X)))
        special = Float32[Inf -Inf NaN 0.0 -0.0]
        @test isequal(NF.erff.(special), Float32.(erf.(f64(special))))
        @test isequal(NF.gelu!(similar(special), special), Float32.(NNlib.gelu_erf.(f64(special))))
    end

    @testset "Softmax" begin
        rng = Xoshiro(7)
        for (m, n) in ((1, 1), (1, 5), (7, 1), (13, 9), (300, 40)), spread in (1.0f0, 30.0f0, 400.0f0), scale in (1.0f0, 0.125f0)
            s = spread .* normal(rng, m, n)
            scaled = Float64(scale) .* f64(s)
            p = NNlib.softmax(scaled; dims=1)
            # Attention weights below the smallest normal Float32 are zero by design.
            tol = p .* softmax_error(maximum(abs, scaled), 0.0, 0) .+ floatmin(Float32)
            @test agrees("_attention_softmax!", attention_softmax(s, scale), (p, tol); m, n, spread, scale)
        end
        for (Wc, Hc, B) in ((1, 1, 1), (3, 2, 2), (20, 15, 1)), spread in (1.0f0, 30.0f0)
            logits = spread .* normal(rng, Wc, Hc, 65, B)
            @test agrees("unpack_keypoint_heatmap!", heatmap_ours(logits), heatmap_reference(logits); Wc, Hc, B, spread)
        end
        for (grid_a, grid_b, D) in (((1, 1), (1, 1), 1), ((5, 4), (4, 3), 8), ((1, 6), (7, 1), 16), ((16, 12), (15, 11), 64)),
            spread in (0.3f0, 3.0f0)
            a, b = spread .* normal(rng, D, prod(grid_a)), spread .* normal(rng, D, prod(grid_b))
            conf, rows, cols = loftr_ours(a, b, grid_a, grid_b)
            @test agrees("loftr_dual_softmax_match!", conf, loftr_reference(a, b); grid_a, grid_b, D, spread)
            @test rows == vec(maximum(conf; dims=2)) && cols == vec(maximum(conf; dims=1))
        end
        for (m, n) in ((1, 1), (1, 7), (6, 1), (12, 17), (150, 120)), spread in (1.0f0, 20.0f0)
            sim, za, zb = spread .* normal(rng, m, n), 3 .* normal(rng, m), 3 .* normal(rng, n)
            @test agrees("lightglue_log_assignment!", lightglue_ours(sim, za, zb), lightglue_reference(sim, za, zb); m, n, spread)
        end
    end

    @testset "Attention" begin
        # `scaled_dot_product_attention` takes (head size, heads, tokens), which `reshape` gives from our
        # (head size * heads, tokens). NNlib's `dot_product_attention` does the same but is deprecated.
        rng = Xoshiro(8)
        for (hd, heads, nq, nk) in ((1, 1, 1, 1), (8, 4, 13, 17), (2, 3, 9, 1), (16, 1, 1, 200), (64, 4, 50, 50), (7, 5, 40, 3)),
            tile in (1, 6, nq), scale in (nothing, 1.0f0), spread in (1.0f0, 4.0f0)
            q, k, v = spread .* normal(rng, hd * heads, nq), spread .* normal(rng, hd * heads, nk), normal(rng, hd * heads, nk)
            ours = scale === nothing ? attention_ours(q, k, v, heads; tile) : attention_ours(q, k, v, heads; tile, scale)
            @test agrees("sdpa!", ours, attention_reference(q, k, v, heads; scale); hd, heads, nq, nk, tile, scale, spread)
        end
        # INDEPENDENT REFERENCE: a sum over no keys is zero. NNlib has no result here.
        @test iszero(attention_ours(ones(Float32, 6, 4), zeros(Float32, 6, 0), zeros(Float32, 6, 0), 2))
    end
end

@testset "Comparisons can fail" begin
    rng = Xoshiro(9)
    nudged(x, i=1, by=1.0f-4) = (y = copy(x); y[i] = y[i] .+ by; y)
    x, w = normal(rng, 9, 8, 2, 1), normal(rng, 3, 3, 2, 4)
    for padding in ((0, 0), (1, 1)), s in (1, 2)
        geometry = (; stride=(s, s), padding, dilation=(1, 1))
        @test misfit(conv_ours(x, nudged(w), nothing; geometry...), conv_reference(x, w, nothing; geometry...)...) > 1
        @test misfit(conv_ours(x, w, nothing; geometry...), conv_reference(x, w, nothing; flipped=false, geometry...)...) > 1
    end
    geometry, dw = (; stride=(1, 1), padding=(2, 2), dilation=(1, 1)), normal(rng, 5, 5, 1, 2)
    @test misfit(depthwise_ours(x, nudged(dw), nothing; geometry...),
                 conv_reference(x, dw, nothing; conv=NNlib.depthwiseconv, geometry...)...) > 1
    pool = ((3, 3), (2, 2), (1, 1))
    @test misfit(nextfloat.(pool_ours(NF.maxpool2d!, x, pool...)), maxpool_reference(x, pool...)...) > 1
    @test misfit(pool_ours(NF.avgpool2d!, x, pool...; count_include_pad=true), meanpool_reference(x, pool..., false)...) > 1

    out() = zeros(Float32, 13, 11, 2, 1)
    @test misfit(NF.resize_bilinear!(out(), x; align_corners=true), bilinear_reference(x, (13, 11); align_corners=false)...) > 1
    @test misfit(NF.resize_bilinear!(out(), nudged(x)), bilinear_reference(x, (13, 11); align_corners=false)...) > 1
    @test misfit(NF.resize_bicubic!(out(), nudged(x, 1, 1.0f-3)), bicubic_reference(x, (13, 11))...) > 1
    @test misfit(NF.resize_bicubic!(out(), x), bicubic_reference(x, (13, 11); antialias=true)...) > 1  # a = -1/2
    grid = 2 .* rand(rng, Float32, 2, 30) .- 1
    @test misfit(grid_ours(x, grid, 1; align_corners=true), grid_reference(x, grid, 1; align_corners=false)...) > 1
    @test misfit(grid_ours(x, nudged(grid, 1:60), 1), grid_reference(x, grid, 1; align_corners=false)...) > 1

    t, g, b = normal(rng, 16, 5), normal(rng, 16), normal(rng, 16)
    @test misfit(NF.layernorm!(similar(t), t, g, b; eps=1.0f-6), layernorm_reference(t, g, b, 1.0f-5)...) > 1
    @test misfit(NF.gelu!(similar(t), t), NNlib.gelu_tanh.(f64(t)), gelu_tolerance(t)) > 1
    @test misfit(nextfloat.(NF.erff.(t)), erf.(f64(t)), (1 + 2.0^-10) .* U .* abs.(erf.(f64(t)))) > 1
    q, k, v = normal(rng, 16, 4), normal(rng, 16, 4), normal(rng, 16, 4)
    @test misfit(attention_ours(q, nudged(k), v, 4), attention_reference(q, k, v, 4)...) > 1
    swapped = x -> permutedims(reshape(f64(x), 4, 4, :), (1, 3, 2))  # heads taken as tokens
    @test misfit(attention_ours(q, k, v, 4), attention_reference(q, k, v, 4; split=swapped)...) > 1
    @test misfit(attention_softmax(t, 1.0001f0), NNlib.softmax(f64(t); dims=1),
                 softmax_error(maximum(abs, t), 0.0, 0) .* NNlib.softmax(f64(t); dims=1)) > 1
logits = normal(rng, 3, 2, 65, 1)
@test misfit(heatmap_ours(nudged(logits)), heatmap_reference(logits)...) > 1
m, n = normal(rng, 8, 12), normal(rng, 8, 15)
@test misfit(loftr_ours(m, n, (4, 3), (5, 3); temperature=0.10001f0)[1], loftr_reference(m, n)...) > 1
sim = m' * n
@test misfit(lightglue_ours(nudged(sim), m[1, :], n[1, :]), lightglue_reference(sim, m[1, :], n[1, :])...) > 1
@test misfit([NaN32], [0.0], 1.0) == misfit(zeros(2), zeros(3), 1.0) == Inf
end
