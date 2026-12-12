_ops_fixture(dims::Vararg{Int,N}) where {N} =
    reshape(Float32.([mod(19 * i, 29) - 14 for i in 1:prod(dims)]) ./ 7.0f0, dims)

function _ops_conv_reference(x, w, b; stride=(1, 1), padding=(0, 0), dilation=(1, 1), relu=false)
    W, H, Cin, B = size(x)
    KW, KH, _, Cout = size(w)
    dims = ((W + 2 * padding[1] - 1 - (KW - 1) * dilation[1]) ÷ stride[1] + 1,
            (H + 2 * padding[2] - 1 - (KH - 1) * dilation[2]) ÷ stride[2] + 1)
    out = zeros(Float32, dims..., Cout, B)
    for I in CartesianIndices(out)
        ox, oy, co, bi = Tuple(I)
        acc = b === nothing ? 0.0 : Float64(b[co])
        for ci in 1:Cin, ky in 1:KH, kx in 1:KW
            ix = (ox - 1) * stride[1] + (kx - 1) * dilation[1] - padding[1] + 1
            iy = (oy - 1) * stride[2] + (ky - 1) * dilation[2] - padding[2] + 1
            if 1 <= ix <= W && 1 <= iy <= H
                acc += Float64(x[ix, iy, ci, bi]) * Float64(w[kx, ky, ci, co])
            end
        end
        out[I] = relu ? max(acc, 0.0) : acc
    end
    return out
end

function _ops_allocated_conv!(out, x, w, b, scratch, tile)
    NeuralFeatures.conv2d!(out, x, w, b, scratch; padding=(1, 1), relu=true, tile_positions=tile)
    return @allocated NeuralFeatures.conv2d!(out, x, w, b, scratch; padding=(1, 1), relu=true, tile_positions=tile)
end

function _ops_allocated_pointwise!(out, x, w, scratch)
    NeuralFeatures.conv2d!(out, x, w, nothing, scratch)
    return @allocated NeuralFeatures.conv2d!(out, x, w, nothing, scratch)
end

function _ops_pool_reference(x, kernel, stride, padding, reducer)
    W, H, C, B = size(x)
    KW, KH = kernel
    Wout = length(1:stride[1]:(W + 2 * padding[1] - KW + 1))
    Hout = length(1:stride[2]:(H + 2 * padding[2] - KH + 1))
    out = zeros(Float32, Wout, Hout, C, B)
    for I in CartesianIndices(out)
        ox, oy, c, bi = Tuple(I)
        xl = 1 + (ox - 1) * stride[1] - padding[1]
        yl = 1 + (oy - 1) * stride[2] - padding[2]
        taps = Float32[x[ix, iy, c, bi] for iy in yl:(yl + KH - 1), ix in xl:(xl + KW - 1)
                       if 1 <= ix <= W && 1 <= iy <= H]
        out[I] = reducer(taps)
    end
    return out
end

function _ops_resize_reference(x, output_size; scale_x=nothing, scale_y=nothing)
    W, H, C, B = size(x)
    Wout, Hout = output_size
    out = zeros(Float32, Wout, Hout, C, B)
    for I in CartesianIndices(out)
        ox, oy, c, bi = Tuple(I)
        fx, fy = Float32(ox) - 0.5f0, Float32(oy) - 0.5f0
        u = scale_x === nothing ? fx * (Float32(W) / Float32(Wout)) : fx / scale_x
        v = scale_y === nothing ? fy * (Float32(H) / Float32(Hout)) : fy / scale_y
        u = Float64(clamp(u - 0.5f0, 0.0f0, Float32(W - 1)))
        v = Float64(clamp(v - 0.5f0, 0.0f0, Float32(H - 1)))
        total = 0.0
        for iy in floor(Int, v):ceil(Int, v), ix in floor(Int, u):ceil(Int, u)
            total += x[ix + 1, iy + 1, c, bi] * (1 - abs(u - ix)) * (1 - abs(v - iy))
        end
        out[I] = total
    end
    return out
end

function _ops_cubic_reference(distance)
    s = abs(distance)
    s < 1 && return 1.25 * s^3 - 2.25 * s^2 + 1
    s < 2 && return -0.75 * (s - 1) * (s - 2)^2
    return 0.0
end

function _ops_grid_reference(x, grid, batch, mode)
    W, H, C, _ = size(x)
    out = zeros(Float32, C, size(grid, 2))
    for j in axes(grid, 2)
        u = Float64(((grid[1, j] + 1.0f0) * Float32(W) - 1.0f0) * 0.5f0)
        v = Float64(((grid[2, j] + 1.0f0) * Float32(H) - 1.0f0) * 0.5f0)
        if mode === :nearest
            ix = round(Int, u, RoundNearest)
            iy = round(Int, v, RoundNearest)
            if 0 <= ix < W && 0 <= iy < H
                out[:, j] .= view(x, ix + 1, iy + 1, :, batch)
            end
            continue
        end
        for c in 1:C
            total = 0.0
            for iy in 0:(H - 1), ix in 0:(W - 1)
                wx = mode === :bicubic ? _ops_cubic_reference(u - ix) : max(1 - abs(u - ix), 0)
                wy = mode === :bicubic ? _ops_cubic_reference(v - iy) : max(1 - abs(v - iy), 0)
                total += wx * wy * x[ix + 1, iy + 1, c, batch]
            end
            out[c, j] = total
        end
    end
    return out
end

function _ops_mnn_reference(a, b, threshold)
    dense = transpose(a) * b
    ia, ib, scores = Int32[], Int32[], Float32[]
    for i in axes(dense, 1)
        score, j = findmax(view(dense, i, :))
        if argmax(view(dense, :, j)) == i && (threshold <= -1.0f0 || score > threshold)
            push!(ia, i)
            push!(ib, j)
            push!(scores, score)
        end
    end
    return ia, ib, scores
end

@testset "CPU operators" begin
    ops = NeuralFeatures

    @testset "Cross-correlation and linear projection" begin
        x = _ops_fixture(7, 5, 2, 2)
        w = reverse(_ops_fixture(3, 2, 2, 3); dims=1)
        b = Float32[-0.19, 0.5, -0.41]
        stride, padding, dilation = (2, 1), (1, 2), (2, 2)
        @test ops.conv2d_out_size(7, 5, 3, 2; stride, padding, dilation) == (3, 7)
        @test_throws ArgumentError ops.conv2d_out_size(2, 2, 3, 1)
        @test_throws ArgumentError ops.conv2d_out_size(7, 5, 3, 2; stride=(0, 1))
        @test_throws ArgumentError ops.conv2d_out_size(7, 5, 3, 2; dilation=(1, 0))
        @test_throws ArgumentError ops.conv2d_out_size(7, 5, 3, 2; padding=(-1, 0))

        scratch = Float32[]
        for tile in (1, 4, 8, 256), relu in (false, true), bias in (nothing, b)
            expected = _ops_conv_reference(x, w, bias; stride, padding, dilation, relu)
            out = similar(expected)
            @test ops.conv2d!(out, x, w, bias, scratch; stride, padding, dilation, relu, tile_positions=tile) === out
            @test out ≈ expected atol=4.0f-6 rtol=4.0f-6
            @test length(scratch) >= tile * (3 * 2 * 2 + 3)
        end
        out = zeros(Float32, 3, 7, 3, 2)
        @test_throws DimensionMismatch ops.conv2d!(out, x, w, Float32[1], scratch; stride, padding, dilation)
        @test_throws DimensionMismatch ops.conv2d!(out, x, w, b, scratch)
        @test_throws ArgumentError ops.conv2d!(out, x, w, b, scratch; stride, padding, dilation, tile_positions=0)

        pointwise = _ops_fixture(1, 1, 2, 3)
        no_scratch = Float32[]
        for relu in (false, true), bias in (nothing, b)
            out1 = zeros(Float32, 7, 5, 3, 2)
            @test ops.conv2d!(out1, x, pointwise, bias, no_scratch; relu) === out1
            @test out1 ≈ _ops_conv_reference(x, pointwise, bias; relu) atol=2.0f-6 rtol=2.0f-6
            @test isempty(no_scratch)
        end
        @test _ops_allocated_pointwise!(zeros(Float32, 7, 5, 3, 2), x, pointwise, no_scratch) == 0
        @test _ops_allocated_conv!(zeros(Float32, 7, 6, 3, 2), x, w, b, zeros(Float32, 8 * 15), 8) == 0

        input = view(_ops_fixture(3, 6), :, 2:5)
        weights = view(_ops_fixture(4, 3), 1:2, :)
        bias = view(b, 1:2)
        dest = view(fill(-10.0f0, 3, 4), 1:2, :)
        for relu in (false, true), shift in (nothing, bias)
            expected = Float32[sum(weights[i, k] * input[k, j] for k in 1:3) +
                               (shift === nothing ? 0.0f0 : shift[i]) for i in 1:2, j in 1:4]
            relu && (expected .= max.(expected, 0.0f0))
            @test ops.linear!(dest, input, weights, shift; relu) === dest
            @test dest ≈ expected atol=2.0f-6 rtol=2.0f-6
        end
        @test all(==(-10.0f0), view(parent(dest), 3, :))
        @test_throws DimensionMismatch ops.linear!(zeros(Float32, 2, 5), input, weights, bias)
    end

    @testset "Batch normalization and folding" begin
        x = _ops_fixture(5, 4, 2, 2)
        w = _ops_fixture(2, 3, 2, 3)
        matrix = _ops_fixture(2, 7)
        weights = _ops_fixture(3, 2)
        mean = Float32[0.13, -0.27, 1.12]
        variance = Float32[0.23, 2.03, 0.67]
        eps = 2.5f-4
        for bias in (nothing, Float32[0.21, -0.44, 0.38]),
            γ in (nothing, Float32[-0.7, 1.3, 0]), β in (nothing, Float32[0.15, -0.39, 0.42])
            folded, shift = ops.fold_conv_bn(w, bias, mean, variance, γ, β; eps)
            folded_linear, shift_linear = ops.fold_linear_bn(weights, bias, mean, variance, γ, β; eps)
            scratch = Float32[]
            raw = zeros(Float32, 4, 2, 3, 2)
            ops.conv2d!(raw, x, w, bias, scratch)
            expected = similar(raw)
            @test ops.batchnorm2d!(expected, raw, mean, variance; γ, β, eps) === expected
            actual = similar(raw)
            ops.conv2d!(actual, x, folded, shift, scratch)
            @test actual ≈ expected atol=5.0f-6 rtol=5.0f-6

            raw_linear = zeros(Float32, 3, 7)
            ops.linear!(raw_linear, matrix, weights, bias)
            expected_linear, actual_linear = similar(raw_linear), similar(raw_linear)
            @test ops.batchnorm1d!(expected_linear, raw_linear, mean, variance; γ, β, eps) === expected_linear
            ops.linear!(actual_linear, matrix, folded_linear, shift_linear)
            @test actual_linear ≈ expected_linear atol=3.0f-6 rtol=3.0f-6
            for c in 1:3
                gain = γ === nothing ? 1.0 : Float64(γ[c])
                offset = β === nothing ? 0.0 : Float64(β[c])
                b = bias === nothing ? 0.0 : Float64(bias[c])
                scale = gain / sqrt(Float64(variance[c]) + Float64(eps))
                folded_bias = Float32(offset + scale * (b - Float64(mean[c])))
                @test shift[c] === shift_linear[c] === folded_bias
                @test folded[:, :, :, c] == Float32.(w[:, :, :, c] .* scale)
                @test folded_linear[c, :] == Float32.(weights[c, :] .* scale)
                @test expected[:, :, c, :] ≈ Float32.((raw[:, :, c, :] .- mean[c]) .* scale .+ offset) atol=4.0f-6
                @test expected_linear[c, :] ≈ Float32.((raw_linear[c, :] .- mean[c]) .* scale .+ offset) atol=2.0f-6
            end
        end
    end

    @testset "Instance and L2 normalization" begin
        x = _ops_fixture(5, 3, 3, 2)
        x[:, :, 1, 1] .= -3.0f0
        x[2, 3, :, 2] .= 0.0f0
        eps = 3.0f-5
        for γ in (nothing, Float32[1, -2, 0.5]), β in (nothing, Float32[0.2, -0.3, 0.1])
            expected = similar(x)
            for bi in 1:2, c in 1:3
                slice = Float64.(x[:, :, c, bi])
                mean = sum(slice) / length(slice)
                variance = sum(v -> (v - mean)^2, slice) / length(slice)
                gain = γ === nothing ? 1.0f0 : γ[c]
                shift = β === nothing ? 0.0f0 : β[c]
                expected[:, :, c, bi] .= ((slice .- mean) ./ sqrt(variance + eps)) .* gain .+ shift
            end
            actual = copy(x)
            @test ops.instancenorm2d!(actual, actual; eps, γ, β) === actual
            @test actual ≈ expected atol=2.0f-6 rtol=2.0f-6
            @test all(==(β === nothing ? 0.0f0 : β[1]), view(actual, :, :, 1, 1))
        end

        for eps in (1.0f-12, 3.0f0)
            out = copy(x)
            @test ops.l2_normalize_channels!(out, out; eps) === out
            for bi in axes(x, 4), oy in axes(x, 2), ox in axes(x, 1)
                expected = x[ox, oy, :, bi] ./ max(sqrt(sum(abs2, x[ox, oy, :, bi])), eps)
                @test out[ox, oy, :, bi] ≈ expected atol=3.0f-7
            end
            matrix = Float32[0 3 1 0.01; 0 4 -2 -0.02; 0 0 3 0.03]
            copy_matrix = copy(matrix)
            @test ops.l2_normalize_cols!(copy_matrix, copy_matrix; eps) === copy_matrix
            for j in axes(matrix, 2)
                expected = matrix[:, j] ./ max(sqrt(sum(abs2, matrix[:, j])), eps)
                @test copy_matrix[:, j] ≈ expected atol=3.0f-7
            end
        end
        empty_cols = zeros(Float32, 3, 0)
        @test ops.l2_normalize_cols!(empty_cols, empty_cols) === empty_cols
        @test_throws DimensionMismatch ops.instancenorm2d!(similar(x), x; γ=Float32[1])
    end

    @testset "Pooling, resizing, and sampling" begin
        x = -abs.(_ops_fixture(7, 5, 2, 2)) .- 0.1f0
        kernel, stride, padding = (3, 2), (2, 3), (1, 1)
        expected = _ops_pool_reference(x, kernel, stride, padding, maximum)
        out = similar(expected)
        @test ops.maxpool2d!(out, x; kernel, stride, padding) === out
        @test out == expected
        @test all(<(0.0f0), out)
        for count_include_pad in (false, true)
            average = _ops_pool_reference(x, kernel, stride, padding,
                taps -> sum(taps) / (count_include_pad ? prod(kernel) : length(taps)))
            @test ops.avgpool2d!(out, x; kernel, stride, padding, count_include_pad) === out
            @test out ≈ average atol=1.0f-6
        end
        default_kernel = (2, 2)
        default_average = _ops_pool_reference(x, default_kernel, default_kernel, (0, 0), taps -> sum(taps) / 4)
        @test ops.avgpool2d!(similar(default_average), x; kernel=default_kernel) ≈ default_average

        for ((wo, ho), sx, sy) in (((4, 9), nothing, nothing), ((7, 2), nothing, nothing),
                                   ((4, 6), 0.6f0, 1.3f0), ((7, 5), 1.1f0, nothing),
                                   ((1, 1), nothing, nothing))
            out = zeros(Float32, wo, ho, 2, 2)
            @test ops.resize_bilinear!(out, x; scale_x=sx, scale_y=sy) === out
            @test out ≈ _ops_resize_reference(x, (wo, ho); scale_x=sx, scale_y=sy) atol=1.0f-6
        end
        copy_x = copy(x)
        copy_x[1] = Inf32
        copy_x[2] = -0.0f0
        @test isequal(ops.resize_bilinear!(similar(copy_x), copy_x), copy_x)
        @test_throws ArgumentError ops.resize_bilinear!(similar(x), x; scale_x=0.0f0)
        wide_axis = 2^24 + 4
        @test ops._resize_axis(1, wide_axis, 1, Float32(wide_axis), 1.0f-12) == (wide_axis, wide_axis, 0.0f0)

        grid = Float32[-1 1 0 -0.7 0.4 0.5 -0.5; 1 -1 0 0.2 -0.6 1 -1]
        values = zeros(Float32, 2, size(grid, 2))
        for mode in (:nearest, :bilinear, :bicubic), bi in 1:2
            @test ops.grid_sample_2d!(values, x, grid, bi; mode) === values
            @test values ≈ _ops_grid_reference(x, grid, bi, mode) atol=2.0f-6 rtol=2.0f-6
        end
        nearest_x = reshape(Float32[10, 20, 30, 40], 4, 1, 1, 1)
        tie_grid = Float32[-1 -0.5 0 0.5 1; 0 0 0 0 0]
        @test ops.grid_sample_2d!(zeros(Float32, 1, 5), nearest_x, tie_grid, 1; mode=:nearest) == Float32[10 10 30 30 0]
        edge_grid = reshape(Float32[-1, 0], 2, 1)
        @test ops.grid_sample_2d!(zeros(Float32, 1, 1), ones(Float32, 1, 1, 1, 1), edge_grid, 1; mode=:bicubic)[1] === 0.59375f0
        edge_x = reshape(Float32[0, 1], 2, 1, 1, 1)
        @test ops.grid_sample_2d!(zeros(Float32, 1, 1), edge_x, edge_grid, 1; mode=:bicubic)[1] === -0.09375f0
        @test_throws ArgumentError ops.grid_sample_2d!(values, x, grid, 1; mode=:unknown)
    end

    @testset "Pixel order and detector softmax" begin
        x = reshape(Float32.(1:768), 16, 24, 1, 2)
        cells = zeros(Float32, 2, 3, 64, 2)
        @test ops.pixel_unshuffle_8x8!(cells, x) === cells
        for bi in 1:2, y in 1:24, xcoord in 1:16
            cy, dy = divrem(y - 1, 8)
            cx, dx = divrem(xcoord - 1, 8)
            @test cells[cx + 1, cy + 1, dx + 8 * dy + 1, bi] === x[xcoord, y, 1, bi]
        end
        logits = _ops_fixture(2, 3, 65, 2) .+ 1000.0f0
        logits[1, 2, 65, 1] = 1010.0f0
        heat = similar(x)
        @test ops.unpack_keypoint_heatmap!(heat, logits) === heat
        for bi in 1:2, cy in 1:3, cx in 1:2
            vals = Float64.(logits[cx, cy, :, bi])
            p = exp.(vals .- maximum(vals))
            p ./= sum(p)
            patch = vec(heat[(8 * cx - 7):(8 * cx), (8 * cy - 7):(8 * cy), 1, bi])
            @test patch ≈ Float32.(p[1:64]) atol=2.0f-7 rtol=2.0f-6
            @test sum(patch) ≈ 1.0 - p[65] atol=3.0e-7
        end
    end

    @testset "NMS and deterministic top-k" begin
        heat = fill(-0.1f0, 8, 5, 1, 2)
        for (x, y, v) in ((1, 1, 0.9f0), (2, 1, 0.9f0), (8, 1, 0.05f0),
                          (6, 2, 0.7f0), (6, 3, 0.7f0), (2, 4, 0.3f0), (1, 5, 0.2f0))
            heat[x, y, 1, 2] = v
        end
        heat[1, 1, 1, 1] = 0.99f0
        for buf in (similar(heat), zeros(Float32, 8, 5, 1, 1)), suppress_origin in (false, true),
            threshold in (0.05f0, 0.7f0), bi in 1:2
            expected = Tuple{Int32,Int32,Float32}[]
            for y in axes(heat, 2), x in axes(heat, 1)
                suppress_origin && (x, y) == (1, 1) && continue
                v = heat[x, y, 1, bi]
                local_max = maximum(view(heat, max(1, x - 2):min(8, x + 2), max(1, y - 2):min(5, y + 2), 1, bi))
                v == local_max && v > threshold && push!(expected, (x - 1, y - 1, v))
            end
            xs, ys, probs = Int32[], Int32[-99], Float32[]
            n = ops.nms_5x5!(xs, ys, probs, heat, bi, buf; threshold, suppress_origin)
            @test n == length(expected)
            @test collect(zip(xs[1:n], ys[1:n], probs[1:n])) == expected
        end

        backing = Float32[99, 4, -2, 4, 0, 4, -2, 3, 4, 0, 99]
        scores = view(backing, 2:10)
        for n in 0:length(scores), k in 0:(length(scores) + 2), capacity in (0, length(scores) + 1)
            idx = fill(Int32(-1), capacity)
            m = ops.topk_desc!(idx, scores, k; n)
            order = sort(collect(1:n); by=i -> (-scores[i], i))
            @test m == min(n, k)
            @test idx[1:m] == order[1:m]
            @test all(==(-1), view(idx, (m + 1):length(idx)))
        end
        @test_throws ArgumentError ops.topk_desc!(Int32[], scores, -1)
    end

    @testset "Tiled mutual nearest neighbors" begin
        a = view(_ops_fixture(4, 19), 1:3, 2:18)
        b = view(reverse(_ops_fixture(4, 15); dims=1), 1:3, 2:14)
        tie_a = Float32[1 0 1 0 1 0; 0 1 0 1 0 1]
        tie_b = Float32[0 0 1 0 1 1; 1 1 0 1 0 0]
        for (left, right) in ((a, b), (tie_a, tie_b), (ones(Float32, 3, 4), -ones(Float32, 3, 7))),
            (ta, tb) in ((3, 5), (16, 16), (256, 256)), threshold in (-1.0f0, -0.2f0, 0.0f0, 0.25f0, 1.0f0)
            ia, ib, scores = Int32[], fill(Int32(-1), size(left, 2)), Float32[]
            scratch = Float32[]
            expected_a, expected_b, expected_scores = _ops_mnn_reference(left, right, threshold)
            n = ops.mnn_tiled!(ia, ib, scores, left, right, scratch; min_score=threshold, tile_a=ta, tile_b=tb)
            @test n == length(expected_a)
            @test ia == expected_a
            @test ib[1:n] == expected_b
            @test all(==(-1), view(ib, (n + 1):length(ib)))
            @test scores ≈ expected_scores atol=3.0f-6 rtol=3.0f-6
            @test length(scratch) == ta * tb + 2 * (size(left, 2) + size(right, 2))
        end
        empty = zeros(Float32, size(a, 1), 0)
        ia, ib, scores, scratch = Int32[8], Int32[9], Float32[10], Float32[]
        @test ops.mnn_tiled!(ia, ib, scores, empty, b, scratch) == 0
        @test ops.mnn_tiled!(ia, ib, scores, a, empty, scratch) == 0
        @test (ia, ib, scores, scratch) == (Int32[8], Int32[9], Float32[10], Float32[])
        @test_throws DimensionMismatch ops.mnn_tiled!(ia, ib, scores, a, zeros(Float32, 2, 1), scratch)
        @test_throws ArgumentError ops.mnn_tiled!(ia, ib, scores, a, b, scratch; min_score=NaN32)
    end
end
