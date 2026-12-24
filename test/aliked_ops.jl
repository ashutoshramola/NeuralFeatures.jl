_aliked_ops_data(dims, step, modulus, midpoint, scale) =
    reshape([Float32(mod(i * step, modulus) - midpoint) * scale for i in 0:(prod(dims) - 1)], dims)

function _aliked_ops_reference(x, offset, w, b; stride, padding, dilation)
    W, H, Cin, _ = size(x)
    KW, KH, _, Cout = size(w)
    Wout, Hout, _, B = size(offset)
    result = zeros(Float32, Wout, Hout, Cout, B)
    for index in CartesianIndices(result)
        ox, oy, co, bi = Tuple(index)
        total = 0.0
        for ci in 1:Cin, ky in 0:(KH - 1), kx in 0:(KW - 1)
            tap = ky * KW + kx
            u = Float64(Float32((ox - 1) * stride[1] - padding[1] + kx * dilation[1]) + offset[ox, oy, 2tap + 2, bi])
            v = Float64(Float32((oy - 1) * stride[2] - padding[2] + ky * dilation[2]) + offset[ox, oy, 2tap + 1, bi])
            sample = 0.0
            for iy in floor(Int, v):(floor(Int, v) + 1), ix in floor(Int, u):(floor(Int, u) + 1)
                if 0 <= ix < W && 0 <= iy < H
                    sample += (1 - abs(u - ix)) * (1 - abs(v - iy)) * x[ix + 1, iy + 1, ci, bi]
                end
            end
            total += sample * w[kx + 1, ky + 1, ci, co]
        end
        result[index] = total + (b === nothing ? 0.0 : Float64(b[co]))
    end
    return result
end

function _aliked_ops_allocated(f::F) where {F}
    f()
    return @allocated f()
end

function _aliked_ops_torchvision_case()
    # Torch 2.10.0 and torchvision 0.25.0 CPU, with NCHW/OIHW tensors
    # reshaped from the same flat data. Python stride and dilation are (1, 2).
    x = _aliked_ops_data((4, 3, 2, 1), 7, 23, 11, 0.125f0)
    w = _aliked_ops_data((2, 2, 2, 2), 5, 17, 8, 0.0625f0)
    offset = _aliked_ops_data((2, 4, 8, 1), 11, 31, 15, 0.0625f0)
    b = Float32[0.125, -0.375]
    expected = Float32[
        0.17169189453125, 0.55889892578125, 0.654998779296875, 0.11297607421875,
        0.41375732421875, 0.3018798828125, 0.52606201171875, 0.03179931640625,
        -0.23443603515625, -0.7008056640625, -0.966064453125, -0.43157958984375,
        -0.43365478515625, -0.13037109375, -0.22039794921875, -0.36566162109375,
    ]
    return x, offset, w, b, reshape(expected, 2, 4, 2, 1)
end

@testset "ALIKED CPU operators" begin
    @testset "SELU" begin
        values = Float32[-Inf, -4, -1, -1f-8, -0.0, 0, 1f-8, 2, Inf, NaN, -2, 3]
        expected = map(values) do v
            v > 0.0f0 ? 1.0507009873554804f0 * v : (1.0507009873554804f0 * 1.6732632423543772f0) * expm1(v)
        end
        for dims in ((12,), (3, 4), (2, 3, 1, 2))
            x = reshape(copy(values), dims)
            out = similar(x)
            @test NeuralFeatures.selu!(out, x) === out
            @test isequal(vec(out), expected)
            @test _aliked_ops_allocated(() -> NeuralFeatures.selu!(out, x)) == 0
            @test NeuralFeatures.selu!(x, x) === x
            @test isequal(vec(x), expected)
        end
        backing = zeros(Float32, 6, 4)
        dst = view(backing, 1:2:6, :)
        src = view(reshape(values, 3, 4), :, :)
        @test isequal(NeuralFeatures.selu!(dst, src), reshape(expected, 3, 4))
        @test all(iszero, view(backing, 2:2:6, :))
        @test _aliked_ops_allocated(() -> NeuralFeatures.selu!(dst, src)) == 0
        @test_throws DimensionMismatch NeuralFeatures.selu!(zeros(Float32, 2, 6), reshape(values, 3, 4))
    end

    @testset "Replicate padding and unpadding" begin
        x = reshape(Float32.(1:24), 3, 2, 2, 2)
        padded = zeros(Float32, 6, 6, 2, 2)
        expected = x[[1, 1, 1, 2, 3, 3], [1, 1, 2, 2, 2, 2], :, :]
        @test NeuralFeatures.replicate_pad2d!(padded, x, 2, 1, 1, 3) === padded
        @test padded == expected
        @test _aliked_ops_allocated(() -> NeuralFeatures.replicate_pad2d!(padded, x, 2, 1, 1, 3)) == 0
        @test NeuralFeatures.replicate_pad2d!(x, x, 0, 0, 0, 0) === x
        unpadded = similar(x)
        @test NeuralFeatures.unpad2d!(unpadded, padded, 2, 1) === unpadded
        @test unpadded == x
        @test _aliked_ops_allocated(() -> NeuralFeatures.unpad2d!(unpadded, padded, 2, 1)) == 0
        @test isempty(NeuralFeatures.unpad2d!(zeros(Float32, 0, 2, 2, 2), padded, 6, 1))
        @test_throws ArgumentError NeuralFeatures.replicate_pad2d!(padded, x, -1, 4, 1, 3)
        @test_throws ArgumentError NeuralFeatures.replicate_pad2d!(padded, zeros(Float32, 0, 2, 2, 2), 2, 4, 1, 3)
        @test_throws DimensionMismatch NeuralFeatures.replicate_pad2d!(padded, x, 2, 2, 1, 3)
        @test_throws DimensionMismatch NeuralFeatures.replicate_pad2d!(padded, x, typemax(Int), 1, 1, 3)
        @test_throws ArgumentError NeuralFeatures.unpad2d!(unpadded, padded, 2, -1)
        @test_throws DimensionMismatch NeuralFeatures.unpad2d!(unpadded, padded, 4, 1)
        @test_throws DimensionMismatch NeuralFeatures.unpad2d!(zeros(Float32, 3, 2, 1, 2), padded, 2, 1)
    end

    @testset "Deformable convolution" begin
        x, offset, w, b, expected = _aliked_ops_torchvision_case()
        params = (stride=(2, 1), padding=(1, 1), dilation=(2, 1))
        out = similar(expected)
        scratch = zeros(Float32, 8 * (8 + 2))
        @test NeuralFeatures.deform_conv2d!(out, x, offset, w, b, scratch; params...) === out
        @test out == expected
        @test out == _aliked_ops_reference(x, offset, w, b; params...)

        # At each end, the outer integer coordinate is zero and the adjacent
        # half-pixel has one valid corner. Check both dy and dx independently.
        for dim in (1, 2)
            dims = dim == 1 ? (4, 1, 1, 1) : (1, 4, 1, 1)
            boundary_x = reshape(Float32[2, 4, 6, 8], dims)
            boundary_offsets = zeros(Float32, dims[1], dims[2], 2, 1)
            boundary_offsets[:, :, dim == 1 ? 2 : 1, 1] .=
                reshape(Float32[-1, -1.5, 1.5, 1], dims[1], dims[2])
            boundary_out = similar(boundary_x)
            NeuralFeatures.deform_conv2d!(boundary_out, boundary_x, boundary_offsets,
                                          ones(Float32, 1, 1, 1, 1), nothing, scratch; padding=(0, 0))
            @test vec(boundary_out) == Float32[0, 1, 4, 0]
        end

        # Rectangular kernel, two batches, fractional offsets and partial tiles.
        large_x = _aliked_ops_data((19, 19, 2, 2), 19, 41, 21, 1.0f0 / 11)
        large_w = _aliked_ops_data((2, 3, 2, 3), 11, 23, 13, 1.0f0 / 13)
        large_offset = _aliked_ops_data((19, 21, 12, 2), 17, 37, 20, 1.0f0 / 17)
        large_out = zeros(Float32, 19, 21, 3, 2)
        knobs = (stride=(1, 1), padding=(1, 2), dilation=(2, 1))
        large_b = Float32[-0.75, 1.25, 0]
        for bias in (nothing, large_b)
            ref = _aliked_ops_reference(large_x, large_offset, large_w, bias; knobs...)
            for columns in (1, 7, 256)
                work = zeros(Float32, columns * (12 + 3))
                @test NeuralFeatures.deform_conv2d!(large_out, large_x, large_offset, large_w, bias, work; knobs...) === large_out
                @test maximum(abs, large_out - ref) <= 3f-6
                @test _aliked_ops_allocated(() ->
                    NeuralFeatures.deform_conv2d!(large_out, large_x, large_offset, large_w, bias, work; knobs...)) == 0
            end
        end

        @test_throws DimensionMismatch NeuralFeatures.deform_conv2d!(out, x, offset, w, b, zeros(Float32, 9); params...)
        @test_throws DimensionMismatch NeuralFeatures.deform_conv2d!(out, x, offset, w, zeros(Float32, 1), scratch; params...)
        @test_throws DimensionMismatch NeuralFeatures.deform_conv2d!(out, x, zeros(Float32, 2, 4, 7, 1), w, b, scratch; params...)
        @test_throws DimensionMismatch NeuralFeatures.deform_conv2d!(out, x, offset, zeros(Float32, 2, 2, 1, 2), b, scratch; params...)
        @test_throws DimensionMismatch NeuralFeatures.deform_conv2d!(similar(out, 2, 4, 2, 2), x, offset, w, b, scratch; params...)
        @test_throws ArgumentError NeuralFeatures.deform_conv2d!(out, x, offset, w, b, scratch; stride=(0, 1))
        @test_throws ArgumentError NeuralFeatures.deform_conv2d!(out, x, offset, w, b, scratch; padding=(-1, 0))
        @test_throws ArgumentError NeuralFeatures.deform_conv2d!(out, x, offset, w, b, scratch; dilation=(1, 0))
        @test_throws ArgumentError NeuralFeatures.deform_conv2d!(out, x, offset, w, b, scratch; padding=(typemax(Int), 0))
        empty_out = zeros(Float32, 2, 4, 2, 0)
        @test NeuralFeatures.deform_conv2d!(empty_out, zeros(Float32, 4, 3, 2, 0),
                                          zeros(Float32, 2, 4, 8, 0), w, b, Float32[]; params...) === empty_out
    end
end

@testset "ALIKED non-finite candidates and features" begin
    ws = NeuralFeatures.ALIKEDCPUWorkspace(32, 32; max_keypoints = 16, variant = :n16)
    fill!(ws.score_map, NaN32)
    @test NeuralFeatures._aliked_dkd_extract_cpu!(ws, 16, 0.0f0, 2) == 0
    ws.score_map[8:12, 8:12, 1, 1] .= 0.5f0
    n = NeuralFeatures._aliked_dkd_extract_cpu!(ws, 16, 0.0f0, 2)
    @test n == 16
    @test all(x -> 7 <= x <= 11, view(ws.cand_xs, 1:25)) && all(y -> 7 <= y <= 11, view(ws.cand_ys, 1:25))

    kpts, scores, descs = Float32[1 2 3 4; 1 2 3 4], Float32[1, NaN32, 3, 4], ones(Float32, 8, 4)
    descs[5, 3] = NaN32
    k, s, d = NeuralFeatures._aliked_finite_features(kpts, scores, descs)
    @test k == Float32[1 4; 1 4] && s == Float32[1, 4] && size(d) == (8, 2) && all(isfinite, d)
    k2, s2, d2 = NeuralFeatures._aliked_finite_features(k, s, d)
    @test k2 === k && s2 === s && d2 === d
end
