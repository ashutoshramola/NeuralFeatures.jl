const _ROMA_LA = NeuralFeatures.LinearAlgebra

function _roma_test_allocated(f::F) where {F}
    f()
    return @allocated f()
end

function _roma_test_values(dims...; phase=0)
    return reshape(Float32[(mod(11i + phase, 31) - 15) / 16 for i in 1:prod(dims)], dims...)
end

function _roma_test_cubic(d)
    r = abs(d)
    r <= 1 && return (1.25r - 2.25) * r^2 + 1
    r < 2 && return ((-0.75r + 3.75) * r - 6) * r + 3
    return 0.0
end

function _roma_test_bicubic(x, W, H; sx=W / size(x, 1), sy=H / size(x, 2))
    Win, Hin, C, B = size(x)
    out = zeros(Float32, W, H, C, B)
    for b in 1:B, c in 1:C, oy in 1:H, ox in 1:W
        u, v = (ox - 0.5) / sx - 0.5, (oy - 0.5) / sy - 0.5
        x0, y0 = floor(Int, u), floor(Int, v)
        out[ox, oy, c, b] = sum(
            Float64(x[clamp(ix + 1, 1, Win), clamp(iy + 1, 1, Hin), c, b]) *
            _roma_test_cubic(ix - u) * _roma_test_cubic(iy - v)
            for ix in (x0 - 1):(x0 + 2), iy in (y0 - 1):(y0 + 2))
    end
    return out
end

function _roma_test_depthwise(x, w, b; stride=(1, 1), padding=(2, 2), dilation=(1, 1), relu=false)
    W, H, C, B = size(x)
    KW, KH = size(w, 1), size(w, 2)
    Wo = (W + 2padding[1] - 1 - dilation[1] * (KW - 1)) ÷ stride[1] + 1
    Ho = (H + 2padding[2] - 1 - dilation[2] * (KH - 1)) ÷ stride[2] + 1
    out = zeros(Float32, Wo, Ho, C, B)
    for bi in 1:B, c in 1:C, oy in 1:Ho, ox in 1:Wo
        response = 0.0f0
        for ky in 1:KH, kx in 1:KW
            y = 1 + (oy - 1) * stride[2] - padding[2] + (ky - 1) * dilation[2]
            ix = 1 + (ox - 1) * stride[1] - padding[1] + (kx - 1) * dilation[1]
            if 1 <= ix <= W && 1 <= y <= H
                response += x[ix, y, c, bi] * w[kx, ky, 1, c]
            end
        end
        response += b === nothing ? 0.0f0 : b[c]
        out[ox, oy, c, bi] = relu ? max(response, 0.0f0) : response
    end
    return out
end

function _roma_test_gp_case()
    a = reshape(Float32[1, 0, 1, -1, 0, 2], 3, 1, 2, 1)
    # First two tokens are identical and the third has zero norm.
    b = reshape(Float32[1, 1, 0, -1, 2, 2, 0, 1], 2, 2, 2, 1)
    w = Float32[0.12 -0.21; 0.07 0.14; -0.31 0.25]
    bias = Float32[0.034, -0.019, 0.086]
    A, B = reshape(Float64.(a), 3, 2), reshape(Float64.(b), 4, 2)
    norm1 = [sqrt(sum(abs2, A[i, :])) for i in 1:3]
    norm2 = [sqrt(sum(abs2, B[i, :])) for i in 1:4]
    coskernel(dot, n1, n2) = exp((dot / (n1 * n2 + 1e-6) - 1) / 0.2)
    Kxy = [coskernel(sum(A[i, :] .* B[j, :]), norm1[i], norm2[j]) for i in 1:3, j in 1:4]
    Kyy = [coskernel(sum(B[i, :] .* B[j, :]), norm2[i], norm2[j]) for i in 1:4, j in 1:4]
    grid = [(x, y) for y in (-0.5, 0.5) for x in (-0.5, 0.5)]
    basis = [cos(8pi * (w[d, 1] * x + w[d, 2] * y + bias[d])) for (x, y) in grid, d in 1:3]
    posterior = Kxy * ((Kyy + 0.1 * _ROMA_LA.I) \ basis)
    return a, b, w, bias, reshape(Float32.(posterior), 3, 1, 3, 1)
end

_roma_test_gp_buffers() = (fill(-77f0, 6, 7), fill(-77f0, 5, 6), fill(-77f0, 7, 5),
                           fill(-77f0, 5), fill(-77f0, 6))

function _roma_test_classifier_case(res=64)
    logits = fill(-30f0, res^2 + 1, 5)
    for (i, m) in enumerate((0, res - 1, res, res^2 - 1, res - 1))
        for (distance, offset) in enumerate((-1, 0, 1, -res, res))
            logits[clamp(m + offset, 0, res^2 - 1) + 1, i] = 98f0 - distance / 10
        end
        logits[m + 1, i] = 100f0
        logits[end, i] = 110f0 + i
    end
    logits[res + 1, 5] = 100f0
    ref = Matrix{Float32}(undef, 5, 2)
    for i in axes(logits, 2)
        column = logits[1:res^2, i]
        probabilities = exp.(column .- maximum(column))
        probabilities ./= sum(probabilities)
        mode = argmax(probabilities)
        indices = clamp.([mode - 1, mode, mode + 1, mode - res, mode + res], 1, res^2)
        px = [(2 * ((j - 1) % res) + 1) / res - 1 for j in indices]
        py = [(2 * ((j - 1) ÷ res) + 1) / res - 1 for j in indices]
        picked = probabilities[indices]
        ref[i, :] .= (sum(picked .* px) / sum(picked), sum(picked .* py) / sum(picked))
    end
    return logits, reshape(ref, 5, 1, 2, 1)
end

function _roma_test_sample(f, gx, gy, c)
    W, H = size(f, 1), size(f, 2)
    u, v = (Float64(gx) + 1) * W / 2 + 0.5, (Float64(gy) + 1) * H / 2 + 0.5
    a, b = floor(Int, u), floor(Int, v)
    value = 0.0
    for y in b:(b + 1), x in a:(a + 1)
        if 1 <= x <= W && 1 <= y <= H
            value += (1 - abs(x - u)) * (1 - abs(y - v)) * f[x, y, c, 1]
        end
    end
    return value
end

function _roma_test_corr(a, b, warp, r)
    W, H, C, _ = size(a)
    width = 2r + 1
    out = zeros(Float32, W, H, width^2, 1)
    for dy in -r:r, dx in -r:r, y in 1:H, x in 1:W
        gx = warp[x, y, 1, 1] + Float32(2dx) / Float32(W)
        gy = warp[x, y, 2, 1] + Float32(2dy) / Float32(H)
        k = 1 + dx + r + (dy + r) * width
        out[x, y, k, 1] = sum(a[x, y, c, 1] * _roma_test_sample(b, gx, gy, c) for c in 1:C) / sqrt(C)
    end
    return out
end

function _roma_test_refiner_case()
    a = _roma_test_values(4, 5, 3, 1)
    b = _roma_test_values(4, 5, 3, 1; phase=7)
    warp = _roma_test_values(4, 5, 2, 1) .* 1.65f0
    w = Float32[1.0 0.25; -0.5 0.75]
    bias = Float32[0.25, -0.75]
    return a, b, warp, w, bias
end

function _roma_test_refiner_pack(a, b, warp, w, bias, factor, r)
    W, H, C, _ = size(a)
    warped = similar(a)
    disp = zeros(Float32, W, H, length(bias), 1)
    for y in 1:H, x in 1:W
        gx, gy = warp[x, y, 1, 1], warp[x, y, 2, 1]
        for c in 1:C
            warped[x, y, c, 1] = _roma_test_sample(b, gx, gy, c)
        end
        source = [(2x - 1) / W - 1, (2y - 1) / H - 1]
        disp[x, y, :, 1] .= w * (1.25 * factor .* ([gx, gy] .- source)) .+ bias
    end
    return r == 0 ? cat(a, warped, disp; dims=3) : cat(a, warped, disp, _roma_test_corr(a, b, warp, r); dims=3)
end

function _roma_test_finalize_case()
    flow = reshape(Float32[-1, 1, 1.125, 0, -0.5, 0.25, 0, 0, -0.625, 0.5, 1.125, -1], 3, 2, 2, 1)
    cert = reshape(Float32[0, -2, 2, 3, -1, 1], 3, 2, 1, 1)
    low = reshape(Float32[-4, 2, -5, -1, 0, 6], 3, 2, 1, 1)
    w, h = 640, 479
    coords = Float32[0.5 640.5 640.5 320.5 160.5 400.5; 240 240 90.3125 359.75 479.5 0.5]
    logistic(x) = Float32(1 / (1 + exp(-Float64(x))))
    expected = reshape(Float32[logistic(2), logistic(-2), 0, logistic(3.5), 0, logistic(1)], 3, 2)
    return flow, cert, low, w, h, reshape(coords, 2, 3, 2), expected
end

@testset "RoMa CPU operators" begin
    @testset "Bicubic" begin
        x = reshape(Float32.(1:6), 3, 2, 1, 1)
        out = zeros(Float32, 5, 4, 1, 1)
        # torch.nn.functional.interpolate, bicubic, align_corners=false.
        torch = reshape(Float32[
            0.58759403, 0.99959350, 1.68359375, 2.36759400, 2.77959490,
            1.58368814, 1.99568701, 2.67968750, 3.36368799, 3.77568913,
            3.22431374, 3.63631153, 4.32031250, 5.00431347, 5.41631508,
            4.22040796, 4.63240528, 5.31640625, 6.00040770, 6.41240883,
        ], size(out))
        @test maximum(abs, NeuralFeatures.resize_bicubic!(out, x) - torch) <= 4f-6
        @test minimum(out) < minimum(x) && maximum(out) > maximum(x)
        @test NeuralFeatures.resize_bicubic!(similar(x), x) == x
        singleton = fill(-2f0, 1, 1, 2, 2)
        @test NeuralFeatures.resize_bicubic!(zeros(Float32, 3, 7, 2, 2), singleton) ≈ fill(-2f0, 3, 7, 2, 2)
        patches = _roma_test_values(37, 37, 8, 2)
        pos = zeros(Float32, 41, 31, 8, 2)
        sx, sy = (41 + 0.1) / 37, (31 + 0.1) / 37
        @test maximum(abs, NeuralFeatures.resize_bicubic!(pos, patches; scale_x=sx, scale_y=sy) -
            _roma_test_bicubic(patches, 41, 31; sx, sy)) <= 5f-6
        @test _roma_test_allocated(() -> NeuralFeatures.resize_bicubic!(pos, patches; scale_x=sx, scale_y=sy)) == 0
        @test_throws ArgumentError NeuralFeatures.resize_bicubic!(out, x; scale_x=0.0)
        @test_throws DimensionMismatch NeuralFeatures.resize_bicubic!(zeros(Float32, 5, 4, 2, 1), x)
    end

    @testset "Depthwise" begin
        w = _roma_test_values(5, 5, 1, 2)
        b = Float32[-0.5, 0.25]
        for width in (1, 2, 3, 4, 1377, 1137, 569, 144, 24)
            x = _roma_test_values(width, 5, 2, 2)
            out = similar(x)
            @test NeuralFeatures.depthwise_conv2d!(out, x, w, b; relu=true) == _roma_test_depthwise(x, w, b; relu=true)
            @test _roma_test_allocated(() -> NeuralFeatures.depthwise_conv2d!(out, x, w, b; relu=true)) == 0
        end
        for channels in (1377, 1137, 569, 144, 24)
            x = _roma_test_values(7, 5, channels, 1)
            weights = _roma_test_values(5, 5, 1, channels; phase=14)
            @test NeuralFeatures.depthwise_conv2d!(similar(x), x, weights, nothing) ==
                _roma_test_depthwise(x, weights, nothing)
        end
        x = _roma_test_values(9, 7, 2, 2)
        w2 = _roma_test_values(3, 2, 1, 2)
        args = (; stride=(2, 1), padding=(1, 0), dilation=(2, 3))
        ref = _roma_test_depthwise(x, w2, nothing; args...)
        @test NeuralFeatures.depthwise_conv2d!(similar(ref), x, w2, nothing; args...) == ref
        @test_throws DimensionMismatch NeuralFeatures.depthwise_conv2d!(similar(x), x, zeros(Float32, 5, 5, 2, 2), b)
        @test_throws DimensionMismatch NeuralFeatures.depthwise_conv2d!(similar(x), x, w, Float32[1])
    end

    @testset "GP posterior" begin
        a, b, w, bias, ref = _roma_test_gp_case()
        bufs = _roma_test_gp_buffers()
        out = similar(ref)
        @test NeuralFeatures.roma_gp_posterior!(out, a, b, w, bias, bufs...) ≈ ref atol=1f-5
        @test _roma_test_allocated(() -> NeuralFeatures.roma_gp_posterior!(out, a, b, w, bias, bufs...)) == 0
        @test all(==(-77f0), bufs[1][5:end, :]) && all(==(-77f0), bufs[1][:, 5:end])
        @test all(==(-77f0), bufs[2][4:end, :]) && all(==(-77f0), bufs[2][:, 5:end])
        @test all(==(-77f0), bufs[3][5:end, :]) && all(==(-77f0), bufs[3][:, 4:end])
        @test bufs[5][3] == 0 && bufs[5][1] == bufs[5][2] && bufs[5][5] == -77f0
        @test_throws DimensionMismatch NeuralFeatures.roma_gp_posterior!(out, a, b, w, bias,
            zeros(Float32, 3, 3), bufs[2:end]...)
        # With rounded cosine similarity exactly one, Kyy is the singular all-ones matrix.
        @test_throws _ROMA_LA.PosDefException NeuralFeatures.roma_gp_posterior!(
            out, ones(Float32, 3, 1, 1, 1), ones(Float32, 2, 2, 1, 1), w, bias, bufs...;
            eps=eps(Float32) / 4, sigma_noise=0.0f0)
    end

    @testset "Classifier refinement" begin
        logits, ref = _roma_test_classifier_case()
        flow, cert = similar(ref), zeros(Float32, 5, 1, 1, 1)
        @test NeuralFeatures.roma_cls_to_flow_refine!(flow, cert, logits) ≈ ref atol=2f-6
        @test vec(cert) == logits[end, :]
        @test _roma_test_allocated(() -> NeuralFeatures.roma_cls_to_flow_refine!(flow, cert, logits)) == 0
        one_flow, one_cert = zeros(Float32, 1, 1, 2, 1), zeros(Float32, 1, 1, 1, 1)
        @test iszero(NeuralFeatures.roma_cls_to_flow_refine!(one_flow, one_cert, reshape(Float32[-2, 3], 2, 1); res=1))
        @test only(one_cert) == 3
        @test_throws ArgumentError NeuralFeatures.roma_cls_to_flow_refine!(flow, cert, logits; res=0)
    end

    @testset "Correlation and refiner packing" begin
        a, b, warp, w, bias = _roma_test_refiner_case()
        for radius in (0, 2, 3, 7)
            ref = _roma_test_corr(a, b, warp, radius)
            out = similar(ref)
            @test NeuralFeatures.roma_local_correlation!(out, a, b, warp, radius) ≈ ref atol=2f-6
            @test _roma_test_allocated(() -> NeuralFeatures.roma_local_correlation!(out, a, b, warp, radius)) == 0
            storage = fill(8f0, 4, 5, size(out, 3) + 2, 1)
            slice = view(storage, :, :, 2:(size(out, 3) + 1), :)
            @test NeuralFeatures.roma_local_correlation!(slice, a, b, warp, radius) == out
            @test all(==(8f0), storage[:, :, [1, size(storage, 3)], :])
            factor = radius == 0 ? 0.0f0 : 1.625f0
            expected = _roma_test_refiner_pack(a, b, warp, w, bias, factor, radius)
            packed = similar(expected)
            @test NeuralFeatures.roma_conv_refiner_pack!(packed, a, b, warp, w, bias, factor;
                local_corr_radius=radius) ≈ expected atol=2f-6
            @test _roma_test_allocated(() -> NeuralFeatures.roma_conv_refiner_pack!(packed, a, b, warp, w, bias, factor;
                local_corr_radius=radius)) == 0
        end
        @test_throws ArgumentError NeuralFeatures.roma_local_correlation!(similar(warp), a, b, warp, -1)
        @test_throws DimensionMismatch NeuralFeatures.roma_conv_refiner_pack!(similar(warp), a, b, warp, w, bias, 1f0)
    end

    @testset "Flow update and final DenseWarp" begin
        flow, cert, low, w, h, expected_warp, expected_conf = _roma_test_finalize_case()
        delta = _roma_test_values(3, 2, 3, 1)
        f, c = copy(flow), copy(cert)
        @test NeuralFeatures.roma_update_flow_cert!(f, c, delta, 4, w, h) === f
        @test f[:, :, 1, 1] == flow[:, :, 1, 1] .+ delta[:, :, 1, 1] ./ Float32(w)
        @test f[:, :, 2, 1] == flow[:, :, 2, 1] .+ delta[:, :, 2, 1] ./ Float32(h)
        @test c[:, :, 1, 1] == cert[:, :, 1, 1] .+ delta[:, :, 3, 1]
        @test _roma_test_allocated(() -> NeuralFeatures.roma_update_flow_cert!(f, c, delta, 4, w, h)) == 0
        warp, conf = similar(expected_warp), similar(expected_conf)
        @test NeuralFeatures.roma_finalize_dense_warp!(warp, conf, flow, cert, low, w, h) == expected_warp
        @test conf ≈ expected_conf atol=2f-7
        @test _roma_test_allocated(() -> NeuralFeatures.roma_finalize_dense_warp!(warp, conf, flow, cert, low, w, h)) == 0
        @test NeuralFeatures.roma_finalize_dense_warp!(warp, conf, flow, cert, zeros(Float32, 0, 0, 1, 1), w, h;
            attenuate_cert=false) == expected_warp
        @test conf[1] == 0.5f0 && conf[2] ≈ expected_conf[2] && conf[3] == 0
        @test conf[4] ≈ inv(1.0f0 + exp(-3f0))
        @test_throws DimensionMismatch NeuralFeatures.roma_finalize_dense_warp!(warp, conf, flow, cert, similar(flow), w, h)
    end
end

function _roma_test_attention(q, k, v, heads, scale)
    T = eltype(q)
    d = size(q, 1) ÷ heads
    out = similar(q)
    for h in 1:heads
        rows = ((h - 1) * d + 1):(h * d)
        logits = (transpose(Float32.(k[rows, :])) * Float32.(q[rows, :])) .* scale
        p = exp.(logits .- maximum(logits; dims=1))
        p ./= sum(p; dims=1)
        out[rows, :] .= Float32.(v[rows, :]) * Float32.(T.(p))
    end
    return out
end

@static if isdefined(Main, :CUDA)
    @testset "RoMa CUDA operators" begin
        let ext = Base.get_extension(NeuralFeatures, :NeuralFeaturesCUDAExt)
            CUDA.allowscalar(false)
            @testset "Bicubic and grouped convolution" begin
                patch = _roma_test_values(37, 37, 2, 1)
                sx, sy = (15 + 0.1) / 37, (11 + 0.1) / 37
                ref = _roma_test_bicubic(patch, 15, 11; sx, sy)
                for T in (Float32, Float16)
                    x = CUDA.CuArray(T.(patch))
                    out = CUDA.CuArray{T}(undef, size(ref))
                    @test maximum(abs, Array(ext.cuda_resize_bicubic!(out, x; scale_x=sx, scale_y=sy)) -
                        T.(ref)) <= (T === Float32 ? 3f-6 : eps(T))
                    @test Array(ext.cuda_resize_bicubic!(similar(x), x)) == T.(patch)
                    w, bias = _roma_test_values(5, 5, 1, 2), Float32[0.375, -0.25]
                    dw = CUDA.CuArray(T.(w))
                    db = CUDA.CuArray(reshape(T.(bias), 1, 1, 2, 1))
                    for width in (1377, 1137, 569, 144, 24)
                        xh = _roma_test_values(width, 5, 2, 2)
                        xd = CUDA.CuArray(T.(xh))
                        expected = T.(_roma_test_depthwise(xh, w, bias; relu=true))
                        @test Array(ext.cuda_depthwise_conv2d!(similar(xd), xd, dw, db; relu=true)) ≈ expected atol=eps(T)
                    end
                    for channels in (1377, 1137, 569, 144, 24)
                        xh = _roma_test_values(7, 5, channels, 1)
                        wh = _roma_test_values(5, 5, 1, channels; phase=14)
                        bh = _roma_test_values(channels; phase=23)
                        xd, wd = map(a -> CUDA.CuArray(T.(a)), (xh, wh))
                        bd = CUDA.CuArray(reshape(T.(bh), 1, 1, channels, 1))
                        expected = T.(_roma_test_depthwise(xh, wh, bh; relu=true))
                        @test maximum(abs, Array(ext.cuda_depthwise_conv2d!(similar(xd), xd, wd, bd; relu=true)) -
                            expected) <= eps(T)
                    end
                    xh = _roma_test_values(9, 7, 2, 2)
                    wh = _roma_test_values(3, 2, 1, 2)
                    args = (; stride=(2, 1), padding=(1, 0), dilation=(2, 3))
                    expected = T.(_roma_test_depthwise(xh, wh, nothing; args...))
                    gd = CUDA.CuArray{T}(undef, size(expected))
                    @test Array(ext.cuda_depthwise_conv2d!(gd, CUDA.CuArray(T.(xh)), CUDA.CuArray(T.(wh)), nothing;
                        args...)) ≈ expected atol=eps(T)
                end
            end

            @testset "GP and classifier" begin
                a, b, w, bias, ref = _roma_test_gp_case()
                bufs = map(CUDA.CuArray, _roma_test_gp_buffers())
                out = CUDA.CuArray{Float32}(undef, size(ref))
                da, db, dw, dbias = map(CUDA.CuArray, (a, b, w, bias))
                @test Array(ext.cuda_roma_gp_posterior!(out, da, db, dw, dbias, bufs...)) ≈ ref atol=1f-5
                @test all(==(-77f0), Array(bufs[1])[5:end, :]) && all(==(-77f0), Array(bufs[3])[:, 4:end])
                @test_throws _ROMA_LA.PosDefException ext.cuda_roma_gp_posterior!(
                    out, CUDA.ones(Float32, 3, 1, 1, 1), CUDA.ones(Float32, 2, 2, 1, 1), dw, dbias, bufs...;
                    eps=eps(Float32) / 4, sigma_noise=0.0f0)
                logits, expected = _roma_test_classifier_case()
                flow, cert = CUDA.CuArray{Float32}(undef, size(expected)), CUDA.zeros(Float32, 5, 1, 1, 1)
                @test Array(ext.cuda_roma_cls_to_flow_refine!(flow, cert, CUDA.CuArray(logits))) ≈ expected atol=2f-6
                @test vec(Array(cert)) == logits[end, :]
            end

            @testset "Refiner and final DenseWarp" begin
                a, b, warp, w, bias = _roma_test_refiner_case()
                da, db, dw, dweight, dbias = map(CUDA.CuArray, (a, b, warp, w, bias))
                for radius in (0, 2, 3, 7)
                    ref = _roma_test_corr(a, b, warp, radius)
                    out = CUDA.CuArray{Float32}(undef, size(ref))
                    @test Array(ext.cuda_roma_local_correlation!(out, da, db, dw, radius)) ≈ ref atol=2f-6
                    expected = _roma_test_refiner_pack(a, b, warp, w, bias, 1.625f0, radius)
                    packed = CUDA.CuArray{Float32}(undef, size(expected))
                    @test Array(ext.cuda_roma_conv_refiner_pack!(packed, da, db, dw, dweight, dbias, 1.625f0;
                        local_corr_radius=radius)) ≈ expected atol=2f-6
                end
                storage = CUDA.fill(8f0, 5, 5, 27, 1)
                slice = view(storage, 1:4, :, 2:26, :)
                ext.cuda_roma_local_correlation!(slice, da, db, dw, 2)
                @test Array(storage)[1:4, :, 2:26, :] ≈ _roma_test_corr(a, b, warp, 2) atol=2f-6
                @test all(==(8f0), Array(storage)[5, :, :, :])
                flow, cert, low, w, h, expected_warp, expected_conf = _roma_test_finalize_case()
                f, c, l = map(CUDA.CuArray, (flow, cert, low))
                delta = _roma_test_values(3, 2, 3, 1)
                target, conf = CUDA.CuArray{Float32}(undef, size(expected_warp)), CUDA.CuArray{Float32}(undef, size(expected_conf))
                @test Array(ext.cuda_roma_finalize_dense_warp!(target, conf, f, c, l, w, h)) == expected_warp
                @test Array(conf) ≈ expected_conf atol=2f-7
                @test Array(ext.cuda_roma_finalize_dense_warp!(target, conf, f, c, CUDA.zeros(Float32, 0, 0, 1, 1), w, h;
                    attenuate_cert=false)) == expected_warp
                @test Array(conf)[1] == 0.5f0
                fh, ch = copy(flow), copy(cert)
                NeuralFeatures.roma_update_flow_cert!(fh, ch, delta, 2, w, h)
                @test Array(ext.cuda_roma_update_flow_cert!(f, c, CUDA.CuArray(delta), 2, w, h)) ≈ fh atol=2f-7
                @test Array(c) == ch
            end

            @testset "Transformer projections, attention and residual" begin
                for T in (Float32, Float16)
                    w = T.(_roma_test_values(7, 4096))
                    x = T.(_roma_test_values(4096, 5; phase=8))
                    bias = T.(_roma_test_values(7))
                    dw, dx, db = map(CUDA.CuArray, (w, x, bias))
                    out = CUDA.CuArray{T}(undef, 7, 5)
                    ref = T.(Float32.(w) * Float32.(x))
                    @test Array(ext.cuda_roma_linear!(out, dx, dw, nothing)) ≈ ref atol=eps(T)
                    @test Array(ext.cuda_roma_linear!(out, dx, dw, db; pedantic=false)) ≈ ref .+ bias atol=eps(T)
                    q = T.(_roma_test_values(8, 5))
                    k = T.(_roma_test_values(8, 4; phase=3))
                    v = T.(_roma_test_values(8, 4; phase=7))
                    dq, dk, dv = map(CUDA.CuArray, (q, k, v))
                    y = similar(dq)
                    scratch = CUDA.zeros(Float32, 6, 3)
                    probs = CUDA.zeros(T, 7, 2)
                    @test Array(ext.cuda_roma_sdpa!(y, dq, dk, dv, scratch, probs; num_heads=2, scale=0.5f0)) ≈
                        _roma_test_attention(q, k, v, 2, 0.5f0) atol=3eps(T)
                    empty = CUDA.zeros(T, 8, 0)
                    @test iszero(Array(ext.cuda_roma_sdpa!(y, dq, empty, empty, scratch, probs; num_heads=2, scale=0.5f0)))
                    gamma = T.(_roma_test_values(8; phase=17))
                    dg = CUDA.CuArray(gamma)
                    @test Array(ext.cuda_roma_layerscale_add!(copy(dq), dq, nothing)) == q .+ q
                    @test Array(ext.cuda_roma_layerscale_add!(copy(dq), dq, dg)) ≈
                        T.(Float32.(q) .+ Float32.(gamma) .* Float32.(q)) atol=eps(T)
                    if T === Float16
                        beta = T.(_roma_test_values(8; phase=29))
                        dbeta = CUDA.CuArray(beta)
                        normalized = Matrix{Float32}(undef, size(q))
                        NeuralFeatures.layernorm!(normalized, Float32.(q), Float32.(gamma), Float32.(beta); eps=1f-6)
                        @test Array(ext.cuda_layernorm!(y, dq, dg, dbeta; eps=1f-6)) ≈ T.(normalized) atol=2eps(T)
                        gelu = NeuralFeatures.gelu!(similar(normalized), Float32.(q))
                        @test Array(ext.cuda_gelu!(y, dq)) ≈ T.(gelu) atol=2eps(T)
                    end
                end
            end
        end
    end
end
