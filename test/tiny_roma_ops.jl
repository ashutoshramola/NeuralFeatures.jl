function _tiny_roma_ops_allocated(f::F) where {F}
    f()
    return @allocated f()
end

function _tiny_roma_ops_correlation_case()
    a = reshape(Float32[mod(13i, 17) - 8 for i in 0:17] ./ 8, 3, 2, 3, 1)
    b = reshape(Float32[mod(7i, 19) - 9 for i in 0:95] ./ 8, 8, 4, 3, 1)
    # Pinned TinyRoMa.corr_volume and pos_embed outputs in NCHW flatten order.
    strided = reshape(Float32[
        -0.27599725, -0.4343027, 0.62272376, 0.6249982, -0.30077875, 0.12500232,
        -0.1750645, -0.50808936, -0.74695134, -0.24999946, -0.1816116, -0.2499964,
    ], 3, 2, 2, 1)
    exact = reshape(Float32[
        0.065771326, -0.09346316, -0.046064358, 0.01369484, 0.05450672, 0.05591239,
        -0.02032641, 0.013074474, 0.011230625, -0.022801928, -0.021426208, 0.013571352,
    ], 3, 2, 2, 1)
    return a, b, strided, exact
end

function _tiny_roma_ops_wide_correlation_case()
    a = reshape(Float32[mod(13i, 17) - 8 for i in 0:15] ./ 8, 2, 2, 4, 1)
    b = reshape(Float32[mod(7i, 19) - 9 for i in 0:1279] ./ 8, 20, 16, 4, 1)
    # Pinned model with 320 target tokens and non-dyadic grid coordinates.
    strided = reshape(Float32[
        -0.04962873, -0.14885522, 0.14994095, -0.3342065,
        -0.9342011, -0.92886466, -0.93719196, -0.8950464,
    ], 2, 2, 2, 1)
    exact = reshape(Float32[
        0.005288286, -0.00699387, -0.0020482214, 0.001943728,
        -0.0012197942, 0.00019040704, -3.2022595f-5, -0.00041495264,
    ], 2, 2, 2, 1)
    return a, b, strided, exact
end

function _tiny_roma_ops_pack_case()
    a = reshape(Float32.(13:24), 3, 2, 2, 1)
    b = reshape(Float32.(1:12), 3, 2, 2, 1)
    flow = reshape(Float32[-1,0,1,-2,0.25,0.5, 0,-1,1,0,0.5,-0.7, 9,9,9,9,9,9], 3, 2, 3, 1)
    # PyTorch grid_sample with bilinear, zero padding and align_corners=false.
    warped = reshape(Float32[1.25,1,1.5,0,5.375,2.2, 4.25,4,3,0,11.375,7], 3, 2, 2, 1)
    return a, b, flow, warped
end

function _tiny_roma_ops_coverage_case(; unique::Bool=false)
    W, H = 33, 19
    warp = Array{Float32}(undef, 2, W, H)
    conf = zeros(Float32, W, H)
    for j in 1:H, i in 1:W
        warp[1,i,j] = 0.5f0 + Float32(mod(i, 10))
        warp[2,i,j] = 0.5f0 + Float32(mod(j, 8))
    end
    conf[1,1], conf[2,1], conf[3,1] = 0.99f0, 0.98f0, 0.97f0 # same source bin
    conf[4,1], conf[7,1] = 0.8f0, unique ? 0.79f0 : 0.8f0
    conf[33,19], conf[1,3], conf[1,4] = 0.7f0, 0.6f0, 0.5f0
    warp[1,33,19], warp[2,33,19] = 9.5f0, 7.5f0 # upper pixel-footprint endpoints
    conf[20,19], conf[21,19], conf[22,19], conf[23,19] = 1.0f0, 1.0f0, Inf32, NaN32
    warp[1,20,19], warp[2,21,19] = 9.5001f0, NaN32
    return NeuralFeatures.DenseWarp(warp, conf, (101, 245), (7, 9))
end

function _tiny_roma_ops_check_samples(out, w, locations)
    W, H = size(w.confidence)
    H_a, W_a = w.size_a
    expected_a = Float32[0.5f0 + (Float32(i) - 0.5f0) * W_a / W for (i,j) in locations]
    expected_y = Float32[0.5f0 + (Float32(j) - 0.5f0) * H_a / H for (i,j) in locations]
    @test out.keypoints_a[1,:] == expected_a
    @test out.keypoints_a[2,:] == expected_y
    @test out.keypoints_b == hcat((w.warp[:, i, j] for (i,j) in locations)...)
    @test out.scores == [w.confidence[i,j] for (i,j) in locations]
end

function _tiny_roma_ops_golden_output()
    path = joinpath(@__DIR__, "fixtures", "downloads", "phase3b_golden.safetensors")
    isfile(path) || return nothing
    st = NeuralFeatures.SafeTensors
    f = st.load_safetensors(path)
    flow = st.read_tensor(f, "tiny_case1_flow_4")::Array{Float32,4}
    cert = st.read_tensor(f, "tiny_case1_cert_4")::Array{Float32,4}
    warp = st.read_tensor(f, "tiny_case1_warp_px")::Array{Float32,3}
    conf = st.read_tensor(f, "tiny_case1_conf")::Matrix{Float32}
    return (; flow, cert, warp, conf)
end

@testset "TinyRoMa CPU operators" begin
    @test !NeuralFeatures.TinyRoMa().exact_softmax
    @test NeuralFeatures.TinyRoMa(exact_softmax=true).exact_softmax
    @test_throws ArgumentError NeuralFeatures.TinyRoMa(variant=:indoor)

    @testset "Correlation and position expectation" begin
        a, b, strided, exact = _tiny_roma_ops_correlation_case()
        out = similar(strided)
        corr = fill(-99.0f0, 35, 8)
        for (mode, expected) in ((false, strided), (true, exact))
            @test NeuralFeatures.tiny_roma_corr_pos_embed!(out, a, b, corr; exact_softmax=mode) === out
            @test maximum(abs, out - expected) <= 5f-7
            @test corr[1:32,1:6] ≈ reshape(b,32,3) * transpose(reshape(a,6,3)) ./ sqrt(3f0)
            @test all(==(-99.0f0), corr[33:end,:]) && all(==(-99.0f0), corr[:,7:end])
            @test _tiny_roma_ops_allocated(() ->
                NeuralFeatures.tiny_roma_corr_pos_embed!(out, a, b, corr; exact_softmax=mode)) == 0
        end
        # This tie takes the first raster index. The extra zero logit and the
        # sole low-resolution zero logit each get half the probability.
        tie, aa, bb = zeros(Float32,1,1,2,1), zeros(Float32,1,1,1,1), zeros(Float32,4,4,1,1)
        @test all(==(-0.375f0), NeuralFeatures.tiny_roma_corr_pos_embed!(tie, aa, bb, zeros(Float32,16,1)))
        @test all(iszero, NeuralFeatures.tiny_roma_corr_pos_embed!(tie, aa, bb, zeros(Float32,16,1); exact_softmax=true))
        @test_throws ArgumentError NeuralFeatures.tiny_roma_corr_pos_embed!(out, a, b[1:7,:,:,:], corr)
        @test_throws DimensionMismatch NeuralFeatures.tiny_roma_corr_pos_embed!(out, a, b, zeros(Float32,31,6))
        a_wide, b_wide, strided_wide, exact_wide = _tiny_roma_ops_wide_correlation_case()
        for (mode, expected) in ((false, strided_wide), (true, exact_wide))
            result = NeuralFeatures.tiny_roma_corr_pos_embed!(similar(expected), a_wide, b_wide,
                                                               zeros(Float32,320,4); exact_softmax=mode)
            @test maximum(abs, result - expected) <= 5f-7
        end
    end

    @testset "Warp, refinement and output" begin
        a, b, flow, expected = _tiny_roma_ops_pack_case()
        packed = zeros(Float32,3,2,6,1)
        @test NeuralFeatures.tiny_roma_warp_and_pack!(packed, a, b, flow) === packed
        @test packed[:,:,1:2,:] == a
        @test packed[:,:,3:4,:] ≈ expected atol=2f-6
        @test packed[:,:,5:6,:] == flow[:,:,1:2,:]
        @test _tiny_roma_ops_allocated(() -> NeuralFeatures.tiny_roma_warp_and_pack!(packed, a, b, flow)) == 0
        @test_throws DimensionMismatch NeuralFeatures.tiny_roma_warp_and_pack!(a, a, b, flow)

        base = copy(flow)
        delta = reshape(Float32.(1:18) ./ 16,3,2,3,1)
        expected_update = base .+ delta .* reshape(Float32[2f0/64,2f0/96,1],1,1,3,1)
        out = similar(base)
        @test NeuralFeatures.tiny_roma_update_matches!(out, base, delta, 64, 96) === out
        @test out == expected_update
        @test _tiny_roma_ops_allocated(() -> NeuralFeatures.tiny_roma_update_matches!(out, base, delta, 64, 96)) == 0
        @test NeuralFeatures.tiny_roma_update_matches!(base, base, delta, 64, 96) === base
        @test base == expected_update
        @test_throws ArgumentError NeuralFeatures.tiny_roma_update_matches!(out, base, delta, 0, 96)

        cert = reshape(Float32[-Inf,-2,-1,0,1,Inf],3,2,1,1)
        warp, conf = zeros(Float32,2,3,2), zeros(Float32,3,2)
        @test NeuralFeatures.tiny_roma_to_dense_warp!(warp, conf, flow, cert, 9, 7) === warp
        @test warp[1,1,1] == 0.5f0 && warp[1,3,1] == 9.5f0
        @test warp[2,2,1] == 0.5f0 && warp[2,3,1] == 7.5f0
        @test warp[1,1,2] < 0.5f0
        @test vec(conf) == inv.(1.0f0 .+ exp.(-vec(cert)))
        @test _tiny_roma_ops_allocated(() -> NeuralFeatures.tiny_roma_to_dense_warp!(warp, conf, flow, cert, 9, 7)) == 0
    end

    @testset "PyTorch output fixture" begin
        g = _tiny_roma_ops_golden_output()
        if g === nothing
            @test_skip g !== nothing
        else
            W, H = size(g.conf)
            flow, cert = zeros(Float32,W,H,2,1), zeros(Float32,W,H,1,1)
            NeuralFeatures.resize_bilinear!(flow, g.flow)
            NeuralFeatures.resize_bilinear!(cert, g.cert)
            warp, conf = similar(g.warp), similar(g.conf)
            NeuralFeatures.tiny_roma_to_dense_warp!(warp, conf, flow, cert, W, H)
            @test maximum(abs, warp - g.warp) <= 3f-5
            @test maximum(abs, conf - g.conf) <= 2f-6
        end
    end
end

@testset "DenseWarp deterministic CPU sampling" begin
    w = _tiny_roma_ops_coverage_case()
    three = NeuralFeatures.sample_matches(w; num_samples=3, threshold=0.5)
    _tiny_roma_ops_check_samples(three, w, [(1,1),(4,1),(7,1)])
    six = NeuralFeatures.sample_matches(w; num_samples=6, threshold=0.5)
    _tiny_roma_ops_check_samples(six, w, [(1,1),(2,1),(4,1),(7,1),(33,19),(1,3)])
    all_matches = NeuralFeatures.sample_matches(w; threshold=0.5)
    _tiny_roma_ops_check_samples(all_matches, w, [(1,1),(2,1),(3,1),(4,1),(7,1),(33,19),(1,3)])
    empty = NeuralFeatures.sample_matches(w; threshold=1)
    @test size(empty.keypoints_a) == size(empty.keypoints_b) == (2,0) && isempty(empty.scores)
    empty_warp = NeuralFeatures.DenseWarp(zeros(Float32,2,0,2), zeros(Float32,0,2), (4,4), (4,4))
    @test isempty(NeuralFeatures.sample_matches(empty_warp).scores)
    for bad_threshold in (-eps(Float32), 1.1, Inf, NaN)
        @test_throws ArgumentError NeuralFeatures.sample_matches(w; threshold=bad_threshold)
    end
    @test_throws ArgumentError NeuralFeatures.sample_matches(w; num_samples=0)
    @test_throws ArgumentError NeuralFeatures.sample_matches(NeuralFeatures.DenseWarp(w.warp,w.confidence,(0,4),w.size_b))
    @test_throws DimensionMismatch NeuralFeatures.sample_matches(NeuralFeatures.DenseWarp(w.warp,zeros(Float32,19,33),w.size_a,w.size_b))
end

# The CUDA runner loads the extension before including this file.
let ext = Base.get_extension(NeuralFeatures, :NeuralFeaturesCUDAExt)
    if ext !== nothing && isdefined(ext, :cuda_tiny_roma_corr_pos_embed!) && ext.CUDA.functional()
        cuda = ext.CUDA
        cuda.allowscalar(false)
        @testset "TinyRoMa CUDA operators" begin
            device(x) = cuda.CuArray(x)
            a, b, strided, exact = _tiny_roma_ops_correlation_case()
            for T in (Float32, Float16), (mode, expected) in ((false, strided), (true, exact))
                out = cuda.zeros(Float32,3,2,2,1)
                corr = device(fill(-99.0f0,35,8))
                @test ext.cuda_tiny_roma_corr_pos_embed!(out, device(T.(a)), device(T.(b)), corr; exact_softmax=mode) === out
                @test maximum(abs, Array(out) - expected) <= 5f-7
                @test all(==(-99.0f0), Array(corr)[33:end,:]) && all(==(-99.0f0), Array(corr)[:,7:end])
            end
            tie = cuda.zeros(Float32,1,1,2,1)
            aa, bb = cuda.zeros(Float32,1,1,1,1), cuda.zeros(Float32,4,4,1,1)
            @test all(==(-0.375f0), Array(ext.cuda_tiny_roma_corr_pos_embed!(tie, aa, bb, cuda.zeros(Float32,16,1))))
            @test all(iszero, Array(ext.cuda_tiny_roma_corr_pos_embed!(tie, aa, bb, cuda.zeros(Float32,16,1); exact_softmax=true)))
            a_wide, b_wide, strided_wide, exact_wide = _tiny_roma_ops_wide_correlation_case()
            for (mode, expected) in ((false, strided_wide), (true, exact_wide))
                result = ext.cuda_tiny_roma_corr_pos_embed!(cuda.zeros(Float32,2,2,2,1), device(a_wide), device(b_wide),
                                                             cuda.zeros(Float32,320,4); exact_softmax=mode)
                @test maximum(abs, Array(result) - expected) <= 5f-7
            end
            a, b, flow, warped = _tiny_roma_ops_pack_case()
            for T in (Float32, Float16)
                out = cuda.zeros(T,3,2,6,1)
                @test ext.cuda_tiny_roma_warp_and_pack!(out, device(T.(a)), device(T.(b)), device(flow)) === out
                @test Array(out)[:,:,1:2,:] == T.(a)
                @test Array(out)[:,:,3:4,:] ≈ T.(warped) atol=2f-6
                @test Array(out)[:,:,5:6,:] == T.(flow[:,:,1:2,:])
                delta = reshape(T.(1:18) ./ T(16),3,2,3,1)
                base = device(flow)
                expected = flow .+ Float32.(delta) .* reshape(Float32[2f0/64,2f0/96,1],1,1,3,1)
                @test ext.cuda_tiny_roma_update_matches!(base, base, device(delta), 64, 96) === base
                @test Array(base) == expected
            end
            g = _tiny_roma_ops_golden_output()
            if g === nothing
                @test_skip g !== nothing
            else
                W, H = size(g.conf)
                flow_up, cert_up = cuda.zeros(Float32,W,H,2,1), cuda.zeros(Float32,W,H,1,1)
                ext.cuda_resize_bilinear!(flow_up, device(g.flow))
                ext.cuda_resize_bilinear!(cert_up, device(g.cert))
                warp, conf = cuda.zeros(Float32,2,W,H), cuda.zeros(Float32,W,H)
                shared_flow, shared_cert = Array(flow_up), Array(cert_up)
                host_warp, host_conf = similar(g.warp), similar(g.conf)
                NeuralFeatures.tiny_roma_to_dense_warp!(host_warp, host_conf, shared_flow, shared_cert, W, H)
                @test ext.cuda_tiny_roma_to_dense_warp!(warp, conf, flow_up, cert_up, W, H) === warp
                @test Array(warp) == host_warp
                @test maximum(abs, Array(warp) - g.warp) <= 8f-5
                @test maximum(abs, Array(conf) - g.conf) <= 2f-6
            end
        end
        @testset "DenseWarp deterministic CUDA sampling" begin
            for unique in (false,true)
                w = _tiny_roma_ops_coverage_case(; unique)
                d = NeuralFeatures.DenseWarp(cuda.CuArray(w.warp), cuda.CuArray(w.confidence), w.size_a, w.size_b)
                for num_samples in (3, 6, 5000), threshold in (0.5f0, 1.0f0)
                    c = NeuralFeatures.sample_matches(w; num_samples, threshold)
                    result = NeuralFeatures.sample_matches(d; num_samples, threshold)
                    @test result.keypoints_a isa cuda.CuMatrix{Float32}
                    @test result.keypoints_b isa cuda.CuMatrix{Float32}
                    @test result.scores isa cuda.CuVector{Float32}
                    gpu = NeuralFeatures.to_host(result)
                    @test reinterpret(UInt32, c.keypoints_a) == reinterpret(UInt32, gpu.keypoints_a)
                    @test reinterpret(UInt32, c.keypoints_b) == reinterpret(UInt32, gpu.keypoints_b)
                    @test reinterpret(UInt32, c.scores) == reinterpret(UInt32, gpu.scores)
                end
                mixed = NeuralFeatures.DenseWarp(d.warp,w.confidence,w.size_a,w.size_b)
                @test_throws ArgumentError NeuralFeatures.sample_matches(mixed)
            end
            d = NeuralFeatures.DenseWarp(cuda.zeros(Float32,2,0,2), cuda.zeros(Float32,0,2), (4,4), (4,4))
            @test isempty(NeuralFeatures.sample_matches(d).scores)
        end
    end
end
