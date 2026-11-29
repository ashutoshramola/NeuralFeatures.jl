struct _CountingMatcherSpec{R} <: NeuralFeatures.AbstractImageMatcherSpec
    result::R
    calls::Base.RefValue{Int}
end
_CountingMatcherSpec(result) = _CountingMatcherSpec(result, Ref(0))

function NeuralFeatures.prepare(spec::_CountingMatcherSpec; context=NeuralFeatures.InferenceContext(), checkpoint_path=nothing)
    return NeuralFeatures.PreparedModel(spec, context, checkpoint_path)
end

struct _CountingMatcherWorkspace <: NeuralFeatures.AbstractWorkspace
    shape::Tuple{Int,Int}
end

function NeuralFeatures.workspace(::NeuralFeatures.PreparedModel{<:_CountingMatcherSpec}; height, width, batch=1)
    return _CountingMatcherWorkspace((height, width))
end

function NeuralFeatures.match_images(model::NeuralFeatures.PreparedModel{<:_CountingMatcherSpec},
                                     a::NeuralFeatures._InferenceImage, b::NeuralFeatures._InferenceImage)
    model.spec.calls[] += 1
    return model.spec.result
end

function NeuralFeatures.match_images!(ws::_CountingMatcherWorkspace, model::NeuralFeatures.PreparedModel{<:_CountingMatcherSpec},
                                      a::NeuralFeatures._InferenceImage, b::NeuralFeatures._InferenceImage)
    ws.shape == NeuralFeatures._image_hw(a) == NeuralFeatures._image_hw(b) || throw(DimensionMismatch("mock workspace shape"))
    return NeuralFeatures.match_images(model, a, b)
end

function _adaptive_test_coordinates(; clustered=false)
    points = Float32[x for x in 1:2, y in 1:16]
    for j in 0:15
        points[1, j + 1] = 12 + (j % 4) * (clustered ? 2 : 26)
        points[2, j + 1] = 5 + (j ÷ 4) * (clustered ? 2 : 26)
    end
    return NeuralFeatures.CoordinateMatches(points, points .+ Float32[1, 2], fill(0.8f0, size(points, 2)))
end

function _adaptive_test_dense()
    warp = Array{Float32,3}(undef, 2, 4, 4)
    for j in 1:4, i in 1:4
        warp[:, i, j] .= (0.5f0 + (i - 0.5f0) * 32, 0.5f0 + (j - 0.5f0) * 24)
    end
    conf = fill(0.7f0, 4, 4)
    conf[1, 1] = 0.2f0
    return NeuralFeatures.DenseWarp(warp, conf, (96, 128), (96, 128))
end

function _adaptive_same(a, b)
    return a.keypoints_a == b.keypoints_a && a.keypoints_b == b.keypoints_b && a.scores == b.scores
end

@testset "AdaptivePipeline and direct ImageCore inference" begin
    @testset "Specification and checkpoint routing" begin
        f = _CountingMatcherSpec(_adaptive_test_coordinates())
        s = _CountingMatcherSpec(_adaptive_test_dense())
        spec = NeuralFeatures.AdaptivePipeline(f, s)
        @test (spec.min_inliers, spec.min_coverage, spec.geometry) == (30, 0.15f0, :fundamental)
        @test (spec.ransac_threshold, spec.max_ransac_iters, spec.coverage_grid) == (3f0, 1000, (8, 8))
        @test (spec.dense_samples, spec.dense_threshold) == (5000, 0f0)
        for invalid in ((min_inliers=-1,), (min_coverage=NaN,), (min_coverage=1.01,),
                        (geometry=:affine,), (ransac_threshold=0,), (ransac_threshold=Inf,),
                        (max_ransac_iters=0,), (coverage_grid=(8, 0),), (dense_samples=0,),
                        (dense_threshold=-1,), (dense_threshold=1.01,))
            @test_throws ArgumentError NeuralFeatures.AdaptivePipeline(f, s; invalid...)
        end
        @test_throws ArgumentError prepare(spec; checkpoint_path="single.safetensors")
        @test_throws ArgumentError prepare(spec; checkpoint_path=(other="wrong",))
        @test prepare(spec; checkpoint_path=(fast="first",)).weights.fast.weights == "first"
        @test prepare(spec; checkpoint_path=(fast="first",)).weights.fallback.weights === nothing
        nested = NeuralFeatures.AdaptivePipeline(spec, s)
        loaded = prepare(nested; checkpoint_path=(fast=(fast="FF", fallback="FS"), fallback="S"))
        @test loaded.weights.fast.weights.fast.weights == "FF"
        @test loaded.weights.fast.weights.fallback.weights == "FS"
        @test loaded.weights.fallback.weights == "S"

        cpu = prepare(f)
        half = prepare(s; context=NeuralFeatures.InferenceContext(NeuralFeatures.CPU(); precision=NeuralFeatures.FP16()))
        g0 = prepare(f; context=NeuralFeatures.InferenceContext(NeuralFeatures.CUDABackend(0)))
        g1 = prepare(s; context=NeuralFeatures.InferenceContext(NeuralFeatures.CUDABackend(1)))
        @test_throws ArgumentError prepare(cpu, half)
        @test_throws ArgumentError prepare(cpu, g0)
        @test_throws ArgumentError prepare(g0, g1)
    end

    @testset "Acceptance, escalation and caller workspace" begin
        img = zeros(Float32, 96, 128)
        broad = _adaptive_test_coordinates()
        f = _CountingMatcherSpec(broad)
        s = _CountingMatcherSpec(_adaptive_test_coordinates(; clustered=true))
        fast, fallback = prepare(f), prepare(s)
        opts = (geometry=:homography, min_inliers=12, min_coverage=0.1f0, coverage_grid=(4, 4))
        accepted = prepare(fast, fallback; opts...)
        @test (@inferred match_images(accepted, img, img)) === broad
        @test (f.calls[], s.calls[]) == (1, 0)

        ws = NeuralFeatures.workspace(accepted; height=96, width=128)
        @test_throws ArgumentError NeuralFeatures.workspace(accepted; height=96, width=128, batch=2)
        @test_throws DimensionMismatch NeuralFeatures.match_images!(ws, accepted, img[1:2, :], img)
        ws.in_use[] = true
        @test_throws ErrorException NeuralFeatures.match_images!(ws, accepted, img, img)
        ws.in_use[] = false
        Base.ScopedValues.@with NeuralFeatures.DIAGNOSTICS => true begin
            @test_logs (:info, "AdaptivePipeline selected fast") NeuralFeatures.match_images!(ws, accepted, img, img)
        end
        @test (f.calls[], s.calls[]) == (2, 0)

        stricter = prepare(fast, fallback; opts..., min_inliers=100)
        Base.ScopedValues.@with NeuralFeatures.DIAGNOSTICS => true begin
            @test_logs (:info, "AdaptivePipeline selected fallback") match_images(stricter, img, img)
        end
        @test (f.calls[], s.calls[]) == (3, 1)

        clustered = _CountingMatcherSpec(s.result)
        wider = _CountingMatcherSpec(broad)
        coverage = prepare(prepare(clustered), prepare(wider); opts...)
        v = NeuralFeatures.verify_matches(clustered.result; model=:homography, image_size_a=size(img), grid=(4, 4))
        @test v.num_inliers == 16 && v.coverage == 1f0 / 16
        @test NeuralFeatures.match_images!(ws, coverage, img, img) === broad
        @test (clustered.calls[], wider.calls[]) == (1, 1)

        d = _CountingMatcherSpec(_adaptive_test_dense())
        sampled = NeuralFeatures.sample_matches(d.result; num_samples=12, threshold=0.3f0)
        dense_opts = (geometry=:homography, min_inliers=10, min_coverage=0.1f0, dense_samples=12, dense_threshold=0.3f0)
        from_dense = prepare(prepare(d), fallback; dense_opts...)
        dense_ws = NeuralFeatures.workspace(from_dense; height=96, width=128)
        @test _adaptive_same(@inferred(NeuralFeatures.match_images!(dense_ws, from_dense, img, img)), sampled)
        @test (d.calls[], s.calls[]) == (1, 1)
        to_dense = prepare(fast, prepare(d); dense_opts..., min_inliers=100)
        @test _adaptive_same(@inferred(match_images(to_dense, img, img)), sampled)
        @test d.calls[] == 2 && length(sampled.scores) == 12
    end

    @testset "Image dimensions in every layout" begin
        @test NeuralFeatures._image_hw(zeros(Float32, 3, 5)) == (3, 5)
        for (layout, dims) in ((:HW, (3, 5)), (:HWC, (3, 5, 3)), (:CHW, (3, 3, 5)),
                               (:WHC, (5, 3, 3)), (:NCHW, (1, 3, 3, 5)), (:WHCB, (5, 3, 3, 1)))
            @test NeuralFeatures._image_hw(NeuralFeatures.ImageTensor(zeros(Float32, dims), layout)) == (3, 5)
        end
    end

    dl = joinpath(@__DIR__, "fixtures", "downloads")
    xf_path, tiny_path, loftr_path = joinpath.(Ref(dl), ("xfeat.safetensors", "tiny_roma_v1_outdoor.safetensors", "loftr_outdoor.safetensors"))
    if isfile(xf_path)
        @testset "Real CPU stages and ImageCore dispatch" begin
            h, w = 64, 80
            img = rand(Random.Xoshiro(551), Float32, h, w)
            gray = ImageCore.Gray{ImageCore.N0f8}.(img)
            rgb = map(v -> ImageCore.RGB{ImageCore.N0f8}(v, v, v), img)
            xf = prepare(NeuralFeatures.XFeat(); checkpoint_path=xf_path)
            ews = NeuralFeatures.workspace(xf; height=h, width=w)
            fa = extract(xf, gray)
            @test fa.keypoints == extract(xf, NeuralFeatures.ImageTensor(gray)).keypoints
            @test extract(xf, rgb).keypoints == extract(xf, NeuralFeatures.ImageTensor(rgb)).keypoints
            @test NeuralFeatures.extract!(ews, xf, gray).descriptors == fa.descriptors
            out = NeuralFeatures.Features(fa.family, similar(fa.keypoints), similar(fa.scores), similar(fa.descriptors), fa.image_size)
            @test NeuralFeatures.extract!(out, ews, xf, gray) === out
            @test out.keypoints == fa.keypoints && out.descriptors == fa.descriptors && out.scores == fa.scores
            nested = NeuralFeatures.AdaptivePipeline(
                NeuralFeatures.FeaturePipeline(NeuralFeatures.XFeat(), NeuralFeatures.MutualNearestNeighbors()), NeuralFeatures.XFeatStar(),
            )
            prepared = prepare(nested; checkpoint_path=(fast=(extractor=xf_path,), fallback=xf_path))
            @test prepared.weights.fast.spec isa NeuralFeatures.FeaturePipeline

            star = prepared.weights.fallback
            sws = NeuralFeatures.workspace(star; height=h, width=w)
            @test_throws ArgumentError NeuralFeatures.workspace(star; height=31, width=w)
            @test_throws ArgumentError NeuralFeatures.workspace(star; height=h, width=w, batch=2)
            @test_throws DimensionMismatch NeuralFeatures.match_images!(sws, star, img, img[:, 1:64])
            it = NeuralFeatures.ImageTensor(rgb)
            for (a, b) in ((gray, rgb), (gray, it), (img, rgb))
                xa = a isa AbstractMatrix{<:Real} ? a : NeuralFeatures.ImageTensor(a)
                xb = b isa NeuralFeatures.ImageTensor ? b : NeuralFeatures.ImageTensor(b)
                reference = match_images(star, xa, xb)
                @test _adaptive_same(match_images(star, a, b), reference)
                @test _adaptive_same(NeuralFeatures.match_images!(sws, star, a, b), reference)
            end

            if isfile(tiny_path)
                tiny = prepare(NeuralFeatures.TinyRoMa(); checkpoint_path=tiny_path)
                fast = prepare(star, tiny; geometry=:homography, min_inliers=8, min_coverage=0.05f0, dense_samples=24)
                expected = match_images(star, img, img)
                @test NeuralFeatures.verify_matches(expected; model=:homography, image_size_a=(h,w)).num_inliers >= 8
                @test _adaptive_same(match_images(fast, img, img), expected)
                forced = prepare(star, tiny; geometry=:homography, min_inliers=100_000, dense_samples=24)
                aws = NeuralFeatures.workspace(forced; height=h, width=w)
                fallback = NeuralFeatures.sample_matches(match_images(tiny, img, img); num_samples=24)
                @test length(fallback.scores) == 24
                @test _adaptive_same(NeuralFeatures.match_images!(aws, forced, img, img), fallback)
            end
            if isfile(loftr_path)
                loftr = prepare(NeuralFeatures.LoFTR(); checkpoint_path=loftr_path)
                forced = prepare(star, loftr; geometry=:homography, min_inliers=100_000)
                @test _adaptive_same(match_images(forced, img, img), match_images(loftr, img, img))
            end
        end
    end
end
