include("encoded_workspace.jl")

struct _Phase5MarkerSpec <: NeuralFeatures.AbstractImageMatcherSpec
    size_a::Tuple{Int,Int}
    size_b::Tuple{Int,Int}
    a::Matrix{Float32}
    b::Matrix{Float32}
end

function _phase5_mock_project(points, original_size, image)
    img = NeuralFeatures._to_whcb_f32(image)
    w, h = size(img, 1), size(img, 2)
    ho, wo = original_size
    flip = img[1, 1, 1, 1] > img[w, 1, 1, 1]
    result = similar(points)
    for j in axes(points, 2)
        x = flip ? wo + 1.0f0 - points[1, j] : points[1, j]
        result[1, j] = (x - 0.5f0) * Float32(w / wo) + 0.5f0
        result[2, j] = (points[2, j] - 0.5f0) * Float32(h / ho) + 0.5f0
    end
    return result
end

function NeuralFeatures.match_images(model::NeuralFeatures.PreparedModel{_Phase5MarkerSpec},
                                     a::NeuralFeatures._InferenceImage, b::NeuralFeatures._InferenceImage)
    spec = model.spec
    pa = _phase5_mock_project(spec.a, spec.size_a, a)
    pb = _phase5_mock_project(spec.b, spec.size_b, b)
    return NeuralFeatures.CoordinateMatches(pa, pb, Float32.(size(pa, 2):-1:1) ./ size(pa, 2))
end

function NeuralFeatures.prepare(spec::_Phase5MarkerSpec; context=NeuralFeatures.InferenceContext(), checkpoint_path=nothing)
    return NeuralFeatures.PreparedModel(spec, context, checkpoint_path)
end

struct _Phase5CountingExtractor <: NeuralFeatures.AbstractExtractorSpec
    calls::Base.RefValue{Int}
end

NeuralFeatures.descriptor_family(::_Phase5CountingExtractor) = NeuralFeatures.XFeatDescriptor()

function NeuralFeatures.extract(extractor::NeuralFeatures.PreparedModel{_Phase5CountingExtractor},
                                image::NeuralFeatures._InferenceImage)
    extractor.spec.calls[] += 1
    desc = zeros(Float32, 64, 2)
    desc[1, 1] = desc[2, 2] = 1f0
    return NeuralFeatures.Features(NeuralFeatures.XFeatDescriptor(), Float32[5 10; 6 10], ones(Float32, 2),
                                   desc, NeuralFeatures._image_hw(image))
end

function _phase5_compare(actual::NeuralFeatures.CoordinateMatches, expected::NeuralFeatures.CoordinateMatches)
    @test actual.keypoints_a ≈ expected.keypoints_a atol=2f-5 rtol=1f-6
    @test actual.keypoints_b ≈ expected.keypoints_b atol=2f-5 rtol=1f-6
    @test actual.scores ≈ expected.scores atol=2f-5 rtol=1f-6
end

function _phase5_compare(actual::NeuralFeatures.DenseWarp, expected::NeuralFeatures.DenseWarp)
    @test actual.size_a == expected.size_a && actual.size_b == expected.size_b
    @test actual.warp ≈ expected.warp atol=2f-5 rtol=1f-6
    @test actual.confidence ≈ expected.confidence atol=2f-5 rtol=1f-6
end

function _phase5_check_cache_parity(model, a, b)
    ea, eb = NeuralFeatures.encode_image(model, a), NeuralFeatures.encode_image(model, b)
    @test ea.image_size == NeuralFeatures._image_hw(a)
    @test eb.image_size == NeuralFeatures._image_hw(b)
    actual = NeuralFeatures.match_encoded(model, ea, eb)
    expected = match_images(model, a, b)
    _phase5_compare(actual, expected)
    if !(model.spec isa NeuralFeatures.XFeatStar)
        _check_encoded_workspace(model, ea, eb, a, b, expected, _phase5_compare)
    end
    return actual
end

@testset "Phase 5 multi-scale and encoding APIs" begin
    @testset "Multi-scale geometry and merge" begin
        img_a = Float32[x / 96 for y in 1:72, x in 1:96]
        img_b = Float32[x / 104 for y in 1:80, x in 1:104]
        a = Float32[8 28 44 54 66 80 83 20; 6 34 59 12 24 46 65 50]
        b = a .+ Float32[3, 4]
        b[:, end] .= (70, 10)
        spec = _Phase5MarkerSpec(size(img_a), size(img_b), a, b)
        base = prepare(spec)
        for bad in ((scales=(),), (scales=(0,),), (scales=(Inf,),), (scales=[1],), (scales=(:bad,),),
                    (merge_radius=-1,), (max_matches=0,), (geometry=:other,), (ransac_threshold=0,),
                    (max_ransac_iters=0,), (dense_samples=0,), (dense_threshold=2,))
            @test_throws ArgumentError NeuralFeatures.MultiScaleMatcher(spec; bad...)
        end
        @test_throws ArgumentError prepare(base; checkpoint_path="other")
        @test_throws ArgumentError prepare(base; context=NeuralFeatures.InferenceContext(NeuralFeatures.CUDABackend()))
        policy = NeuralFeatures.MultiScaleMatcher(spec; scales=(0.63, 1, 1.3), flip_horizontal=true)
        model = prepare(policy; checkpoint_path="forwarded")
        @test model.weights.weights == "forwarded"
        matches = @inferred match_images(model, img_a, img_b)
        @test matches.keypoints_a ≈ a atol=1f-5
        @test matches.keypoints_b ≈ b atol=1f-5
        @test issorted(matches.scores; rev=true)
        top = match_images(prepare(base; scales=(1.0,), max_matches=2), img_a, img_b)
        @test top.keypoints_a == a[:, 1:2]
        verify = prepare(base; scales=(0.8, 1.2), flip_horizontal=true, verify=true,
                         geometry=:homography, ransac_threshold=0.2)
        filtered = match_images(verify, img_a, img_b)
        @test filtered.keypoints_a ≈ a[:, 1:7] atol=1f-5
        @test filtered.keypoints_b ≈ b[:, 1:7] atol=1f-5

        same = prepare(_Phase5MarkerSpec(size(img_a), size(img_a), a, a))
        scale = prepare(same; scales=(1.0, 0.8), flip_horizontal=true)
        ws = NeuralFeatures.workspace(scale; height=72, width=96)
        saved = copy(img_a)
        for _ in 1:2
            @test NeuralFeatures.match_images!(ws, scale, img_a, img_a).keypoints_a ≈ a atol=1f-5
        end
        @test img_a == saved
        @test_throws DimensionMismatch NeuralFeatures.match_images!(ws, scale, img_a, img_b)
        @test_throws ArgumentError NeuralFeatures.workspace(scale; height=72, width=96, batch=2)
        adaptive = prepare(scale, same; min_inliers=0, min_coverage=0, geometry=:homography)
        @test match_images(adaptive, img_a, img_a).keypoints_a ≈ a atol=1f-5

        points = [(2f0, 3f0, 4f0, 5f0), (3f0, 3f0, 4f0, 5f0), (2f0, 3f0, 4f0, 7.5f0)]
        merged = NeuralFeatures._multiscale_merge(points, Float32[0.8, 0.9, 0.8], 1f0, 3)
        @test merged.keypoints_a == Float32[3 2; 3 3]
        @test merged.keypoints_b == Float32[4 4; 5 7.5]
        @test length(NeuralFeatures._multiscale_merge([points[1], points[1]], [0.5f0, 1f0], 0f0, 2).scores) == 1
    end

    @testset "Cache lookup, FIFO and ownership" begin
        ctr = Ref(0)
        spec = _Phase5CountingExtractor(ctr)
        ext = NeuralFeatures.PreparedModel(spec, NeuralFeatures.InferenceContext(), nothing)
        model = prepare(ext, NeuralFeatures.MutualNearestNeighbors())
        img = zeros(Float32, 32, 36)
        gray = ImageCore.Gray{ImageCore.N0f8}.(img)
        @test_throws ArgumentError NeuralFeatures.FeatureCache(model; max_entries=-1)
        cache = @inferred NeuralFeatures.FeatureCache(model; max_entries=2)
        @test isempty(cache) && cache.hits == cache.misses == 0
        first = @inferred NeuralFeatures.encode_image(cache, :first, gray)
        second = NeuralFeatures.encode_image(cache, :second, img)
        @test first.data.descriptors !== second.data.descriptors
        @test NeuralFeatures.encode_image(cache, :first, nothing) === first
        @test (cache.hits, cache.misses, ctr[]) == (1, 2, 2)
        rgb = fill(ImageCore.RGB{ImageCore.N0f8}(0.2, 0.3, 0.4), size(img))
        NeuralFeatures.encode_image(cache, :third, rgb)
        @test length(cache) == 2 && !haskey(cache, :first) && haskey(cache, :second) && haskey(cache, :third)
        result = NeuralFeatures.match_cached(cache, :second, nothing, :third, nothing)
        @test result.keypoints_a == first.data.keypoints
        @test (cache.hits, cache.misses, ctr[]) == (3, 3, 3)
        @test empty!(cache) === cache && isempty(cache) && cache.hits == cache.misses == 0
        gallery = [img, img, img]
        many = NeuralFeatures.match_many(model, img, gallery)
        @test length(many) == 3 && ctr[] == 7
        @test many[end].keypoints_b == result.keypoints_b
        cached = NeuralFeatures.match_many(cache, :query, img, [:a, :a, :b], gallery)
        @test length(cached) == 3 && ctr[] == 10
        @test (cache.hits, cache.misses) == (1, 3)
        @test_throws DimensionMismatch NeuralFeatures.match_many(cache, :query, img, [:a], gallery)
        wrong = NeuralFeatures.EncodedImage(first.spec, NeuralFeatures.InferenceContext(; precision=NeuralFeatures.FP16()),
                                           first.image_size, first.data)
        @test_throws ArgumentError NeuralFeatures.match_encoded(model, first, wrong)
    end

    @testset "Encoded matching rejects incompatible workspaces before decoding" begin
        ctx = NeuralFeatures.InferenceContext()
        spec = NeuralFeatures.TinyRoMa()
        model = NeuralFeatures.PreparedModel(spec, ctx, nothing)
        ws = NeuralFeatures.TinyRoMaCPUWorkspace(32, 40)
        bb = ws.bb_a
        data = NeuralFeatures._TinyRoMaEncoding(bb.b1_0, bb.b1_2, bb.b2_1, bb.feats)
        enc = NeuralFeatures.EncodedImage(spec, ctx, (32, 40), data)
        wrong_size = NeuralFeatures.EncodedImage(spec, ctx, (40, 32), data)
        @test_throws DimensionMismatch NeuralFeatures.match_encoded!(ws, model, enc, wrong_size)
        @test_throws ArgumentError NeuralFeatures.match_encoded!(NeuralFeatures.CPUWorkspace(), model, enc, enc)
        other = NeuralFeatures.PreparedModel(NeuralFeatures.TinyRoMa(; exact_softmax=true), ctx, nothing)
        @test_throws ArgumentError NeuralFeatures.match_encoded!(ws, other, enc, enc)
        NeuralFeatures._with_tiny_roma_lease(ws) do leased
            @test_throws ErrorException NeuralFeatures.match_encoded!(leased, model, enc, enc)
        end
    end

    @testset "Checkpoint-backed CPU matchers" begin
        dl = joinpath(@__DIR__, "fixtures", "downloads")
        paths = (xfeat=joinpath(dl, "xfeat.safetensors"), tiny=joinpath(dl, "tiny_roma_v1_outdoor.safetensors"),
                 loftr=joinpath(dl, "loftr_outdoor.safetensors"), aliked=joinpath(dl, "aliked_n16.safetensors"),
                 glue=joinpath(dl, "lightglue_aliked.safetensors"), roma=joinpath(dl, "roma_outdoor.safetensors"))
        a = rand(Random.Xoshiro(519), Float32, 64, 80)
        b = circshift(a, (3, 8))
        star = if isfile(paths.xfeat)
            model = prepare(NeuralFeatures.XFeatStar(; top_k=512, confidence_threshold=0.15); checkpoint_path=paths.xfeat)
            _phase5_check_cache_parity(model, a, b)
            opts = (scales=(0.75, 1.0), max_matches=32, flip_horizontal=true)
            ms = prepare(model; opts...)
            sws = NeuralFeatures.workspace(ms; height=64, width=80)
            ref = match_images(ms, a, b)
            @test 0 < length(ref.scores) <= 32 && issorted(ref.scores; rev=true)
            _phase5_compare(NeuralFeatures.match_images!(sws, ms, a, b), ref)
            other = prepare(NeuralFeatures.XFeatStar(; top_k=128); checkpoint_path=paths.xfeat)
            @test_throws ArgumentError NeuralFeatures.match_encoded(other, NeuralFeatures.encode_image(model, a), NeuralFeatures.encode_image(model, b))
            rgb = map(v -> ImageCore.RGB{ImageCore.N0f8}(v, v, v), a)
            @test match_images(ms, rgb, b) isa NeuralFeatures.CoordinateMatches
            model
        end
        if isfile(paths.tiny)
            tiny = prepare(NeuralFeatures.TinyRoMa(); checkpoint_path=paths.tiny)
            _phase5_check_cache_parity(tiny, a, b[:, 1:72])
            ms = prepare(tiny; scales=(0.7, 1.1), flip_horizontal=true, max_matches=28, dense_samples=32)
            matches = match_images(ms, a, b)
            @test length(matches.scores) == 28 && issorted(matches.scores; rev=true)
        end
        if isfile(paths.loftr)
            loftr = prepare(NeuralFeatures.LoFTR(); checkpoint_path=paths.loftr)
            _phase5_check_cache_parity(loftr, a, b[:, 1:72])
            @test match_images(prepare(loftr; scales=(1.02,), max_matches=15), a, b) isa NeuralFeatures.CoordinateMatches
        end
        if isfile(paths.aliked) && isfile(paths.glue)
            pipeline = prepare(NeuralFeatures.FeaturePipeline(NeuralFeatures.ALIKED(; max_keypoints=256), NeuralFeatures.LightGlue(:aliked));
                               checkpoint_path=(extractor=paths.aliked, matcher=paths.glue))
            _phase5_check_cache_parity(pipeline, a, b)
            if star !== nothing
                cascade = prepare(star, pipeline; min_inliers=100_000)
                _phase5_compare(match_images(cascade, a, b), match_images(pipeline, a, b))
            end
        end
        if isfile(paths.roma)
            roma = prepare(NeuralFeatures.RoMa(; coarse_size=(56, 56), upsample_size=(64, 64)); checkpoint_path=paths.roma)
            _phase5_check_cache_parity(roma, a, b)
            if star !== nothing
                plain = NeuralFeatures.PreparedModel(NeuralFeatures.RoMa(; coarse_size=(56, 56), upsample=false),
                                                     roma.context, roma.weights)
                cascade = prepare(star, plain; min_inliers=100_000, dense_samples=20)
                expected = NeuralFeatures.sample_matches(match_images(plain, a, b); num_samples=20)
                _phase5_compare(match_images(cascade, a, b), expected)
            end
            roma = nothing
            GC.gc(true)
        end
    end
end
