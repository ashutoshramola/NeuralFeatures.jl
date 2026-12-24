if !@isdefined(_ArtifactZeroBasedMat)
    struct _ArtifactZeroBasedMat{T,A<:AbstractMatrix{T}} <: AbstractMatrix{T}
        parent::A
    end
    Base.size(m::_ArtifactZeroBasedMat) = size(m.parent)
    Base.axes(m::_ArtifactZeroBasedMat) = (0:(size(m.parent, 1) - 1), 0:(size(m.parent, 2) - 1))
    Base.IndexStyle(::Type{<:_ArtifactZeroBasedMat}) = IndexCartesian()
    Base.@propagate_inbounds Base.getindex(m::_ArtifactZeroBasedMat, i::Int, j::Int) = m.parent[i + 1, j + 1]
end

function _artifact_textured_pair(h::Int = 128, w::Int = 160)
    rng = Random.Xoshiro(2026)
    img_a = fill(0.45f0, h, w)
    for _ in 1:48
        cx = rand(rng, 16:(w - 16))
        cy = rand(rng, 16:(h - 16))
        amp = rand(rng, Bool) ? 0.50f0 : -0.35f0
        sig2 = Float32(rand(rng, 6:16))
        for y in max(1, cy - 10):min(h, cy + 10), x in max(1, cx - 10):min(w, cx + 10)
            img_a[y, x] += amp * exp(-Float32((x - cx)^2 + (y - cy)^2) / sig2)
        end
    end
    for y in 1:h, x in 1:w
        img_a[y, x] += 0.08f0 * sin(0.18f0 * x) * cos(0.21f0 * y)
    end
    clamp!(img_a, 0.0f0, 1.0f0)
    img_b = circshift(img_a, (4, 8))
    return img_a, img_b
end

function _measure_xfeatstar_alloc(model, a, b)
    match_images(model, a, b)
    return @allocated match_images(model, a, b)
end

function _measure_xfeatstar_ws_alloc(ws, model, a, b)
    NeuralFeatures.match_images!(ws, model, a, b)
    return @allocated NeuralFeatures.match_images!(ws, model, a, b)
end

@testset "Artifact-Backed Neural Inference" begin
    mode = lowercase(get(ENV, "NEURALFEATURES_ARTIFACT_TESTS", ""))
    dl_dir = joinpath(@__DIR__, "fixtures", "downloads")
    local_light = (
        xfeat = joinpath(dl_dir, "xfeat.safetensors"),
        aliked_n16 = joinpath(dl_dir, "aliked_n16.safetensors"),
        lightglue_aliked = joinpath(dl_dir, "lightglue_aliked.safetensors"),
    )

    use_artifacts = mode in ("light", "full")
    if mode != "" && !use_artifacts
        throw(ArgumentError("Unsupported NEURALFEATURES_ARTIFACT_TESTS=$mode (expected empty, \"light\", or \"full\")"))
    end
    has_local_light = all(isfile, values(local_light))

    if !use_artifacts && !has_local_light
        _record_skip!(
            "Artifact-Backed Neural Inference",
            "set NEURALFEATURES_ARTIFACT_TESTS=light or =full to run published artifact inference tests",
        )
    else
        resolve_ckpt(id::Symbol) = if use_artifacts
            NeuralFeatures.resolve_checkpoint(NeuralFeatures.checkpoint_info(id))
        else
            local_path = get(local_light, id, nothing)
            local_path !== nothing && isfile(local_path) ?
                NeuralFeatures.resolve_checkpoint(NeuralFeatures.checkpoint_info(id); path = local_path) :
                NeuralFeatures.resolve_checkpoint(NeuralFeatures.checkpoint_info(id))
        end

        ctx = NeuralFeatures.InferenceContext(NeuralFeatures.CPU(); precision = NeuralFeatures.FP32())
        img_a, img_b = _artifact_textured_pair(128, 160)
        h, w = size(img_a)

        xf_ckpt = resolve_ckpt(:xfeat)
        al_ckpt = resolve_ckpt(:aliked_n16)
        lg_al_ckpt = resolve_ckpt(:lightglue_aliked)

        @testset "Light Artifact Tier (XFeat, XFeat*, ALIKED+LightGlue, Phase 5)" begin
            xf = prepare(NeuralFeatures.XFeat(; top_k = 512); context = ctx, checkpoint_path = xf_ckpt)
            fa = extract(xf, img_a)
            @test !isempty(fa.scores)
            xf_ws = NeuralFeatures.workspace(xf; height = h, width = w)
            fa_ws = NeuralFeatures.extract!(xf_ws, xf, img_a)
            @test fa_ws.keypoints == fa.keypoints && fa_ws.descriptors == fa.descriptors
            fa_zb = extract(xf, _ArtifactZeroBasedMat(img_a))
            @test fa_zb.keypoints == fa.keypoints && fa_zb.descriptors == fa.descriptors

            xf_mnn = prepare(
                NeuralFeatures.FeaturePipeline(NeuralFeatures.XFeat(; top_k = 512), NeuralFeatures.MutualNearestNeighbors());
                context = ctx, checkpoint_path = (extractor = xf_ckpt,),
            )
            cm_xf = match_images(xf_mnn, img_a, img_b)
            @test !isempty(cm_xf.scores)

            al_nan = prepare(NeuralFeatures.ALIKED(; detection_threshold = 0.0f0, max_keypoints = 16); context = ctx, checkpoint_path = al_ckpt)
            for side in (64, 256)
                nan_img = repeat(first(_artifact_textured_pair(side, side)), 1, 1, 3)
                @test length(extract(al_nan, NeuralFeatures.ImageTensor(nan_img, :HWC)).scores) == 16
                nan_img[10, 10, 1] = NaN32
                f_nan = extract(al_nan, NeuralFeatures.ImageTensor(nan_img, :HWC))
                @test side == 64 ? isempty(f_nan.scores) : 0 < length(f_nan.scores) <= 16
                @test all(isfinite, f_nan.keypoints) && all(isfinite, f_nan.scores) && all(isfinite, f_nan.descriptors)
                @test size(f_nan.keypoints, 2) == size(f_nan.descriptors, 2) == length(f_nan.scores)
            end

            xfs = prepare(NeuralFeatures.XFeatStar(; top_k = 512, confidence_threshold = 0.12f0); context = ctx, checkpoint_path = xf_ckpt)
            cm_star = match_images(xfs, img_a, img_b)
            @test !isempty(cm_star.scores)
            star_ws = NeuralFeatures.workspace(xfs; height = h, width = w)
            cm_star_ws = NeuralFeatures.match_images!(star_ws, xfs, img_a, img_b)
            @test cm_star_ws.keypoints_a == cm_star.keypoints_a
            @test cm_star_ws.keypoints_b == cm_star.keypoints_b
            @test cm_star_ws.scores == cm_star.scores

            @test_throws ErrorException NeuralFeatures._with_xfeatstar_lease(star_ws) do _
                NeuralFeatures.match_images!(star_ws, xfs, img_a, img_b)
            end

            alloc_plain = _measure_xfeatstar_alloc(xfs, img_a, img_b)
            alloc_ws = _measure_xfeatstar_ws_alloc(star_ws, xfs, img_a, img_b)
            @test alloc_ws < alloc_plain ÷ 5

            for k in (1, 2, 4, 5)
                xk = prepare(NeuralFeatures.XFeatStar(; top_k = k); context = ctx, checkpoint_path = xf_ckpt)
                @test size(NeuralFeatures.encode_image(xk, img_a).data.keypoints, 2) <= k
                @test length(match_images(xk, img_a, img_b).scores) <= k
            end

            enc_a = NeuralFeatures.encode_image(xfs, img_a)
            enc_b = NeuralFeatures.encode_image(xfs, img_b)
            cm_enc = NeuralFeatures.match_encoded(xfs, enc_a, enc_b)
            @test cm_enc.keypoints_a == cm_star.keypoints_a && cm_enc.scores == cm_star.scores

            ver = NeuralFeatures.verify_matches(cm_star; model = :homography, threshold = 3.0, image_size_a = (h, w))
            @test ver.num_inliers >= 20

            al = prepare(NeuralFeatures.ALIKED(; max_keypoints = 512); context = ctx, checkpoint_path = al_ckpt)
            @test !isempty(extract(al, img_a).scores)

            al_mnn = prepare(
                NeuralFeatures.FeaturePipeline(NeuralFeatures.ALIKED(; max_keypoints = 512), NeuralFeatures.MutualNearestNeighbors());
                context = ctx, checkpoint_path = (extractor = al_ckpt,),
            )
            @test !isempty(match_images(al_mnn, img_a, img_b).scores)

            al_lg = prepare(
                NeuralFeatures.FeaturePipeline(NeuralFeatures.ALIKED(; max_keypoints = 512), NeuralFeatures.LightGlue(:aliked));
                context = ctx, checkpoint_path = (extractor = al_ckpt, matcher = lg_al_ckpt),
            )
            cm_al = match_images(al_lg, img_a, img_b)
            @test !isempty(cm_al.scores)
            al_ws = NeuralFeatures.workspace(al_lg; height = h, width = w, max_keypoints_a = 512, max_keypoints_b = 512)
            cm_al_ws = NeuralFeatures.match_images!(al_ws, al_lg, img_a, img_b)
            @test cm_al_ws.keypoints_a == cm_al.keypoints_a && cm_al_ws.scores == cm_al.scores
            cm_al_enc = NeuralFeatures.match_encoded(
                al_lg, NeuralFeatures.encode_image(al_lg, img_a), NeuralFeatures.encode_image(al_lg, img_b),
            )
            @test cm_al_enc.keypoints_a == cm_al.keypoints_a && cm_al_enc.scores == cm_al.scores

            adap = prepare(xfs, al_lg; min_inliers = 10, min_coverage = 0.05f0, geometry = :homography)
            @test !isempty(match_images(adap, img_a, img_b).scores)

            ms = prepare(
                prepare(NeuralFeatures.XFeatStar(; top_k = 256); context = ctx, checkpoint_path = xf_ckpt);
                scales = (1.0f0, 0.75f0), flip_horizontal = false, max_matches = 256,
            )
            @test !isempty(match_images(ms, img_a, img_b).scores)
        end

        if mode == "full"
            @testset "Full Artifact Tier (LightGlue SuperPoint, LoFTR, TinyRoMa, RoMa)" begin
                lg_sp_ckpt = resolve_ckpt(:lightglue_superpoint)
                lg_sp = prepare(NeuralFeatures.LightGlue(:superpoint); context = ctx, checkpoint_path = lg_sp_ckpt)
                sp_d = randn(Random.Xoshiro(11), Float32, 256, 4)
                for j in axes(sp_d, 2)
                    n = sqrt(sum(abs2, view(sp_d, :, j)))
                    sp_d[:, j] ./= max(n, 1f-6)
                end
                fa_sp = NeuralFeatures.Features(
                    NeuralFeatures.SuperPointDescriptor(), Float32[20 50 80 110; 25 55 85 95], ones(Float32, 4), sp_d, (h, w),
                )
                fb_sp = NeuralFeatures.Features(
                    NeuralFeatures.SuperPointDescriptor(), Float32[24 54 84 114; 33 63 93 103], ones(Float32, 4), sp_d, (h, w),
                )
                @test !isempty(match_features(lg_sp, fa_sp, fb_sp).indices_a)

                loftr_ckpt = resolve_ckpt(:loftr_outdoor)
                loftr = prepare(NeuralFeatures.LoFTR(); context = ctx, checkpoint_path = loftr_ckpt)
                l_cm = match_images(loftr, img_a, img_b)
                l_ws = NeuralFeatures.workspace(loftr; height = h, width = w)
                @test NeuralFeatures.match_images!(l_ws, loftr, img_a, img_b).keypoints_a == l_cm.keypoints_a
                @test NeuralFeatures.match_encoded(
                    loftr, NeuralFeatures.encode_image(loftr, img_a), NeuralFeatures.encode_image(loftr, img_b),
                ).keypoints_a == l_cm.keypoints_a

                tiny_ckpt = resolve_ckpt(:tiny_roma)
                tiny = prepare(NeuralFeatures.TinyRoMa(); context = ctx, checkpoint_path = tiny_ckpt)
                t_dw = match_images(tiny, img_a, img_b)
                t_ws = NeuralFeatures.workspace(tiny; height = h, width = w)
                @test NeuralFeatures.match_images!(t_ws, tiny, img_a, img_b).warp == t_dw.warp
                @test !isempty(NeuralFeatures.sample_matches(t_dw; num_samples = 64).scores)
                @test NeuralFeatures.match_encoded(
                    tiny, NeuralFeatures.encode_image(tiny, img_a), NeuralFeatures.encode_image(tiny, img_b),
                ).warp == t_dw.warp

                roma_ckpt = resolve_ckpt(:roma_outdoor)
                roma = prepare(
                    NeuralFeatures.RoMa(; coarse_size = (56, 56), upsample = false);
                    context = ctx, checkpoint_path = roma_ckpt,
                )
                r_dw = match_images(roma, img_a, img_b)
                r_ws = NeuralFeatures.workspace(roma; height = h, width = w)
                @test NeuralFeatures.match_images!(r_ws, roma, img_a, img_b).warp == r_dw.warp
                @test !isempty(NeuralFeatures.sample_matches(r_dw; num_samples = 64).scores)
                @test NeuralFeatures.match_encoded(
                    roma, NeuralFeatures.encode_image(roma, img_a), NeuralFeatures.encode_image(roma, img_b),
                ).warp == r_dw.warp
            end
        end
    end
end
