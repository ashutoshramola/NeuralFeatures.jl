if !@isdefined(_XFeatZeroBasedMat)
    struct _XFeatZeroBasedMat{T,A<:AbstractMatrix{T}} <: AbstractMatrix{T}
        parent::A
    end
    Base.size(m::_XFeatZeroBasedMat) = size(m.parent)
    Base.axes(m::_XFeatZeroBasedMat) = (0:(size(m.parent, 1) - 1), 0:(size(m.parent, 2) - 1))
    Base.IndexStyle(::Type{<:_XFeatZeroBasedMat}) = IndexCartesian()
    Base.@propagate_inbounds Base.getindex(m::_XFeatZeroBasedMat, i::Int, j::Int) = m.parent[i + 1, j + 1]
end

@testset "XFeat & XFeat* PyTorch Oracle Parity" begin
    dl_dir = joinpath(@__DIR__, "fixtures", "downloads")
    ckpt_path = joinpath(dl_dir, "xfeat.safetensors")
    golden_path = joinpath(dl_dir, "xfeat_golden.safetensors")

    if !(isfile(ckpt_path) && isfile(golden_path))
        _record_skip!("PyTorch XFeat oracle parity", "downloaded fixtures not present in $dl_dir")
    else
        st = NeuralFeatures.SafeTensors
        sf = st.load_safetensors(golden_path)
        ctx = NeuralFeatures.InferenceContext(NeuralFeatures.CPU(); precision = NeuralFeatures.FP32())
        xf = prepare(NeuralFeatures.XFeat(); context = ctx, checkpoint_path = ckpt_path)
        xfs = prepare(NeuralFeatures.XFeatStar(); context = ctx, checkpoint_path = ckpt_path)

        @testset "Case 1: Grayscale (128x160) Stages, Sparse, MNN & XFeat*" begin
            img_a = st.read_tensor(sf, "case1_img_a")::Array{Float32,4}
            img_b = st.read_tensor(sf, "case1_img_b")::Array{Float32,4}
            it_a = NeuralFeatures.ImageTensor(img_a, :WHCB)
            it_b = NeuralFeatures.ImageTensor(img_b, :WHCB)

            ws = NeuralFeatures.workspace(xf; height = 128, width = 160, batch = 1)
            NeuralFeatures._xfeat_preprocess!(ws, img_a)
            NeuralFeatures._xfeat_forward_backbone!(ws, xf.weights)

            @test isapprox(ws.norm_x, st.read_tensor(sf, "case1_norm_x"); atol = 2f-4, rtol = 2f-4)
            @test isapprox(ws.b1_3, st.read_tensor(sf, "case1_x1_skip"); atol = 2f-4, rtol = 2f-4)
            @test isapprox(ws.b2_1, st.read_tensor(sf, "case1_x2"); atol = 2f-4, rtol = 2f-4)
            @test isapprox(ws.b3_2, st.read_tensor(sf, "case1_x3"); atol = 2f-4, rtol = 2f-4)
            @test isapprox(ws.b4_2, st.read_tensor(sf, "case1_x4"); atol = 2f-4, rtol = 2f-4)
            @test isapprox(ws.b5_3, st.read_tensor(sf, "case1_x5"); atol = 2f-4, rtol = 2f-4)
            @test isapprox(ws.feats_raw, st.read_tensor(sf, "case1_feats_raw"); atol = 2f-4, rtol = 2f-4)
            @test isapprox(ws.reliability, st.read_tensor(sf, "case1_reliability"); atol = 2f-4, rtol = 2f-4)
            @test isapprox(ws.kp_logits, st.read_tensor(sf, "case1_kp_logits"); atol = 2f-4, rtol = 2f-4)

            fa = extract(xf, it_a)
            fb = extract(xf, it_b)
            pt_kpts_a = st.read_tensor(sf, "case1_sp_kpts_a")::Matrix{Float32}
            pt_scores_a = st.read_tensor(sf, "case1_sp_scores_a")::Vector{Float32}
            pt_descs_a = st.read_tensor(sf, "case1_sp_descs_a")::Matrix{Float32}

            @test size(fa.keypoints) == size(pt_kpts_a)
            @test maximum(abs.((fa.keypoints .- 1.0f0) .- pt_kpts_a)) < 1.0f-3
            @test maximum(abs.(fa.scores .- pt_scores_a)) < 2.0f-4
            @test isapprox(fa.descriptors, pt_descs_a; atol = 2f-4, rtol = 2f-4)

            # Warmed extract! path matches extract exactly and exercises lease exclusivity
            fa2 = NeuralFeatures.extract!(ws, xf, it_a)
            @test fa2.keypoints == fa.keypoints
            @test fa2.scores == fa.scores
            @test fa2.descriptors == fa.descriptors

            m = match_features(NeuralFeatures.MutualNearestNeighbors(), fa, fb)
            pt_ia = Int32.(st.read_tensor(sf, "case1_mnn_idx_a")) .+ Int32(1)
            pt_ib = Int32.(st.read_tensor(sf, "case1_mnn_idx_b")) .+ Int32(1)
            @test m.indices_a == pt_ia
            @test m.indices_b == pt_ib

            star = match_images(xfs, it_a, it_b)
            pt_star_a = st.read_tensor(sf, "case1_star_pts_a")::Matrix{Float32}
            pt_star_b = st.read_tensor(sf, "case1_star_pts_b")::Matrix{Float32}
            @test size(star.keypoints_a) == size(pt_star_a)
            @test maximum(abs.((star.keypoints_a .- 1.0f0) .- pt_star_a)) < 1.0f-3
            @test maximum(abs.((star.keypoints_b .- 1.0f0) .- pt_star_b)) < 1.0f-3
            @test all(>(0.25f0), star.scores)
        end

        @testset "Case 2: Odd Non-Square RGB (137x195x3)" begin
            img_a = st.read_tensor(sf, "case2_img_a")::Array{Float32,4}
            img_b = st.read_tensor(sf, "case2_img_b")::Array{Float32,4}
            it_a = NeuralFeatures.ImageTensor(img_a, :WHCB)
            it_b = NeuralFeatures.ImageTensor(img_b, :WHCB)

            ws = NeuralFeatures.workspace(xf; height = 137, width = 195, batch = 1)
            NeuralFeatures._xfeat_preprocess!(ws, img_a)
            NeuralFeatures._xfeat_forward_backbone!(ws, xf.weights)
            @test isapprox(ws.feats_raw, st.read_tensor(sf, "case2_feats_raw"); atol = 2f-4, rtol = 2f-4)
            @test isapprox(ws.reliability, st.read_tensor(sf, "case2_reliability"); atol = 2f-4, rtol = 2f-4)
            @test isapprox(ws.kp_logits, st.read_tensor(sf, "case2_kp_logits"); atol = 2f-4, rtol = 2f-4)

            fa = extract(xf, it_a)
            pt_kpts = st.read_tensor(sf, "case2_sp_kpts_a")::Matrix{Float32}
            pt_scores = st.read_tensor(sf, "case2_sp_scores_a")::Vector{Float32}
            pt_descs = st.read_tensor(sf, "case2_sp_descs_a")::Matrix{Float32}
            @test size(fa.keypoints) == size(pt_kpts)
            @test maximum(abs.((fa.keypoints .- 1.0f0) .- pt_kpts)) < 1.0f-3
            @test maximum(abs.(fa.scores .- pt_scores)) < 2.0f-4
            @test isapprox(fa.descriptors, pt_descs; atol = 2f-4, rtol = 2f-4)

            star = match_images(xfs, it_a, it_b)
            pt_star_a = st.read_tensor(sf, "case2_star_pts_a")::Matrix{Float32}
            pt_star_b = st.read_tensor(sf, "case2_star_pts_b")::Matrix{Float32}
            @test size(star.keypoints_a) == size(pt_star_a)
            @test maximum(abs.((star.keypoints_a .- 1.0f0) .- pt_star_a)) < 1.0f-3
            @test maximum(abs.((star.keypoints_b .- 1.0f0) .- pt_star_b)) < 1.0f-3
        end

        @testset "Case 3: Flat Constant Image (96x96)" begin
            flat = st.read_tensor(sf, "case3_flat")::Array{Float32,4}
            fa = extract(xf, NeuralFeatures.ImageTensor(flat, :WHCB))
            @test size(fa.keypoints) == (2, 0)
            @test isempty(fa.scores)
            @test size(fa.descriptors) == (64, 0)
            m = match_features(NeuralFeatures.MutualNearestNeighbors(), fa, fa)
            @test isempty(m.indices_a) && isempty(m.indices_b) && isempty(m.scores)
        end

        @testset "v0.1.1 XFeatStar top_k & Offset-Array Extract" begin
            tex_a = Float32[
                0.5f0 + 0.45f0 * sin(0.25f0 * r) * cos(0.30f0 * c)
                for r in 1:128, c in 1:160
            ]
            tex_b = circshift(tex_a, (2, 3))

            for ms in (true, false), k in (1, 2, 4, 5)
                pstar = prepare(NeuralFeatures.XFeatStar(; top_k=k, multiscale=ms); context=ctx, checkpoint_path=ckpt_path)
                enc = NeuralFeatures.encode_image(pstar, tex_a)
                @test size(enc.data.keypoints, 2) <= k
                @test size(enc.data.descriptors, 2) <= k
                @test length(enc.data.scales) <= k
                res = match_images(pstar, tex_a, tex_b)
                @test length(res.scores) <= k
                @test size(res.keypoints_a, 2) <= k
                @test size(res.keypoints_b, 2) <= k
            end

            f_plain = extract(xf, tex_a)
            f_zero = extract(xf, _XFeatZeroBasedMat(tex_a))
            @test f_zero.keypoints == f_plain.keypoints
            @test f_zero.descriptors == f_plain.descriptors
            @test f_zero.scores == f_plain.scores
        end

        @testset "v0.2.0 XFeatStarWorkspace Reuse & Lease" begin
            tex_a = Float32[
                0.5f0 + 0.45f0 * sin(0.25f0 * r) * cos(0.30f0 * c)
                for r in 1:128, c in 1:160
            ]
            tex_b = circshift(tex_a, (2, 3))
            rgb_a = NeuralFeatures.ImageTensor(repeat(tex_a, 1, 1, 3), :HWC)
            rgb_b = NeuralFeatures.ImageTensor(repeat(tex_b, 1, 1, 3), :HWC)

            _alloc_plain(m, ia, ib) = (match_images(m, ia, ib); @allocated match_images(m, ia, ib))
            _alloc_ws(ws, m, ia, ib) = (NeuralFeatures.match_images!(ws, m, ia, ib); @allocated NeuralFeatures.match_images!(ws, m, ia, ib))

            for ms in (true, false)
                m = prepare(NeuralFeatures.XFeatStar(; top_k=512, multiscale=ms); context=ctx, checkpoint_path=ckpt_path)
                ws = NeuralFeatures.workspace(m; height=128, width=160)

                ref_gray = match_images(m, tex_a, tex_b)
                got_gray = NeuralFeatures.match_images!(ws, m, tex_a, tex_b)
                @test got_gray.keypoints_a == ref_gray.keypoints_a
                @test got_gray.keypoints_b == ref_gray.keypoints_b
                @test got_gray.scores == ref_gray.scores

                ref_rgb = match_images(m, rgb_a, rgb_b)
                got_rgb = NeuralFeatures.match_images!(ws, m, rgb_a, rgb_b)
                @test got_rgb.keypoints_a == ref_rgb.keypoints_a
                @test got_rgb.keypoints_b == ref_rgb.keypoints_b
                @test got_rgb.scores == ref_rgb.scores

                @test_throws ErrorException NeuralFeatures._with_xfeatstar_lease(ws) do _
                    NeuralFeatures.match_images!(ws, m, tex_a, tex_b)
                end

                alloc_plain = _alloc_plain(m, tex_a, tex_b)
                alloc_ws = _alloc_ws(ws, m, tex_a, tex_b)
                expected_payload = sizeof(ref_gray.keypoints_a) + sizeof(ref_gray.keypoints_b) + sizeof(ref_gray.scores)
                @test alloc_ws < alloc_plain ÷ 10
                @test alloc_ws <= expected_payload + 262_144
            end
        end

        sf = nothing
        GC.gc()
    end
end
