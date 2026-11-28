@testset "LoFTR Outdoor PyTorch Oracle Parity" begin
    dl_dir = joinpath(@__DIR__, "fixtures", "downloads")
    loftr_ckpt = joinpath(dl_dir, "loftr_outdoor.safetensors")
    golden_path = joinpath(dl_dir, "phase3a_golden.safetensors")

    if !(isfile(loftr_ckpt) && isfile(golden_path))
        @info "Skipping Phase 3A LoFTR parity tests (downloaded fixtures not present in $dl_dir)"
        @test true
    else
        st = NeuralFeatures.SafeTensors
        sf = st.load_safetensors(golden_path)
        ctx = NeuralFeatures.InferenceContext(NeuralFeatures.CPU(); precision = NeuralFeatures.FP32())
        loftr = prepare(NeuralFeatures.LoFTR(; variant = :outdoor, match_threshold = 0.2f0); context = ctx, checkpoint_path = loftr_ckpt)

        @testset "Case 1: Grayscale (128x160) LoFTR Stages & End-to-End Parity" begin
            img_a = st.read_tensor(sf, "loftr_case1_img_a")::Array{Float32,4}
            img_b = st.read_tensor(sf, "loftr_case1_img_b")::Array{Float32,4}
            it_a = NeuralFeatures.ImageTensor(img_a, :WHCB)
            it_b = NeuralFeatures.ImageTensor(img_b, :WHCB)

            ws = NeuralFeatures.workspace(loftr; height = 128, width = 160, batch = 1)
            NeuralFeatures._loftr_backbone_cpu!(ws.fpn_a, loftr.weights.backbone, img_a, ws.im2col_scratch)
            @test isapprox(ws.fpn_a.feat_c, st.read_tensor(sf, "loftr_case1_feat_c0"); atol = 2f-4, rtol = 2f-4)
            @test isapprox(ws.fpn_a.feat_f, st.read_tensor(sf, "loftr_case1_feat_f0"); atol = 2f-4, rtol = 2f-4)

            NeuralFeatures._loftr_backbone_cpu!(ws.fpn_b, loftr.weights.backbone, img_b, ws.im2col_scratch)
            NeuralFeatures._loftr_coarse_transformer_cpu!(ws, loftr.weights)
            @test isapprox(ws.feat_c0_tok, st.read_tensor(sf, "loftr_case1_feat_c0_tf"); atol = 5f-4, rtol = 5f-4)
            @test isapprox(ws.feat_c1_tok, st.read_tensor(sf, "loftr_case1_feat_c1_tf"); atol = 5f-4, rtol = 5f-4)

            n_c = NeuralFeatures._loftr_coarse_match_cpu!(ws, loftr.spec.match_threshold)
            pt_ia = Int32.(st.read_tensor(sf, "loftr_case1_coarse_idx_a")) .+ Int32(1)
            pt_ib = Int32.(st.read_tensor(sf, "loftr_case1_coarse_idx_b")) .+ Int32(1)
            pt_mconf = st.read_tensor(sf, "loftr_case1_mconf")::Vector{Float32}
            @test n_c == length(pt_ia)
            @test ws.idx_a[1:n_c] == pt_ia
            @test ws.idx_b[1:n_c] == pt_ib
            @test isapprox(ws.mconf[1:n_c], pt_mconf; atol = 5f-4, rtol = 5f-4)

            cm = match_images(loftr, it_a, it_b)
            pt_k0 = st.read_tensor(sf, "loftr_case1_mkpts0_f")::Matrix{Float32}
            pt_k1 = st.read_tensor(sf, "loftr_case1_mkpts1_f")::Matrix{Float32}
            @test cm isa NeuralFeatures.CoordinateMatches
            @test size(cm.keypoints_a) == size(pt_k0)
            @test maximum(abs.((cm.keypoints_a .- 1.0f0) .- pt_k0)) < 1.0f-4
            @test maximum(abs.((cm.keypoints_b .- 1.0f0) .- pt_k1)) < 1.0f-3
            @test isapprox(cm.scores, pt_mconf; atol = 5f-4, rtol = 5f-4)

            cm2 = NeuralFeatures.match_images!(ws, loftr, it_a, it_b)
            @test cm2.keypoints_a == cm.keypoints_a
            @test cm2.keypoints_b == cm.keypoints_b
            @test cm2.scores == cm.scores

            allocs = @allocated NeuralFeatures.match_images!(ws, loftr, it_a, it_b)
            expected_payload = sizeof(cm2.keypoints_a) + sizeof(cm2.keypoints_b) + sizeof(cm2.scores)
            @test allocs <= expected_payload + 2048
        end

        @testset "Case 2: Unequal Non-Square RGB Pair (128x192 vs 160x128)" begin
            img_a = st.read_tensor(sf, "loftr_case2_img_a")::Array{Float32,4}
            img_b = st.read_tensor(sf, "loftr_case2_img_b")::Array{Float32,4}
            it_a = NeuralFeatures.ImageTensor(img_a, :WHCB)
            it_b = NeuralFeatures.ImageTensor(img_b, :WHCB)

            cm = match_images(loftr, it_a, it_b)
            pt_k0 = st.read_tensor(sf, "loftr_case2_mkpts0_f")::Matrix{Float32}
            pt_k1 = st.read_tensor(sf, "loftr_case2_mkpts1_f")::Matrix{Float32}
            pt_mconf = st.read_tensor(sf, "loftr_case2_mconf")::Vector{Float32}
            @test size(cm.keypoints_a) == size(pt_k0)
            @test maximum(abs.((cm.keypoints_a .- 1.0f0) .- pt_k0)) < 1.0f-4
            @test maximum(abs.((cm.keypoints_b .- 1.0f0) .- pt_k1)) < 1.0f-3
            @test isapprox(cm.scores, pt_mconf; atol = 5f-4, rtol = 5f-4)
        end

        @testset "Case 3: Flat Constant (96x96) Empty Match Case" begin
            img_a = st.read_tensor(sf, "loftr_case3_img_a")::Array{Float32,4}
            img_b = st.read_tensor(sf, "loftr_case3_img_b")::Array{Float32,4}
            cm = match_images(loftr, NeuralFeatures.ImageTensor(img_a, :WHCB), NeuralFeatures.ImageTensor(img_b, :WHCB))
            @test size(cm.keypoints_a) == (2, 0)
            @test size(cm.keypoints_b) == (2, 0)
            @test isempty(cm.scores)
        end

        sf = nothing
        GC.gc()
    end
end
