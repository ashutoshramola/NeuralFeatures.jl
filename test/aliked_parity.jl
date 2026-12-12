@testset "ALIKED-N16 & FeaturePipeline PyTorch Oracle Parity" begin
    dl_dir = joinpath(@__DIR__, "fixtures", "downloads")
    al_ckpt = joinpath(dl_dir, "aliked_n16.safetensors")
    lg_al_ckpt = joinpath(dl_dir, "lightglue_aliked.safetensors")
    golden_path = joinpath(dl_dir, "phase2b_golden.safetensors")

    if !(isfile(al_ckpt) && isfile(lg_al_ckpt) && isfile(golden_path))
        @info "Skipping Phase 2B ALIKED-N16 parity tests (downloaded fixtures not present in $dl_dir)"
        @test true
    else
        st = NeuralFeatures.SafeTensors
        sf = st.load_safetensors(golden_path)
        ctx = NeuralFeatures.InferenceContext(NeuralFeatures.CPU(); precision = NeuralFeatures.FP32())
        al = prepare(NeuralFeatures.ALIKED(; variant = :n16, max_keypoints = 4096, detection_threshold = 0.2f0); context = ctx, checkpoint_path = al_ckpt)

        @testset "Case 1: Grayscale (128x160) ALIKED Stages & Sparse Parity" begin
            img_a = st.read_tensor(sf, "al_case1_img_a")::Array{Float32,4}
            img_b = st.read_tensor(sf, "al_case1_img_b")::Array{Float32,4}
            it_a = NeuralFeatures.ImageTensor(img_a, :WHCB)
            it_b = NeuralFeatures.ImageTensor(img_b, :WHCB)

            ws = NeuralFeatures.workspace(al; height = 128, width = 160, batch = 1)
            NeuralFeatures._aliked_forward_cpu!(ws, al.weights, img_a)
            @test isapprox(ws.feature_map, st.read_tensor(sf, "al_case1_feature_map_a"); atol = 5f-4, rtol = 5f-4)
            @test isapprox(ws.score_map, st.read_tensor(sf, "al_case1_score_map_a"); atol = 2f-4, rtol = 2f-4)

            fa = extract(al, it_a)
            pt_kpts = st.read_tensor(sf, "al_case1_kpts_a")::Matrix{Float32}
            pt_scores = st.read_tensor(sf, "al_case1_scores_a")::Vector{Float32}
            pt_descs = st.read_tensor(sf, "al_case1_descs_a")::Matrix{Float32}

            @test fa.family === NeuralFeatures.ALIKEDDescriptor()
            @test fa.image_size == (128, 160)
            @test size(fa.keypoints) == size(pt_kpts)
            @test maximum(abs.((fa.keypoints .- 1.0f0) .- pt_kpts)) < 1.0f-3
            @test maximum(abs.(fa.scores .- pt_scores)) < 2.0f-4
            @test isapprox(fa.descriptors, pt_descs; atol = 5f-4, rtol = 5f-4)

            fa2 = NeuralFeatures.extract!(ws, al, it_a)
            @test fa2.keypoints == fa.keypoints
            @test fa2.scores == fa.scores
            @test fa2.descriptors == fa.descriptors

            allocs = @allocated NeuralFeatures.extract!(ws, al, it_a)
            expected_payload = sizeof(fa2.keypoints) + sizeof(fa2.scores) + sizeof(fa2.descriptors)
            @test allocs <= expected_payload + 1024

            fb = extract(al, it_b)
            @test size(fb.keypoints) == size(st.read_tensor(sf, "al_case1_kpts_b")::Matrix{Float32})
        end

        @testset "Case 2: Odd Non-Square RGB (137x195x3) Replicate Pad & Unpad Parity" begin
            img_a = st.read_tensor(sf, "al_case2_img_a")::Array{Float32,4}
            img_b = st.read_tensor(sf, "al_case2_img_b")::Array{Float32,4}
            it_a = NeuralFeatures.ImageTensor(img_a, :WHCB)
            it_b = NeuralFeatures.ImageTensor(img_b, :WHCB)

            ws = NeuralFeatures.workspace(al; height = 137, width = 195, batch = 1)
            NeuralFeatures._aliked_forward_cpu!(ws, al.weights, img_a)
            @test isapprox(ws.feature_map, st.read_tensor(sf, "al_case2_feature_map_a"); atol = 5f-4, rtol = 5f-4)
            @test isapprox(ws.score_map, st.read_tensor(sf, "al_case2_score_map_a"); atol = 2f-4, rtol = 2f-4)

            fa = extract(al, it_a)
            pt_kpts = st.read_tensor(sf, "al_case2_kpts_a")::Matrix{Float32}
            pt_scores = st.read_tensor(sf, "al_case2_scores_a")::Vector{Float32}
            pt_descs = st.read_tensor(sf, "al_case2_descs_a")::Matrix{Float32}
            @test size(fa.keypoints) == size(pt_kpts)
            @test maximum(abs.((fa.keypoints .- 1.0f0) .- pt_kpts)) < 1.0f-3
            @test maximum(abs.(fa.scores .- pt_scores)) < 2.0f-4
            @test isapprox(fa.descriptors, pt_descs; atol = 5f-4, rtol = 5f-4)

            pipe_spec = NeuralFeatures.FeaturePipeline(
                NeuralFeatures.ALIKED(; variant = :n16, max_keypoints = 4096, detection_threshold = 0.2f0),
                NeuralFeatures.LightGlue(:aliked; depth_confidence = 0.95f0, width_confidence = 0.99f0, filter_threshold = 0.1f0),
            )
            pipe = prepare(pipe_spec; context = ctx, checkpoint_path = (extractor = al_ckpt, matcher = lg_al_ckpt))
            cm = match_images(pipe, it_a, it_b)
            pt_ia = Int.(st.read_tensor(sf, "al_case2_lg_idx_a")) .+ 1
            pt_scores_m = st.read_tensor(sf, "al_case2_lg_scores")::Vector{Float32}
            @test size(cm.keypoints_a) == (2, length(pt_ia))
            @test maximum(abs.((cm.keypoints_a .- 1.0f0) .- pt_kpts[:, pt_ia])) < 1.0f-3
            @test isapprox(cm.scores, pt_scores_m; atol = 5f-4, rtol = 5f-4)
        end

        @testset "Case 3: Flat Constant Image (96x96) DKD Threshold Fallback" begin
            flat = st.read_tensor(sf, "al_case3_flat")::Array{Float32,4}
            fa = extract(al, NeuralFeatures.ImageTensor(flat, :WHCB))
            pt_kpts = st.read_tensor(sf, "al_case3_kpts")::Matrix{Float32}
            pt_scores = st.read_tensor(sf, "al_case3_scores")::Vector{Float32}
            @test size(fa.keypoints) == size(pt_kpts)
            @test maximum(abs.((fa.keypoints .- 1.0f0) .- pt_kpts)) < 1.0f-3
            @test maximum(abs.(fa.scores .- pt_scores)) < 2.0f-4
        end

        @testset "Commercial-Safe FeaturePipeline(ALIKED, LightGlue) Case 1" begin
            img_a = st.read_tensor(sf, "al_case1_img_a")::Array{Float32,4}
            img_b = st.read_tensor(sf, "al_case1_img_b")::Array{Float32,4}
            it_a = NeuralFeatures.ImageTensor(img_a, :WHCB)
            it_b = NeuralFeatures.ImageTensor(img_b, :WHCB)

            pipe_spec = NeuralFeatures.FeaturePipeline(
                NeuralFeatures.ALIKED(; variant = :n16, max_keypoints = 4096, detection_threshold = 0.2f0),
                NeuralFeatures.LightGlue(:aliked; depth_confidence = 0.95f0, width_confidence = 0.99f0, filter_threshold = 0.1f0),
            )
            pipe = prepare(pipe_spec; context = ctx, checkpoint_path = (extractor = al_ckpt, matcher = lg_al_ckpt))
            cm = match_images(pipe, it_a, it_b)
            pt_ia = Int.(st.read_tensor(sf, "al_case1_lg_idx_a")) .+ 1
            pt_ib = Int.(st.read_tensor(sf, "al_case1_lg_idx_b")) .+ 1
            pt_kpts_a = st.read_tensor(sf, "al_case1_kpts_a")::Matrix{Float32}
            pt_kpts_b = st.read_tensor(sf, "al_case1_kpts_b")::Matrix{Float32}
            pt_scores = st.read_tensor(sf, "al_case1_lg_scores")::Vector{Float32}

            @test size(cm.keypoints_a) == (2, length(pt_ia))
            @test maximum(abs.((cm.keypoints_a .- 1.0f0) .- pt_kpts_a[:, pt_ia])) < 1.0f-3
            @test maximum(abs.((cm.keypoints_b .- 1.0f0) .- pt_kpts_b[:, pt_ib])) < 1.0f-3
            @test isapprox(cm.scores, pt_scores; atol = 5f-4, rtol = 5f-4)
        end

        @testset "FeaturePipeline(ALIKED, MutualNearestNeighbors)" begin
            img_a = st.read_tensor(sf, "al_case1_img_a")::Array{Float32,4}
            img_b = st.read_tensor(sf, "al_case1_img_b")::Array{Float32,4}
            it_a = NeuralFeatures.ImageTensor(img_a, :WHCB)
            it_b = NeuralFeatures.ImageTensor(img_b, :WHCB)

            mnn_spec = NeuralFeatures.FeaturePipeline(
                NeuralFeatures.ALIKED(; variant = :n16, max_keypoints = 4096, detection_threshold = 0.2f0),
                NeuralFeatures.MutualNearestNeighbors(),
            )
            mnn_pipe = prepare(mnn_spec; context = ctx, checkpoint_path = (extractor = al_ckpt,))
            cm = match_images(mnn_pipe, it_a, it_b)
            @test !isempty(cm.scores)

            w, h, _, _ = size(img_a)
            ws = NeuralFeatures.workspace(mnn_pipe; height = h, width = w)
            cm_ws = NeuralFeatures.match_images!(ws, mnn_pipe, it_a, it_b)
            @test cm_ws.keypoints_a == cm.keypoints_a && cm_ws.scores == cm.scores

            ea = NeuralFeatures.encode_image(mnn_pipe, it_a)
            eb = NeuralFeatures.encode_image(mnn_pipe, it_b)
            cm_enc = NeuralFeatures.match_encoded(mnn_pipe, ea, eb)
            @test cm_enc.keypoints_a == cm.keypoints_a && cm_enc.scores == cm.scores
        end

        sf = nothing
        GC.gc()
    end
end
