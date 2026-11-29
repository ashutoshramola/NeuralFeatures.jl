@testset "TinyRoMa Outdoor PyTorch Oracle Parity & DenseWarp Sampling" begin
    dl_dir = joinpath(@__DIR__, "fixtures", "downloads")
    tr_ckpt = joinpath(dl_dir, "tiny_roma_v1_outdoor.safetensors")
    golden_path = joinpath(dl_dir, "phase3b_golden.safetensors")

    if !(isfile(tr_ckpt) && isfile(golden_path))
        @info "Skipping Phase 3B TinyRoMa parity tests (downloaded fixtures not present in $dl_dir)"
        @test true
    else
        st = NeuralFeatures.SafeTensors
        sf = st.load_safetensors(golden_path)
        ctx = NeuralFeatures.InferenceContext(NeuralFeatures.CPU(); precision = NeuralFeatures.FP32())
        tr = prepare(NeuralFeatures.TinyRoMa(; variant = :outdoor, exact_softmax = false); context = ctx, checkpoint_path = tr_ckpt)

        @testset "Case 1: RGB (128x160) Stages, DenseWarp & Sampling Parity" begin
            img_a = st.read_tensor(sf, "tiny_case1_img_a")::Array{Float32,4}
            img_b = st.read_tensor(sf, "tiny_case1_img_b")::Array{Float32,4}
            it_a = NeuralFeatures.ImageTensor(img_a, :WHCB)
            it_b = NeuralFeatures.ImageTensor(img_b, :WHCB)

            ws = NeuralFeatures.workspace(tr; height = 128, width = 160, batch = 1)
            NeuralFeatures._tiny_roma_backbone_cpu!(ws.bb_a, tr.weights, img_a, ws.im2col_scratch)
            @test isapprox(ws.bb_a.b2_1, st.read_tensor(sf, "tiny_case1_x2_a"); atol = 5f-4, rtol = 5f-4)
            @test isapprox(ws.bb_a.feats, st.read_tensor(sf, "tiny_case1_feats_a"); atol = 5f-4, rtol = 5f-4)

            dw = match_images(tr, it_a, it_b)
            @test dw isa NeuralFeatures.DenseWarp
            @test dw.size_a == (128, 160)
            @test dw.size_b == (128, 160)
            @test size(dw.warp) == (2, 160, 128)
            @test size(dw.confidence) == (160, 128)

            pt_warp = st.read_tensor(sf, "tiny_case1_warp_px")::Array{Float32,3}
            pt_conf = st.read_tensor(sf, "tiny_case1_conf")::Matrix{Float32}
            @test maximum(abs.(dw.warp .- pt_warp)) < 1.0f-2
            @test maximum(abs.(dw.confidence .- pt_conf)) < 5.0f-4

            dw2 = NeuralFeatures.match_images!(ws, tr, it_a, it_b)
            @test dw2.warp == dw.warp
            @test dw2.confidence == dw.confidence

            allocs = @allocated NeuralFeatures.match_images!(ws, tr, it_a, it_b)
            expected_payload = sizeof(dw2.warp) + sizeof(dw2.confidence)
            @test allocs <= expected_payload + 2048

            cm = NeuralFeatures.sample_matches(dw; num_samples = 500, threshold = 0.05f0)
            @test cm isa NeuralFeatures.CoordinateMatches
            @test 0 < size(cm.keypoints_a, 2) <= 500
            @test all(>(0.05f0), cm.scores)
            @test all(x -> 0.5f0 <= x <= 160.5f0, cm.keypoints_b[1, :])
            @test all(y -> 0.5f0 <= y <= 128.5f0, cm.keypoints_b[2, :])
        end

        @testset "Case 2: Unequal Non-32-Divisible RGB (137x195 vs 150x140)" begin
            img_a = st.read_tensor(sf, "tiny_case2_img_a")::Array{Float32,4}
            img_b = st.read_tensor(sf, "tiny_case2_img_b")::Array{Float32,4}
            dw = match_images(tr, NeuralFeatures.ImageTensor(img_a, :WHCB), NeuralFeatures.ImageTensor(img_b, :WHCB))
            pt_warp = st.read_tensor(sf, "tiny_case2_warp_px")::Array{Float32,3}
            pt_conf = st.read_tensor(sf, "tiny_case2_conf")::Matrix{Float32}
            @test dw.size_a == (137, 195)
            @test dw.size_b == (150, 140)
            @test size(dw.warp) == (2, 195, 137)
            @test maximum(abs.(dw.warp .- pt_warp)) < 1.0f-2
            @test maximum(abs.(dw.confidence .- pt_conf)) < 5.0f-4
        end

        @testset "Case 3: Exact Softmax Parity" begin
            tr_exact = prepare(NeuralFeatures.TinyRoMa(; variant = :outdoor, exact_softmax = true); context = ctx, checkpoint_path = tr_ckpt)
            img_a = st.read_tensor(sf, "tiny_case3_img_a")::Array{Float32,4}
            img_b = st.read_tensor(sf, "tiny_case3_img_b")::Array{Float32,4}
            dw = match_images(tr_exact, NeuralFeatures.ImageTensor(img_a, :WHCB), NeuralFeatures.ImageTensor(img_b, :WHCB))
            pt_warp = st.read_tensor(sf, "tiny_case3_warp_px")::Array{Float32,3}
            pt_conf = st.read_tensor(sf, "tiny_case3_conf")::Matrix{Float32}
            @test maximum(abs.(dw.warp .- pt_warp)) < 5.0f-2
            @test maximum(abs.(dw.confidence .- pt_conf)) < 5.0f-4
        end

        sf = nothing
        GC.gc()
    end
end
