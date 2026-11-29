@testset "Full RoMa Outdoor PyTorch Oracle Parity & DenseWarp Sampling" begin
    dl_dir = joinpath(@__DIR__, "fixtures", "downloads")
    roma_ckpt = joinpath(dl_dir, "roma_outdoor.safetensors")
    golden_path = joinpath(dl_dir, "phase3c_golden.safetensors")

    if !(isfile(roma_ckpt) && isfile(golden_path))
        @info "Skipping Phase 3C Full RoMa parity tests (downloaded fixtures not present in $dl_dir)"
        @test true
    else
        st = NeuralFeatures.SafeTensors
        sf = st.load_safetensors(golden_path)
        ctx = NeuralFeatures.InferenceContext(NeuralFeatures.CPU(); precision = NeuralFeatures.FP32())

        @testset "Case 1: Coarse-Only (112x140) Stages, Flow Refiners & Sampling Parity" begin
            roma_c = prepare(
                NeuralFeatures.RoMa(; variant = :outdoor, coarse_size = (112, 140), upsample_size = (160, 200), upsample = false);
                context = ctx,
                checkpoint_path = roma_ckpt,
            )
            img_a = st.read_tensor(sf, "roma_case1_img_a")::Array{Float32,4}
            img_b = st.read_tensor(sf, "roma_case1_img_b")::Array{Float32,4}
            it_a = NeuralFeatures.ImageTensor(img_a, :WHCB)
            it_b = NeuralFeatures.ImageTensor(img_b, :WHCB)

            ws = NeuralFeatures.workspace(roma_c; height = 112, width = 140, batch = 1)
            NeuralFeatures._roma_preprocess_cpu!(ws.in_a_c, img_a, ws.rgb_a_tmp)
            NeuralFeatures._roma_dinov2_proj_cpu!(ws.f1_p16, ws.in_a_c, ws, roma_c.weights)
            @test isapprox(ws.dino_raw16, st.read_tensor(sf, "roma_case1_dinov2_a"); atol = 1f-3, rtol = 1f-3)

            NeuralFeatures._roma_forward_cpu!(ws, roma_c.weights, img_a, img_b)

            @test isapprox(ws.in_a_c, st.read_tensor(sf, "roma_case1_in_a"); atol = 5f-6, rtol = 5f-6)
            @test isapprox(ws.f1_p16, st.read_tensor(sf, "roma_case1_proj_a_16"); atol = 1f-3, rtol = 1f-3)
            @test isapprox(ws.pyr_a_c.p8, st.read_tensor(sf, "roma_case1_proj_a_8"); atol = 1f-3, rtol = 1f-3)
            @test isapprox(ws.pyr_a_c.p4, st.read_tensor(sf, "roma_case1_proj_a_4"); atol = 1f-3, rtol = 1f-3)
            @test isapprox(ws.pyr_a_c.p2, st.read_tensor(sf, "roma_case1_proj_a_2"); atol = 1f-3, rtol = 1f-3)
            @test isapprox(ws.pyr_a_c.p1, st.read_tensor(sf, "roma_case1_proj_a_1"); atol = 1f-3, rtol = 1f-3)
            @test isapprox(ws.gp_post, st.read_tensor(sf, "roma_case1_gp_16"); atol = 1f-3, rtol = 1f-3)
            @test isapprox(ws.ref_c16.flow, st.read_tensor(sf, "roma_case1_flow_16"); atol = 2f-3, rtol = 2f-3)
            @test isapprox(ws.ref_c16.cert, st.read_tensor(sf, "roma_case1_cert_16"); atol = 2f-3, rtol = 2f-3)
            @test isapprox(ws.ref_c1.flow, st.read_tensor(sf, "roma_case1_flow_1"); atol = 2f-3, rtol = 2f-3)
            @test isapprox(ws.ref_c1.cert, st.read_tensor(sf, "roma_case1_cert_1"); atol = 2f-3, rtol = 2f-3)

            dw = NeuralFeatures.match_images!(ws, roma_c, it_a, it_b)
            @test dw isa NeuralFeatures.DenseWarp
            @test dw.size_a == (112, 140)
            @test dw.size_b == (112, 140)
            @test size(dw.warp) == (2, 140, 112)
            @test size(dw.confidence) == (140, 112)

            pt_warp = st.read_tensor(sf, "roma_case1_warp_px")::Array{Float32,3}
            pt_conf = st.read_tensor(sf, "roma_case1_conf")::Matrix{Float32}
            @test maximum(abs.(dw.warp .- pt_warp)) < 5.0f-2
            @test maximum(abs.(dw.confidence .- pt_conf)) < 1.0f-3

            dw2 = match_images(roma_c, it_a, it_b)
            @test dw2.warp == dw.warp
            @test dw2.confidence == dw.confidence

            allocs = @allocated NeuralFeatures.match_images!(ws, roma_c, it_a, it_b)
            expected_payload = sizeof(dw.warp) + sizeof(dw.confidence)
            @test allocs <= expected_payload + 8192

            cm = NeuralFeatures.sample_matches(dw; num_samples = 500, threshold = 0.05f0)
            @test cm isa NeuralFeatures.CoordinateMatches
            @test 0 < size(cm.keypoints_a, 2) <= 500
            @test all(>(0.05f0), cm.scores)
            @test all(x -> 0.5f0 <= x <= 140.5f0, cm.keypoints_b[1, :])
            @test all(y -> 0.5f0 <= y <= 112.5f0, cm.keypoints_b[2, :])
        end

        @testset "Case 2: Two-Pass Upsample (112x140 -> 160x200) Parity" begin
            roma_u = prepare(
                NeuralFeatures.RoMa(; variant = :outdoor, coarse_size = (112, 140), upsample_size = (160, 200), upsample = true);
                context = ctx,
                checkpoint_path = roma_ckpt,
            )
            img_a = st.read_tensor(sf, "roma_case2_img_a")::Array{Float32,4}
            img_b = st.read_tensor(sf, "roma_case2_img_b")::Array{Float32,4}
            dw = match_images(roma_u, NeuralFeatures.ImageTensor(img_a, :WHCB), NeuralFeatures.ImageTensor(img_b, :WHCB))
            pt_warp = st.read_tensor(sf, "roma_case2_warp_px")::Array{Float32,3}
            pt_conf = st.read_tensor(sf, "roma_case2_conf")::Matrix{Float32}
            @test dw.size_a == (160, 200)
            @test dw.size_b == (160, 200)
            @test size(dw.warp) == (2, 200, 160)
            @test maximum(abs.(dw.warp .- pt_warp)) < 5.0f-2
            @test maximum(abs.(dw.confidence .- pt_conf)) < 1.0f-3
        end

        @testset "Case 3: Unequal Non-14-Divisible Sizes (137x195 vs 150x140)" begin
            roma_c = prepare(
                NeuralFeatures.RoMa(; variant = :outdoor, coarse_size = (112, 140), upsample_size = (160, 200), upsample = false);
                context = ctx,
                checkpoint_path = roma_ckpt,
            )
            img_a = st.read_tensor(sf, "roma_case3_img_a")::Array{Float32,4}
            img_b = st.read_tensor(sf, "roma_case3_img_b")::Array{Float32,4}
            dw = match_images(roma_c, NeuralFeatures.ImageTensor(img_a, :WHCB), NeuralFeatures.ImageTensor(img_b, :WHCB))
            pt_warp = st.read_tensor(sf, "roma_case3_warp_px")::Array{Float32,3}
            pt_conf = st.read_tensor(sf, "roma_case3_conf")::Matrix{Float32}
            @test dw.size_a == (137, 195)
            @test dw.size_b == (150, 140)
            @test size(dw.warp) == (2, 140, 112)
            @test maximum(abs.(dw.warp .- pt_warp)) < 5.0f-2
            @test maximum(abs.(dw.confidence .- pt_conf)) < 1.0f-3
        end

        sf = nothing
        GC.gc()
    end
end
