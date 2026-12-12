function _sp_test_golden(path::String)
    st = NeuralFeatures.SafeTensors
    bytes = read(path)
    hlen = Int(ltoh(only(reinterpret(UInt64, view(bytes, 1:8)))))
    header = String(bytes[9:(8 + hlen)])
    adapted = replace(header, "\"dtype\":\"I32\"" => "\"dtype\":\"F32\"")
    @assert ncodeunits(adapted) == hlen
    copyto!(bytes, 9, codeunits(adapted), 1, hlen)
    md, ts, names = st._parse_header(bytes, 9, 8 + hlen)
    return st.SafeTensorsFile(path, bytes, 9 + hlen, md, ts, names)
end

@testset "SuperPoint & FeaturePipeline PyTorch Oracle Parity" begin
    dl_dir = joinpath(@__DIR__, "fixtures", "downloads")
    sp_ckpt = joinpath(dl_dir, "superpoint.safetensors")
    lg_sp_ckpt = joinpath(dl_dir, "lightglue_superpoint.safetensors")
    golden_path = joinpath(dl_dir, "phase2a_golden.safetensors")

    if !(isfile(sp_ckpt) && isfile(lg_sp_ckpt) && isfile(golden_path))
        @info "Skipping Phase 2A SuperPoint & FeaturePipeline parity tests (downloaded fixtures not present in $dl_dir)"
        @test true
    else
        st = NeuralFeatures.SafeTensors
        sf = _sp_test_golden(golden_path)
        read_i32(key) = reinterpret(Int32, st.read_tensor(sf, key)::Vector{Float32})
        ctx = NeuralFeatures.InferenceContext(NeuralFeatures.CPU(); precision = NeuralFeatures.FP32())
        sp = prepare(NeuralFeatures.SuperPoint(; max_keypoints = 2048, keypoint_threshold = 0.005f0, nms_radius = 4); context = ctx, checkpoint_path = sp_ckpt)

        @testset "Case 1: Grayscale (128x160) SuperPoint Parity" begin
            img_a = st.read_tensor(sf, "sp_case1_img_a")::Array{Float32,4}
            img_b = st.read_tensor(sf, "sp_case1_img_b")::Array{Float32,4}
            it_a = NeuralFeatures.ImageTensor(img_a, :WHCB)
            it_b = NeuralFeatures.ImageTensor(img_b, :WHCB)

            ws = NeuralFeatures.workspace(sp; height = 128, width = 160, batch = 1)
            NeuralFeatures._superpoint_forward_cpu!(ws, sp.weights, img_a, sp.spec.nms_radius, 4)

            @test isapprox(ws.det_heatmap, st.read_tensor(sf, "sp_case1_nms_scores_a"); atol = 2f-4, rtol = 2f-4)
            @test isapprox(ws.desc_map, st.read_tensor(sf, "sp_case1_dense_descs_a"); atol = 2f-4, rtol = 2f-4)

            fa = extract(sp, it_a)
            pt_kpts = st.read_tensor(sf, "sp_case1_kpts_a")::Matrix{Float32}
            pt_scores = st.read_tensor(sf, "sp_case1_scores_a")::Vector{Float32}
            pt_descs = st.read_tensor(sf, "sp_case1_descs_a")::Matrix{Float32}

            @test fa.family === NeuralFeatures.SuperPointDescriptor()
            @test fa.image_size == (128, 160)
            @test size(fa.keypoints) == size(pt_kpts)
            @test maximum(abs.((fa.keypoints .- 1.0f0) .- pt_kpts)) < 1.0f-3
            @test maximum(abs.(fa.scores .- pt_scores)) < 2.0f-4
            @test isapprox(fa.descriptors, pt_descs; atol = 2f-4, rtol = 2f-4)

            fa2 = NeuralFeatures.extract!(ws, sp, it_a)
            @test fa2.keypoints == fa.keypoints
            @test fa2.scores == fa.scores
            @test fa2.descriptors == fa.descriptors

            # Warmed extraction scratch overhead check (only returned payload allocates)
            allocs = @allocated NeuralFeatures.extract!(ws, sp, it_a)
            expected_payload = sizeof(fa2.keypoints) + sizeof(fa2.scores) + sizeof(fa2.descriptors)
            @test allocs <= expected_payload + 1024

            fb = extract(sp, it_b)
            @test size(fb.keypoints) == size(st.read_tensor(sf, "sp_case1_kpts_b")::Matrix{Float32})
        end

        @testset "Case 2: Odd Non-Square RGB (137x195x3) SuperPoint Parity" begin
            img_a = st.read_tensor(sf, "sp_case2_img_a")::Array{Float32,4}
            it_a = NeuralFeatures.ImageTensor(img_a, :WHCB)
            fa = extract(sp, it_a)
            pt_kpts = st.read_tensor(sf, "sp_case2_kpts_a")::Matrix{Float32}
            pt_scores = st.read_tensor(sf, "sp_case2_scores_a")::Vector{Float32}
            pt_descs = st.read_tensor(sf, "sp_case2_descs_a")::Matrix{Float32}
            @test size(fa.keypoints) == size(pt_kpts)
            @test maximum(abs.((fa.keypoints .- 1.0f0) .- pt_kpts)) < 1.0f-3
            @test maximum(abs.(fa.scores .- pt_scores)) < 2.0f-4
            @test isapprox(fa.descriptors, pt_descs; atol = 2f-4, rtol = 2f-4)
        end

        @testset "Case 3: Flat Constant Image (96x96) SuperPoint" begin
            flat = st.read_tensor(sf, "sp_case3_flat")::Array{Float32,4}
            fa = extract(sp, NeuralFeatures.ImageTensor(flat, :WHCB))
            @test size(fa.keypoints) == (2, 0)
            @test isempty(fa.scores)
            @test size(fa.descriptors) == (256, 0)
        end

        @testset "FeaturePipeline(SuperPoint, LightGlue) End-to-End" begin
            img_a = st.read_tensor(sf, "sp_case1_img_a")::Array{Float32,4}
            img_b = st.read_tensor(sf, "sp_case1_img_b")::Array{Float32,4}
            it_a = NeuralFeatures.ImageTensor(img_a, :WHCB)
            it_b = NeuralFeatures.ImageTensor(img_b, :WHCB)

            pipe_spec = NeuralFeatures.FeaturePipeline(
                NeuralFeatures.SuperPoint(; max_keypoints = 2048, keypoint_threshold = 0.005f0, nms_radius = 4),
                NeuralFeatures.LightGlue(:superpoint; depth_confidence = 0.95f0, width_confidence = 0.99f0, filter_threshold = 0.1f0),
            )
            @test_throws ArgumentError prepare(pipe_spec; context = ctx, checkpoint_path = sp_ckpt)
            @test_throws ArgumentError prepare(pipe_spec; context = ctx, checkpoint_path = (bad = sp_ckpt,))

            pipe = prepare(pipe_spec; context = ctx, checkpoint_path = (extractor = sp_ckpt, matcher = lg_sp_ckpt))
            cm = match_images(pipe, it_a, it_b)
            pt_ia = Int.(read_i32("lg_sp_adapt_idx_a")) .+ 1
            pt_ib = Int.(read_i32("lg_sp_adapt_idx_b")) .+ 1
            pt_kpts_a = st.read_tensor(sf, "sp_case1_kpts_a")::Matrix{Float32}
            pt_kpts_b = st.read_tensor(sf, "sp_case1_kpts_b")::Matrix{Float32}
            pt_scores = st.read_tensor(sf, "lg_sp_adapt_scores")::Vector{Float32}

            @test size(cm.keypoints_a) == (2, length(pt_ia))
            @test maximum(abs.((cm.keypoints_a .- 1.0f0) .- pt_kpts_a[:, pt_ia])) < 1.0f-3
            @test maximum(abs.((cm.keypoints_b .- 1.0f0) .- pt_kpts_b[:, pt_ib])) < 1.0f-3
            @test isapprox(cm.scores, pt_scores; atol = 5f-4, rtol = 5f-4)

            # Wrapping already prepared stages
            lg_pre = prepare(pipe_spec.matcher; context = ctx, checkpoint_path = lg_sp_ckpt)
            pipe2 = prepare(sp, lg_pre)
            cm2 = match_images(pipe2, it_a, it_b)
            @test cm2.keypoints_a == cm.keypoints_a
            @test cm2.scores == cm.scores
        end

        @testset "FeaturePipeline(SuperPoint, MutualNearestNeighbors)" begin
            img_a = st.read_tensor(sf, "sp_case1_img_a")::Array{Float32,4}
            img_b = st.read_tensor(sf, "sp_case1_img_b")::Array{Float32,4}
            it_a = NeuralFeatures.ImageTensor(img_a, :WHCB)
            it_b = NeuralFeatures.ImageTensor(img_b, :WHCB)

            mnn_spec = NeuralFeatures.FeaturePipeline(
                NeuralFeatures.SuperPoint(; max_keypoints = 2048, keypoint_threshold = 0.005f0, nms_radius = 4),
                NeuralFeatures.MutualNearestNeighbors(),
            )
            mnn_pipe = prepare(mnn_spec; context = ctx, checkpoint_path = (extractor = sp_ckpt,))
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
