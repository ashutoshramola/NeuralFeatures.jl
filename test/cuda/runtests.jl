using Test
using CUDA
using cuDNN
using ImageCore
using NeuralFeatures

@testset "NeuralFeaturesCUDAExt Smoke Tests" begin
    @test CUDA.functional()
    @test cuDNN.functional()
    @test NeuralFeatures._cuda_available()
    @test Base.get_extension(NeuralFeatures, :NeuralFeaturesCUDAExt) !== nothing
    @test Base.get_extension(NeuralFeatures, :NeuralFeaturesImageCoreExt) !== nothing

    info = NeuralFeatures._cuda_smoke_test(; device = 0)
    @info "CUDA smoke test telemetry" info...
    @test info.conv_rel_err < 1.0f-5
    @test info.conv_max_err < 5.0f-5
    @test info.gemm_max_err < 1.0f-5
    @test info.kernel_max_err == 0.0f0
    @test info.stream_max_err == 0.0f0

    # Verify ImageCore extension + CUDA allowscalar(false) coexistence
    img = fill(ImageCore.RGB{ImageCore.N0f8}(0.25, 0.5, 0.75), 8, 8)
    it = NeuralFeatures.ImageTensor(img)
    @test it.layout === :HWC
    @test size(it.data) == (8, 8, 3)

    # Verify reverse extension load order in a fresh subprocess
    proj = @__DIR__
    cmd = `$(Base.julia_cmd()) --project=$proj -e 'using NeuralFeatures; @assert !NeuralFeatures._cuda_available(); using CUDA, cuDNN; @assert NeuralFeatures._cuda_available(); info = NeuralFeatures._cuda_smoke_test(); @assert info.conv_rel_err < 1f-5 && info.conv_max_err < 5f-5'`
    @test success(cmd)
end

@testset "XFeat & XFeat* CUDA Parity (RTX 4070)" begin
    CUDA.allowscalar(false)
    dl_dir = joinpath(@__DIR__, "..", "fixtures", "downloads")
    ckpt_path = joinpath(dl_dir, "xfeat.safetensors")
    golden_path = joinpath(dl_dir, "xfeat_golden.safetensors")

    if !(isfile(ckpt_path) && isfile(golden_path))
        @info "Skipping CUDA XFeat parity tests (downloaded fixtures not present)"
        @test true
    else
        st = NeuralFeatures.SafeTensors
        sf = st.load_safetensors(golden_path)
        ctx = NeuralFeatures.InferenceContext(NeuralFeatures.CUDABackend(; device = 0); precision = NeuralFeatures.FP32())
        xf = prepare(NeuralFeatures.XFeat(); context = ctx, checkpoint_path = ckpt_path)
        xfs = prepare(NeuralFeatures.XFeatStar(); context = ctx, checkpoint_path = ckpt_path)

        @testset "Case 1: Grayscale (128x160) CUDA Parity & Residency" begin
            img_a = st.read_tensor(sf, "case1_img_a")::Array{Float32,4}
            img_b = st.read_tensor(sf, "case1_img_b")::Array{Float32,4}
            it_a = NeuralFeatures.ImageTensor(img_a, :WHCB)
            it_b = NeuralFeatures.ImageTensor(img_b, :WHCB)

            fa_dev = extract(xf, it_a)
            @test fa_dev.keypoints isa CUDA.CuMatrix{Float32}
            @test fa_dev.scores isa CUDA.CuVector{Float32}
            @test fa_dev.descriptors isa CUDA.CuMatrix{Float32}

            fb_dev = extract(xf, it_b)
            fa = NeuralFeatures.to_host(fa_dev)
            @test fa.keypoints isa Matrix{Float32}

            pt_kpts_a = st.read_tensor(sf, "case1_sp_kpts_a")::Matrix{Float32}
            pt_scores_a = st.read_tensor(sf, "case1_sp_scores_a")::Vector{Float32}
            pt_descs_a = st.read_tensor(sf, "case1_sp_descs_a")::Matrix{Float32}
            @test size(fa.keypoints) == size(pt_kpts_a)
            @test maximum(abs.((fa.keypoints .- 1.0f0) .- pt_kpts_a)) < 1.0f-3
            @test maximum(abs.(fa.scores .- pt_scores_a)) < 2.0f-4
            @test isapprox(fa.descriptors, pt_descs_a; atol = 2f-4, rtol = 2f-4)

            # Warmed CUDA workspace reuse & lease exclusivity
            ws = NeuralFeatures.workspace(xf; height = 128, width = 160, batch = 1)
            fa2 = NeuralFeatures.to_host(NeuralFeatures.extract!(ws, xf, it_a))
            @test fa2.keypoints == fa.keypoints
            @test fa2.scores == fa.scores

            m_dev = match_features(NeuralFeatures.MutualNearestNeighbors(), fa_dev, fb_dev)
            @test m_dev.indices_a isa CUDA.CuVector{Int32}
            m = NeuralFeatures.to_host(m_dev)
            pt_ia = Int32.(st.read_tensor(sf, "case1_mnn_idx_a")) .+ Int32(1)
            pt_ib = Int32.(st.read_tensor(sf, "case1_mnn_idx_b")) .+ Int32(1)
            @test m.indices_a == pt_ia
            @test m.indices_b == pt_ib

            star_dev = match_images(xfs, it_a, it_b)
            @test star_dev.keypoints_a isa CUDA.CuMatrix{Float32}
            star = NeuralFeatures.to_host(star_dev)
            pt_star_a = st.read_tensor(sf, "case1_star_pts_a")::Matrix{Float32}
            pt_star_b = st.read_tensor(sf, "case1_star_pts_b")::Matrix{Float32}
            @test size(star.keypoints_a) == size(pt_star_a)
            @test maximum(abs.((star.keypoints_a .- 1.0f0) .- pt_star_a)) < 1.0f-3
            @test maximum(abs.((star.keypoints_b .- 1.0f0) .- pt_star_b)) < 1.0f-3
            @test all(>(0.25f0), star.scores)
        end

        @testset "Case 2: Odd Non-Square RGB (137x195x3) CUDA Parity" begin
            img_a = st.read_tensor(sf, "case2_img_a")::Array{Float32,4}
            img_b = st.read_tensor(sf, "case2_img_b")::Array{Float32,4}
            it_a = NeuralFeatures.ImageTensor(img_a, :WHCB)
            it_b = NeuralFeatures.ImageTensor(img_b, :WHCB)

            fa = NeuralFeatures.to_host(extract(xf, it_a))
            pt_kpts = st.read_tensor(sf, "case2_sp_kpts_a")::Matrix{Float32}
            pt_scores = st.read_tensor(sf, "case2_sp_scores_a")::Vector{Float32}
            pt_descs = st.read_tensor(sf, "case2_sp_descs_a")::Matrix{Float32}
            @test size(fa.keypoints) == size(pt_kpts)
            @test maximum(abs.((fa.keypoints .- 1.0f0) .- pt_kpts)) < 1.0f-3
            @test maximum(abs.(fa.scores .- pt_scores)) < 2.0f-4
            @test isapprox(fa.descriptors, pt_descs; atol = 2f-4, rtol = 2f-4)

            star = NeuralFeatures.to_host(match_images(xfs, it_a, it_b))
            pt_star_a = st.read_tensor(sf, "case2_star_pts_a")::Matrix{Float32}
            pt_star_b = st.read_tensor(sf, "case2_star_pts_b")::Matrix{Float32}
            @test size(star.keypoints_a) == size(pt_star_a)
            @test maximum(abs.((star.keypoints_a .- 1.0f0) .- pt_star_a)) < 1.0f-3
            @test maximum(abs.((star.keypoints_b .- 1.0f0) .- pt_star_b)) < 1.0f-3
        end

        @testset "Case 3: Flat Constant Image (96x96) CUDA" begin
            flat = st.read_tensor(sf, "case3_flat")::Array{Float32,4}
            fa = NeuralFeatures.to_host(extract(xf, NeuralFeatures.ImageTensor(flat, :WHCB)))
            @test size(fa.keypoints) == (2, 0)
            @test isempty(fa.scores)
            @test size(fa.descriptors) == (64, 0)
        end

        sf = nothing
        GC.gc()
    end
end
