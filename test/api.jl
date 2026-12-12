using NeuralFeatures
using ImageCore
using Test

const NF = NeuralFeatures

if !@isdefined(_ZeroBasedArray)
    struct _ZeroBasedArray{T,N,A<:AbstractArray{T,N}} <: AbstractArray{T,N}
        parent::A
    end
    Base.size(a::_ZeroBasedArray) = size(a.parent)
    Base.axes(a::_ZeroBasedArray{T,N}) where {T,N} = ntuple(d -> 0:(size(a.parent, d) - 1), N)
    Base.IndexStyle(::Type{<:_ZeroBasedArray}) = IndexCartesian()
    Base.@propagate_inbounds Base.getindex(a::_ZeroBasedArray{T,N}, I::Vararg{Int,N}) where {T,N} =
        a.parent[(I .+ 1)...]
end

@testset "Public API & Contracts" begin
    @testset "Backends & Precision" begin
        ctx_default = NF.InferenceContext()
        @test ctx_default.backend === NF.CPU()
        @test ctx_default.precision === NF.FP32()

        ctx_cuda = NF.InferenceContext(NF.CUDABackend(; device = 0); precision = NF.MixedPrecision())
        @test ctx_cuda.backend == NF.CUDABackend(0)
        @test ctx_cuda.precision == NF.MixedPrecision(NF.FP16(), NF.FP32())
        @test_throws ArgumentError NF.CUDABackend(; device = -1)

        @test NF.DIAGNOSTICS[] === false
        Base.ScopedValues.@with NF.DIAGNOSTICS => true begin
            @test NF.DIAGNOSTICS[] === true
        end
        @test NF.DIAGNOSTICS[] === false
    end

    @testset "Model Specs & FeaturePipeline Compatibility" begin
        xf = NF.XFeat()
        @test xf.top_k == 4096
        @test xf.detection_threshold == 0.05f0
        @test_throws ArgumentError NF.XFeat(; top_k = 0)

        xfs = NF.XFeatStar()
        @test xfs.multiscale === true
        @test xfs.confidence_threshold == 0.25f0

        al = NF.ALIKED()
        sp = NF.SuperPoint()
        lg_al = NF.LightGlue(:aliked)
        lg_sp = NF.LightGlue(:superpoint)

        @test NF.FeaturePipeline(al, lg_al) isa NF.FeaturePipeline
        @test NF.FeaturePipeline(sp, lg_sp) isa NF.FeaturePipeline
        @test NF.FeaturePipeline(xf, NF.MutualNearestNeighbors()) isa NF.FeaturePipeline
        @test_throws ArgumentError NF.FeaturePipeline(al, lg_sp)
        @test_throws ArgumentError NF.FeaturePipeline(sp, lg_al)
        @test_throws ArgumentError NF.FeaturePipeline(xf, lg_al)

        ap = NF.AdaptivePipeline(xfs, NF.FeaturePipeline(al, lg_al))
        @test ap.min_inliers == 30
        @test ap.min_coverage == 0.15f0
        @test_throws ArgumentError NF.AdaptivePipeline(xfs, NF.LoFTR(); min_coverage = 1.5f0)
    end

    @testset "ImageTensor & ImageCore Extension" begin
        gray = zeros(Float32, 16, 24)
        it_gray = NF.ImageTensor(gray)
        @test it_gray.layout === :HW
        @test size(it_gray.data) == (16, 24)

        rgb = zeros(Float32, 16, 24, 3)
        @test NF.ImageTensor(rgb, :HWC).layout === :HWC
        @test_throws ArgumentError NF.ImageTensor(zeros(Float32, 16, 24, 2), :HWC)
        @test_throws ArgumentError NF.ImageTensor(gray, :HWC)
        @test_throws ArgumentError NF.ImageTensor(gray, :BAD)

        img_g = fill(ImageCore.Gray{ImageCore.N0f8}(0.5), 8, 10)
        tg = NF.ImageTensor(img_g)
        @test tg.layout === :HW
        @test eltype(tg.data) === Float32
        @test size(tg.data) == (8, 10)
        @test isapprox(tg.data[1, 1], Float32(ImageCore.N0f8(0.5)); atol = 1e-6)

        img_rgb = fill(ImageCore.RGB{ImageCore.N0f8}(0.2, 0.4, 0.8), 8, 10)
        trgb = NF.ImageTensor(img_rgb)
        @test trgb.layout === :HWC
        @test size(trgb.data) == (8, 10, 3)
        @test trgb.data[1, 1, 1] < trgb.data[1, 1, 2] < trgb.data[1, 1, 3]

        zmat_raw = Float32[(i + 2 * j) / 100 for i in 1:8, j in 1:10]
        zmat = _ZeroBasedArray(zmat_raw)
        @test NF._to_whcb_f32(zmat) == NF._to_whcb_f32(zmat_raw)

        for (layout, dims) in (
            (:HW, (8, 10)),
            (:HWC, (8, 10, 3)),
            (:CHW, (3, 8, 10)),
            (:WHC, (10, 8, 3)),
            (:WHCB, (10, 8, 3, 2)),
            (:NCHW, (2, 3, 8, 10)),
        )
            raw = reshape(Float32.(1:prod(dims)) ./ prod(dims), dims...)
            zarr = _ZeroBasedArray(raw)
            @test NF._to_whcb_f32(NF.ImageTensor(zarr, layout)) == NF._to_whcb_f32(NF.ImageTensor(raw, layout))
        end

        zgray = _ZeroBasedArray(fill(ImageCore.Gray{ImageCore.N0f8}(0.3), 8, 10))
        @test NF._to_whcb_f32(NF.ImageTensor(zgray)) == NF._to_whcb_f32(NF.ImageTensor(zgray.parent))
        zrgb = _ZeroBasedArray(img_rgb)
        @test NF._to_whcb_f32(NF.ImageTensor(zrgb)) == NF._to_whcb_f32(NF.ImageTensor(img_rgb))
    end

    @testset "Checkpoint Registry & Resolve" begin
        all_ckpts = NF.checkpoints()
        @test length(all_ckpts) >= 9
        xf_ckpt = NF.checkpoint_info(:xfeat)
        @test xf_ckpt.upstream_commit == "e92685f57f8318b18725c5c8c0bd28c7fe188d9a"
        @test xf_ckpt.source_sha256 == "0f5187fd7bedd26c7fe6acc9685444493a165a35ecc087b33c2db3627f3ea10b"
        @test xf_ckpt.safetensors_sha256 == "d094564230ecab7d3984c0fae055dce9e80050c0fd2fdcf96b165576af5e8571"
        @test xf_ckpt.commercial_use === true
        @test NF.checkpoint_info(:superpoint).commercial_use === false
        @test NF.checkpoint_info(:eloftr_outdoor).commercial_use === false
        @test_throws ArgumentError NF.checkpoint_info(:nonexistent)

        mktempdir() do dir
            fake = joinpath(dir, "bad.safetensors")
            write(fake, UInt8[1, 2, 3, 4])
            @test_throws ErrorException NF.resolve_checkpoint(xf_ckpt; path = fake, verify_hash = true)
            @test NF.resolve_checkpoint(xf_ckpt; path = fake, verify_hash = false) == fake
        end

        artifacts_toml = normpath(joinpath(@__DIR__, "..", "Artifacts.toml"))
        @test isfile(artifacts_toml)
        meta = NF.Artifacts.load_artifacts_toml(artifacts_toml)
        for spec in all_ckpts
            if spec.artifact_name === nothing
                @test spec.id in (:superpoint, :eloftr_outdoor)
            else
                @test haskey(meta, spec.artifact_name)
                @test NF.Artifacts.artifact_hash(spec.artifact_name, artifacts_toml) !== nothing
                @test get(meta[spec.artifact_name], "lazy", false) === true
            end
        end
    end

    @testset "to_host & Result Containers" begin
        f = NF.Features(NF.XFeatDescriptor(), zeros(Float32, 2, 4), ones(Float32, 4), zeros(Float32, 64, 4), (480, 640))
        @test NF.to_host(f) isa NF.Features
        @test NF.to_host(f).image_size == (480, 640)

        m = NF.SparseMatches(Int32[1, 2], Int32[3, 4], Float32[0.9, 0.8])
        @test NF.to_host(m).indices_a == Int32[1, 2]
        @test NF.to_host(m) === m
        @test NF.to_host(f) === f
        w = NF.DenseWarp(zeros(Float32, 2, 3, 4), ones(Float32, 3, 4), (4, 3), (4, 3))
        @test NF.to_host(w) === w
    end

    @testset "v0.1.2 MNN Families, Host Views & Atomic Artifacts" begin
        for (fam, dim) in (
            (NF.XFeatDescriptor(), 64),
            (NF.ALIKEDDescriptor(), 128),
            (NF.SuperPointDescriptor(), 256),
        )
            da = zeros(Float32, dim, 3)
            db = zeros(Float32, dim, 3)
            da[1, 1] = 1f0; da[2, 2] = 1f0; da[3, 3] = 1f0
            db[1, 2] = 1f0; db[2, 1] = 1f0; db[3, 3] = 1f0
            fa = NF.Features(fam, zeros(Float32, 2, 3), ones(Float32, 3), da, (64, 64))
            fb = NF.Features(fam, zeros(Float32, 2, 3), ones(Float32, 3), db, (64, 64))
            ms = NF.match_features(NF.MutualNearestNeighbors(), fa, fb)
            @test ms.indices_a == Int32[1, 2, 3]
            @test ms.indices_b == Int32[2, 1, 3]
            @test ms.scores == Float32[1, 1, 1]
        end

        fa_al = NF.Features(NF.ALIKEDDescriptor(), zeros(Float32, 2, 2), ones(Float32, 2), zeros(Float32, 128, 2), (64, 64))
        fb_sp = NF.Features(NF.SuperPointDescriptor(), zeros(Float32, 2, 2), ones(Float32, 2), zeros(Float32, 256, 2), (64, 64))
        @test_throws ArgumentError NF.match_features(NF.MutualNearestNeighbors(), fa_al, fb_sp)

        fa_bad = NF.Features(NF.ALIKEDDescriptor(), zeros(Float32, 2, 0), Float32[], zeros(Float32, 64, 0), (64, 64))
        @test_throws DimensionMismatch NF.match_features(NF.MutualNearestNeighbors(), fa_bad, fa_al)

        for ms in (false, true), k in (1, 4, 5, 4096)
            spec = NF.XFeatStar(; multiscale=ms, top_k=k)
            n = ms && k >= 5 ? 54 : 32
            @test NF._check_xfeatstar_workspace(spec, n, n, 1) === nothing
            @test_throws ArgumentError NF._check_xfeatstar_workspace(spec, n - 1, n, 1)
            @test_throws ArgumentError NF._check_xfeatstar_workspace(spec, n, n - 1, 1)
        end

        v = view(Float32.(reshape(1:(8 * 6 * 3 * 2), 8, 6, 3, 2)), :, :, :, 1:1)
        out = NF._cuda_img_input(NF.ImageTensor(v, :WHCB))
        @test out isa Array{Float32,4}
        @test size(out) == (8, 6, 3, 1)
        @test out == Array(v)

        mktempdir() do tmp
            sentinel = joinpath(tmp, "Artifacts.toml")
            expected = "# sentinel\n[keep]\ngit-tree-sha1 = \"0000000000000000000000000000000000000000\"\n"
            write(sentinel, expected)
            root = dirname(@__DIR__)
            script = joinpath(root, "tools", "build_artifacts.jl")
            code = """
            push!(LOAD_PATH, "@stdlib")
            mod = Module()
            Base.include(mod, ARGS[1])
            Base.invokelatest(
                mod.build_artifacts;
                dl_dir = ARGS[2],
                out_dir = ARGS[3],
                artifacts_toml = ARGS[4],
            )
            """
            cmd = `$(Base.julia_cmd()) --startup-file=no --project=$root -e $code -- $script $(joinpath(tmp, "empty_dl")) $(joinpath(tmp, "out")) $sentinel`
            err_io = IOBuffer()
            ok = success(pipeline(cmd; stdout = devnull, stderr = err_io))
            @test !ok
            @test occursin("Missing converted SafeTensors checkpoint", String(take!(err_io)))
            @test isfile(sentinel)
            @test read(sentinel, String) == expected
        end
    end

    @testset "v0.2.2 Validation, MNN Filtering, NaN Grid Safety, Alpha ImageCore & Cache Layout" begin
        @test_throws ArgumentError NF.XFeat(; detection_threshold = NaN32)
        @test_throws ArgumentError NF.XFeat(; detection_threshold = Inf32)
        @test_throws ArgumentError NF.ALIKED(; detection_threshold = NaN32)
        @test_throws ArgumentError NF.ALIKED(; detection_threshold = -Inf32)
        @test NF.ALIKED(; detection_threshold = 0.0f0).detection_threshold == 0.0f0
        @test_throws ArgumentError NF.SuperPoint(; keypoint_threshold = NaN32)
        @test_throws ArgumentError NF.SuperPoint(; keypoint_threshold = -0.1f0)
        @test_throws ArgumentError NF.LightGlue(; depth_confidence = NaN32)
        @test_throws ArgumentError NF.LightGlue(; filter_threshold = Inf32)
        @test NF.LightGlue(; depth_confidence = -1.0f0, width_confidence = -1.0f0).depth_confidence == -1.0f0
        @test_throws ArgumentError NF.MutualNearestNeighbors(; min_score = NaN32)
        @test_throws ArgumentError NF.MutualNearestNeighbors(; min_score = -1.5f0)
        @test_throws ArgumentError NF.MutualNearestNeighbors(; min_score = 1.5f0)
        @test_throws ArgumentError NF.LoFTR(; match_threshold = NaN32)
        @test_throws ArgumentError NF.LoFTR(; match_threshold = -0.1f0)
        @test_throws ArgumentError NF.EfficientLoFTR(; match_threshold = 1.2f0)

        k_ab = Float32[1 2; 3 4]
        da = Float32[1 0; 0 1]
        db = Float32[-0.5f0 -0.9f0; -0.9f0 0.5f0]
        fa = NF.Features(NF.XFeatDescriptor(), k_ab, ones(Float32, 2), da, (16, 16))
        fb = NF.Features(NF.XFeatDescriptor(), k_ab, ones(Float32, 2), db, (16, 16))
        @test NF.match_features(NF.MutualNearestNeighbors(), fa, fb).indices_a == Int32[1, 2]
        @test NF.match_features(NF.MutualNearestNeighbors(; min_score = -0.6f0), fa, fb).indices_a == Int32[1, 2]
        @test NF.match_features(NF.MutualNearestNeighbors(; min_score = -0.2f0), fa, fb).indices_a == Int32[2]
        @test NF.match_features(NF.MutualNearestNeighbors(; min_score = 0.0f0), fa, fb).indices_a == Int32[2]
        @test isempty(NF.match_features(NF.MutualNearestNeighbors(; min_score = 0.8f0), fa, fb).indices_a)

        m_view = NF.SparseMatches(view(Int32[1, 2], 1:2), view(Int32[2, 1], 1:2), view(Float32[0.7f0, 0.4f0], 1:2))
        fa_view = NF.Features(NF.ALIKEDDescriptor(), view(k_ab, :, :), ones(Float32, 2), da, (16, 16))
        gathered = NF._gather_pipeline_coordinates(fa_view, fa_view, m_view)
        @test gathered.keypoints_a == Float32[1 2; 3 4]
        @test gathered.keypoints_b == Float32[2 1; 4 3]
        @test gathered.scores == Float32[0.7f0, 0.4f0]

        for px in (
            ImageCore.RGBA{ImageCore.N0f8}(0.2, 0.4, 0.6, 0.8),
            ImageCore.ARGB{ImageCore.N0f8}(0.2, 0.4, 0.6, 0.8),
            ImageCore.BGR{ImageCore.N0f8}(0.6, 0.4, 0.2),
        )
            t_rgb = NF.ImageTensor(fill(px, 4, 5))
            @test t_rgb.layout === :HWC && size(t_rgb.data) == (4, 5, 3)
        end
        t_ga = NF.ImageTensor(fill(ImageCore.GrayA{ImageCore.N0f8}(0.5, 0.3), 4, 5))
        @test t_ga.layout === :HW && size(t_ga.data) == (4, 5)

        x_gs = ones(Float32, 6, 6, 2, 1)
        g_bad = Float32[NaN32 Inf32 -Inf32 1.0f30; 0.0f0 0.0f0 0.0f0 1.0f30]
        out_gs = fill(9.0f0, 2, 4)
        for mode in (:nearest, :bilinear, :bicubic)
            NF.grid_sample_2d!(out_gs, x_gs, g_bad, 1; mode = mode)
            @test all(iszero, out_gs)
        end

        @test fieldnames(NF._TinyRoMaEncoding) == (:b2_1, :feats)
    end
end
