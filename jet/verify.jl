using JET
using Test
using NeuralFeatures

const ST = NeuralFeatures.SafeTensors

function _write_jet_fixture(path::String)
    header = "{\"w\":{\"dtype\":\"F32\",\"shape\":[2,3],\"data_offsets\":[0,24]}}"
    hdr_bytes = Vector{UInt8}(codeunits(header))
    data = collect(reinterpret(UInt8, Float32[1, 2, 3, 4, 5, 6]))
    open(path, "w") do io
        write(io, htol(UInt64(length(hdr_bytes))))
        write(io, hdr_bytes)
        write(io, data)
    end
end

@noinline function _run_jet_safetensors(dir::String)
    fpath = joinpath(dir, "jet_fixture.safetensors")
    _write_jet_fixture(fpath)

    JET.@test_call target_modules=(NeuralFeatures,) ST.load_safetensors(fpath)
    sf = ST.load_safetensors(fpath)
    JET.@test_call target_modules=(NeuralFeatures,) ST.tensor_info(sf, "w")
    JET.@test_opt target_modules=(NeuralFeatures,) ST.tensor_info(sf, "w")
    JET.@test_call target_modules=(NeuralFeatures,) ST.read_tensor(sf, "w")
    JET.@test_call target_modules=(NeuralFeatures,) ST.view_tensor(sf, "w")
    return nothing
end

@testset "Independent JET Static Analysis" begin
    @testset "API & Workspace Type Stability / Optimization" begin
        ws = NeuralFeatures.CPUWorkspace(64)
        W = Float32[1 0; 0 1]
        X = Float32[2 3; 4 5]
        Y = zeros(Float32, 2, 2)
        gray = zeros(Float32, 16, 16)

        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.InferenceContext(NeuralFeatures.CPU(); precision = NeuralFeatures.FP32())
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.InferenceContext(NeuralFeatures.CPU(); precision = NeuralFeatures.FP32())

        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.ImageTensor(gray)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.ImageTensor(gray)

        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.checkpoint_info(:xfeat)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.checkpoint_info(:xfeat)

        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures._linear_project!(Y, W, X)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures._linear_project!(Y, W, X)

        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures._with_lease(w -> w.capacity, ws)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures._with_lease(w -> w.capacity, ws)

        al = NeuralFeatures.ALIKED()
        lg = NeuralFeatures.LightGlue(:aliked)
        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.FeaturePipeline(al, lg)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.FeaturePipeline(al, lg)
    end

    @testset "CPU Operators JET Analysis" begin
        x = rand(Float32, 16, 16, 3, 1)
        w = rand(Float32, 3, 3, 3, 4)
        b = rand(Float32, 4)
        out = Array{Float32,4}(undef, 16, 16, 4, 1)
        scratch = Vector{Float32}(undef, 4096)
        x1 = rand(Float32, 16, 16, 1, 1)
        out1 = Array{Float32,4}(undef, 16, 16, 1, 1)
        up = Array{Float32,4}(undef, 32, 32, 1, 1)
        grid = zeros(Float32, 2, 8)
        samp = Matrix{Float32}(undef, 4, 8)
        xs = Vector{Int32}(undef, 256)
        ys = Vector{Int32}(undef, 256)
        probs = Vector{Float32}(undef, 256)
        pool = Array{Float32,4}(undef, 16, 16, 1, 1)
        order = Vector{Int32}(undef, 256)
        scores = rand(Float32, 256)
        da = rand(Float32, 64, 32)
        db = rand(Float32, 64, 24)
        ia = Vector{Int32}(undef, 32)
        ib = Vector{Int32}(undef, 32)
        ms = Vector{Float32}(undef, 32)

        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.conv2d!(out, x, w, b, scratch; padding = (1, 1), relu = true)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.conv2d!(out, x, w, b, scratch; padding = (1, 1), relu = true)

        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.instancenorm2d!(out1, x1)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.instancenorm2d!(out1, x1)

        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.resize_bilinear!(up, x1)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.resize_bilinear!(up, x1)

        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.grid_sample_2d!(samp, out, grid, 1; mode = :bicubic)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.grid_sample_2d!(samp, out, grid, 1; mode = :bicubic)

        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.nms_5x5!(xs, ys, probs, x1, 1, pool)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.nms_5x5!(xs, ys, probs, x1, 1, pool)

        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.topk_desc!(order, scores, 16)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.topk_desc!(order, scores, 16)

        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.mnn_tiled!(ia, ib, ms, da, db, scratch)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.mnn_tiled!(ia, ib, ms, da, db, scratch)
    end

    @testset "XFeat CPU Inference JET Analysis" begin
        ckpt_path = joinpath(@__DIR__, "..", "test", "fixtures", "downloads", "xfeat.safetensors")
        if isfile(ckpt_path)
            xf = NeuralFeatures.prepare(NeuralFeatures.XFeat(); checkpoint_path = ckpt_path)
            xfs = NeuralFeatures.prepare(NeuralFeatures.XFeatStar(); checkpoint_path = ckpt_path)
            img = rand(Float32, 64, 64)
            it = NeuralFeatures.ImageTensor(img)
            ws = NeuralFeatures.workspace(xf; height = 64, width = 64, batch = 1)

            JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.extract!(ws, xf, it)
            JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.extract!(ws, xf, it)

            fa = NeuralFeatures.extract(xf, it)
            JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.match_features(NeuralFeatures.MutualNearestNeighbors(), fa, fa)
            JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.match_features(NeuralFeatures.MutualNearestNeighbors(), fa, fa)

            JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.match_images(xfs, it, it)
            JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.match_images(xfs, it, it)
        end
    end

    @testset "SafeTensors Reader JET Analysis" begin
        mktempdir() do dir
            try
                _run_jet_safetensors(dir)
            finally
                GC.gc()
            end
        end
    end
end
