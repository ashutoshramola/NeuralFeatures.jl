using JET
using Test
using NeuralFeatures

const ST = NeuralFeatures.SafeTensors

include(joinpath(@__DIR__, "..", "test", "test_helpers.jl"))

const _JET_ARTIFACT_MODE = lowercase(get(ENV, "NEURALFEATURES_ARTIFACT_TESTS", ""))
if !(_JET_ARTIFACT_MODE in ("", "light", "full"))
    throw(ArgumentError("Unsupported NEURALFEATURES_ARTIFACT_TESTS=$(_JET_ARTIFACT_MODE) (expected empty, \"light\", or \"full\")"))
end

function _jet_checkpoint(id::Symbol, filename::AbstractString; tier::Symbol = :full)
    local_path = joinpath(@__DIR__, "..", "test", "fixtures", "downloads", filename)
    isfile(local_path) && return local_path
    use_artifact = _JET_ARTIFACT_MODE == "full" || (_JET_ARTIFACT_MODE == "light" && tier === :light)
    use_artifact || return nothing
    spec = NeuralFeatures.checkpoint_info(id)
    spec.artifact_name === nothing && return nothing
    return NeuralFeatures.resolve_checkpoint(spec)
end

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

        img_f32 = zeros(Float32, 32, 32)
        it_hwc = NeuralFeatures.ImageTensor(zeros(Float32, 32, 32, 3), :HWC)
        it_whcb = NeuralFeatures.ImageTensor(zeros(Float32, 32, 32, 3, 1), :WHCB)
        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures._to_whcb_f32(img_f32)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures._to_whcb_f32(img_f32)
        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures._to_whcb_f32(it_hwc)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures._to_whcb_f32(it_hwc)
        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures._to_whcb_f32(it_whcb)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures._to_whcb_f32(it_whcb)

        host_view = NeuralFeatures.ImageTensor(view(zeros(Float32, 8, 8, 3, 2), :, :, :, 1:1), :WHCB)
        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures._cuda_img_input(host_view)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures._cuda_img_input(host_view)

        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures._geometry_iteration_limit(2000, 8, 9, 8, 0.995)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures._geometry_iteration_limit(2000, 8, 9, 8, 0.995)

        fa_al = NeuralFeatures.Features(NeuralFeatures.ALIKEDDescriptor(), zeros(Float32, 2, 4), ones(Float32, 4), zeros(Float32, 128, 4), (32, 32))
        fb_al = NeuralFeatures.Features(NeuralFeatures.ALIKEDDescriptor(), zeros(Float32, 2, 4), ones(Float32, 4), zeros(Float32, 128, 4), (32, 32))
        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.match_features(NeuralFeatures.MutualNearestNeighbors(), fa_al, fb_al)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.match_features(NeuralFeatures.MutualNearestNeighbors(), fa_al, fb_al)

        fa_sp = NeuralFeatures.Features(NeuralFeatures.SuperPointDescriptor(), zeros(Float32, 2, 4), ones(Float32, 4), zeros(Float32, 256, 4), (32, 32))
        fb_sp = NeuralFeatures.Features(NeuralFeatures.SuperPointDescriptor(), zeros(Float32, 2, 4), ones(Float32, 4), zeros(Float32, 256, 4), (32, 32))
        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.match_features(NeuralFeatures.MutualNearestNeighbors(), fa_sp, fb_sp)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.match_features(NeuralFeatures.MutualNearestNeighbors(), fa_sp, fb_sp)

        buf1 = Array{Float32,4}(undef, 32, 32, 1, 1)
        buf3 = Array{Float32,4}(undef, 32, 32, 3, 1)
        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures._to_whcb_f32!(buf1, buf3, img_f32)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures._to_whcb_f32!(buf1, buf3, img_f32)
        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures._to_whcb_f32!(buf1, buf3, it_hwc)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures._to_whcb_f32!(buf1, buf3, it_hwc)
        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures._xfeat_multiscale_budgets(4096)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures._xfeat_multiscale_budgets(4096)
        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures._check_xfeatstar_workspace(NeuralFeatures.XFeatStar(), 64, 80, 1)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures._check_xfeatstar_workspace(NeuralFeatures.XFeatStar(), 64, 80, 1)
        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.to_host(fa_al)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.to_host(fa_al)
        sm_al = NeuralFeatures.SparseMatches(Int32[1, 2], Int32[2, 1], Float32[0.9f0, 0.8f0])
        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures._gather_pipeline_coordinates_cpu(fa_al, fb_al, sm_al)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures._gather_pipeline_coordinates_cpu(fa_al, fb_al, sm_al)
        jet_team = NeuralFeatures._CPUStaticRows((lo, hi) -> nothing, ())
        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures._cpu_reset_rows!(jet_team)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures._cpu_reset_rows!(jet_team)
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

        t_x = rand(Float32, 6, 8)
        t_out = similar(t_x)
        t_g = ones(Float32, 6)
        t_b = zeros(Float32, 6)
        t_ct = ones(Float32, 1, 8)
        t_st = zeros(Float32, 1, 8)
        t_sdpa = zeros(Float32, 8, 2)
        t_sim = rand(Float32, 4, 3)
        t_assign = zeros(Float32, 5, 4)
        t_za = zeros(Float32, 4)
        t_zb = zeros(Float32, 3)
        t_ra = zeros(Float32, 4)
        t_rb = zeros(Float32, 3)

        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.layernorm!(t_out, t_x, t_g, t_b)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.layernorm!(t_out, t_x, t_g, t_b)
        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.gelu!(t_out, t_x)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.gelu!(t_out, t_x)
        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.rotary_embed_2d!(t_out, t_ct, t_st; head_dim = 2, num_heads = 3)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.rotary_embed_2d!(t_out, t_ct, t_st; head_dim = 2, num_heads = 3)
        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.sdpa!(t_out, t_x, t_x, t_x, t_sdpa; num_heads = 3)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.sdpa!(t_out, t_x, t_x, t_x, t_sdpa; num_heads = 3)
        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.lightglue_log_assignment!(t_assign, t_sim, t_za, t_zb, t_ra, t_rb)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.lightglue_log_assignment!(t_assign, t_sim, t_za, t_zb, t_ra, t_rb)
    end

    @testset "XFeat CPU Inference JET Analysis" begin
        ckpt_path = _jet_checkpoint(:xfeat, "xfeat.safetensors"; tier = :light)
        if ckpt_path !== nothing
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

            JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.workspace(xfs; height = 64, width = 80)
            JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.workspace(xfs; height = 64, width = 80)
            xfs_ws = NeuralFeatures.workspace(xfs; height = 64, width = 64)
            JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.match_images!(xfs_ws, xfs, it, it)
            JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.match_images!(xfs_ws, xfs, it, it)
        else
            _record_skip!("JET XFeat CPU inference", "xfeat checkpoint unavailable")
        end
    end

    @testset "SuperPoint & LightGlue CPU JET Analysis" begin
        sp_ckpt = _jet_checkpoint(:superpoint, "superpoint.safetensors"; tier = :full)
        lg_ckpt = _jet_checkpoint(:lightglue_superpoint, "lightglue_superpoint.safetensors"; tier = :full)
        img = rand(Float32, 64, 64)
        it = NeuralFeatures.ImageTensor(img)
        if lg_ckpt !== nothing
            lg = NeuralFeatures.prepare(NeuralFeatures.LightGlue(:superpoint); checkpoint_path = lg_ckpt)
            fa = NeuralFeatures.Features(NeuralFeatures.SuperPointDescriptor(), rand(Float32, 2, 12) .+ 1.0f0, rand(Float32, 12), rand(Float32, 256, 12), (64, 64))
            ws_lg = NeuralFeatures.workspace(lg; max_keypoints_a = 12, max_keypoints_b = 12)
            out_lg = NeuralFeatures.SparseMatches(zeros(Int32, 12), zeros(Int32, 12), zeros(Float32, 12))

            JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.match_features!(out_lg, ws_lg, lg, fa, fa)
            JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.match_features!(out_lg, ws_lg, lg, fa, fa)

            if sp_ckpt !== nothing
                sp = NeuralFeatures.prepare(NeuralFeatures.SuperPoint(); checkpoint_path = sp_ckpt)
                pipe = NeuralFeatures.prepare(sp, lg)
                ws_sp = NeuralFeatures.workspace(sp; height = 64, width = 64, batch = 1)

                JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.extract!(ws_sp, sp, it)
                JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.extract!(ws_sp, sp, it)

                JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.match_images(pipe, it, it)
                JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.match_images(pipe, it, it)
            else
                _record_skip!("JET SuperPoint CPU inference", "manual superpoint checkpoint missing")
            end
        else
            _record_skip!("JET SuperPoint & LightGlue CPU inference", "superpoint/lightglue_superpoint checkpoints unavailable")
        end
    end

    @testset "Deformable Conv & ALIKED CPU JET Analysis" begin
        x_d = rand(Float32, 8, 8, 4, 1)
        off_d = randn(Float32, 8, 8, 18, 1) .* 0.3f0
        w_d = randn(Float32, 3, 3, 4, 4) .* 0.1f0
        b_d = zeros(Float32, 4)
        out_d = similar(x_d)
        sc_d = Vector{Float32}(undef, 9 * 4 * 64)
        pad_out = Array{Float32,4}(undef, 12, 12, 4, 1)

        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.selu!(out_d, x_d)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.selu!(out_d, x_d)
        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.replicate_pad2d!(pad_out, x_d, 2, 2, 2, 2)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.replicate_pad2d!(pad_out, x_d, 2, 2, 2, 2)
        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.unpad2d!(out_d, pad_out, 2, 2)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.unpad2d!(out_d, pad_out, 2, 2)
        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.deform_conv2d!(out_d, x_d, off_d, w_d, b_d, sc_d)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.deform_conv2d!(out_d, x_d, off_d, w_d, b_d, sc_d)

        al_ckpt = _jet_checkpoint(:aliked_n16, "aliked_n16.safetensors"; tier = :light)
        lg_ckpt = _jet_checkpoint(:lightglue_aliked, "lightglue_aliked.safetensors"; tier = :light)
        if al_ckpt !== nothing && lg_ckpt !== nothing
            al = NeuralFeatures.prepare(NeuralFeatures.ALIKED(); checkpoint_path = al_ckpt)
            lg = NeuralFeatures.prepare(NeuralFeatures.LightGlue(:aliked); checkpoint_path = lg_ckpt)
            pipe = NeuralFeatures.prepare(al, lg)
            img = rand(Float32, 64, 64, 3)
            it = NeuralFeatures.ImageTensor(img, :HWC)
            ws_al = NeuralFeatures.workspace(al; height = 64, width = 64, batch = 1)

            JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.extract!(ws_al, al, it)
            JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.extract!(ws_al, al, it)
            JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.match_images(pipe, it, it)
            JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.match_images(pipe, it, it)
        else
            _record_skip!("JET ALIKED & LightGlue CPU inference", "aliked_n16/lightglue_aliked checkpoints unavailable")
        end
    end

    @testset "LoFTR CPU Operators & Matcher JET Analysis" begin
        f4 = rand(Float32, 4, 4, 8, 1)
        packed = Matrix{Float32}(undef, 8, 16)
        q = rand(Float32, 8, 16)
        k = rand(Float32, 8, 16)
        v = rand(Float32, 8, 16)
        out = similar(q)
        kv = Array{Float32,3}(undef, 2, 2, 4)
        ksum = Matrix{Float32}(undef, 2, 4)
        z = Matrix{Float32}(undef, 4, 16)

        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.loftr_pack_posenc2d!(packed, f4)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.loftr_pack_posenc2d!(packed, f4)
        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.loftr_elu_plus_one!(out, q)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.loftr_elu_plus_one!(out, q)
        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.loftr_linear_attention!(out, q, k, v, kv, ksum, z; num_heads = 4)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.loftr_linear_attention!(out, q, k, v, kv, ksum, z; num_heads = 4)

        loftr_ckpt = _jet_checkpoint(:loftr_outdoor, "loftr_outdoor.safetensors"; tier = :full)
        if loftr_ckpt !== nothing
            loftr = NeuralFeatures.prepare(NeuralFeatures.LoFTR(); checkpoint_path = loftr_ckpt)
            img = rand(Float32, 64, 64)
            it = NeuralFeatures.ImageTensor(img)
            ws_loftr = NeuralFeatures.workspace(loftr; height = 64, width = 64, batch = 1)

            JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.match_images!(ws_loftr, loftr, it, it)
            JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.match_images!(ws_loftr, loftr, it, it)
        else
            _record_skip!("JET LoFTR CPU inference", "loftr_outdoor checkpoint unavailable")
        end
    end

    @testset "TinyRoMa & DenseWarp CPU JET Analysis" begin
        dw = NeuralFeatures.DenseWarp(ones(Float32, 2, 16, 16), fill(0.5f0, 16, 16), (32, 32), (32, 32))
        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.sample_matches(dw; num_samples = 64, threshold = 0.1f0)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.sample_matches(dw; num_samples = 64, threshold = 0.1f0)

        fa = rand(Float32, 8, 8, 4, 1)
        fb = rand(Float32, 8, 8, 4, 1)
        w_out = Array{Float32,4}(undef, 8, 8, 2, 1)
        cbuf = Matrix{Float32}(undef, 64, 64)
        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.tiny_roma_corr_pos_embed!(w_out, fa, fb, cbuf; exact_softmax = false)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.tiny_roma_corr_pos_embed!(w_out, fa, fb, cbuf; exact_softmax = false)

        tr_ckpt = _jet_checkpoint(:tiny_roma, "tiny_roma_v1_outdoor.safetensors"; tier = :full)
        if tr_ckpt !== nothing
            tr = NeuralFeatures.prepare(NeuralFeatures.TinyRoMa(); checkpoint_path = tr_ckpt)
            img = rand(Float32, 64, 64, 3)
            it = NeuralFeatures.ImageTensor(img, :HWC)
            ws_tr = NeuralFeatures.workspace(tr; height = 64, width = 64, batch = 1)

            JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.match_images!(ws_tr, tr, it, it)
            JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.match_images!(ws_tr, tr, it, it)
        else
            _record_skip!("JET TinyRoMa CPU inference", "tiny_roma checkpoint unavailable")
        end
    end

    @testset "Full RoMa CPU Operators & Matcher JET Analysis" begin
        x = rand(Float32, 8, 8, 4, 1)
        up = Array{Float32,4}(undef, 12, 12, 4, 1)
        dw_w = randn(Float32, 5, 5, 1, 4) .* 0.1f0
        dw_b = zeros(Float32, 4)
        dw_out = similar(x)
        f1 = randn(Float32, 4, 4, 8, 1)
        f2 = randn(Float32, 4, 4, 8, 1)
        gp_out = Array{Float32,4}(undef, 4, 4, 6, 1)
        pos_w = randn(Float32, 6, 2) .* 0.1f0
        pos_b = zeros(Float32, 6)
        kyy = Matrix{Float32}(undef, 16, 16)
        kxy = Matrix{Float32}(undef, 16, 16)
        rhs = Matrix{Float32}(undef, 16, 6)
        n1 = Vector{Float32}(undef, 16)
        n2 = Vector{Float32}(undef, 16)
        logits = randn(Float32, 4097, 16)
        flow = zeros(Float32, 4, 4, 2, 1)
        cert = zeros(Float32, 4, 4, 1, 1)
        corr = Array{Float32,4}(undef, 4, 4, 25, 1)
        pack = Array{Float32,4}(undef, 4, 4, 45, 1)
        disp_w = randn(Float32, 4, 2)
        disp_b = zeros(Float32, 4)
        delta = randn(Float32, 4, 4, 3, 1)
        warp = Array{Float32,3}(undef, 2, 4, 4)
        conf = Matrix{Float32}(undef, 4, 4)

        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.resize_bicubic!(up, x)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.resize_bicubic!(up, x)
        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.depthwise_conv2d!(dw_out, x, dw_w, dw_b; padding = (2, 2), relu = true)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.depthwise_conv2d!(dw_out, x, dw_w, dw_b; padding = (2, 2), relu = true)
        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.roma_gp_posterior!(gp_out, f1, f2, pos_w, pos_b, kyy, kxy, rhs, n1, n2)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.roma_gp_posterior!(gp_out, f1, f2, pos_w, pos_b, kyy, kxy, rhs, n1, n2)
        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.roma_cls_to_flow_refine!(flow, cert, logits; res = 64)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.roma_cls_to_flow_refine!(flow, cert, logits; res = 64)
        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.roma_local_correlation!(corr, f1, f2, flow, 2)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.roma_local_correlation!(corr, f1, f2, flow, 2)
        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.roma_conv_refiner_pack!(pack, f1, f2, flow, disp_w, disp_b, 1.0f0; local_corr_radius = 2)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.roma_conv_refiner_pack!(pack, f1, f2, flow, disp_w, disp_b, 1.0f0; local_corr_radius = 2)
        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.roma_update_flow_cert!(flow, cert, delta, 16, 64, 64)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.roma_update_flow_cert!(flow, cert, delta, 16, 64, 64)
        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.roma_finalize_dense_warp!(warp, conf, flow, cert, cert, 64, 64; attenuate_cert = true)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.roma_finalize_dense_warp!(warp, conf, flow, cert, cert, 64, 64; attenuate_cert = true)

        roma_ckpt = _jet_checkpoint(:roma_outdoor, "roma_outdoor.safetensors"; tier = :full)
        if roma_ckpt !== nothing
            roma = NeuralFeatures.prepare(
                NeuralFeatures.RoMa(; variant = :outdoor, coarse_size = (56, 56), upsample_size = (64, 64), upsample = false);
                checkpoint_path = roma_ckpt,
            )
            img = rand(Float32, 56, 56, 3)
            it = NeuralFeatures.ImageTensor(img, :HWC)
            ws_roma = NeuralFeatures.workspace(roma; height = 56, width = 56, batch = 1)

            JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.match_images!(ws_roma, roma, it, it)
            JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.match_images!(ws_roma, roma, it, it)
            roma = nothing
            ws_roma = nothing
            GC.gc()
        else
            _record_skip!("JET RoMa CPU inference", "roma_outdoor checkpoint unavailable")
        end
    end

    @testset "Geometry and AdaptivePipeline JET Analysis" begin
        a = Float32[1 9 3 12 5 10 2 7; 2 1 5 6 9 10 8 4]
        b = a .+ Float32[2, 3]
        cm = NeuralFeatures.CoordinateMatches(a, b, ones(Float32, size(a, 2)))
        ver = NeuralFeatures.verify_matches(cm; model=:homography)
        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.spatial_coverage(a, (16, 20))
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.spatial_coverage(a, (16, 20))
        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.spatial_coverage(a, ver.inliers, (16, 20))
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.spatial_coverage(a, ver.inliers, (16, 20))
        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.estimate_homography(a, b)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.estimate_homography(a, b)
        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.estimate_fundamental(a, b)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.estimate_fundamental(a, b)
        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.verify_matches(cm; model=:homography, image_size_a=(16, 20))
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.verify_matches(cm; model=:homography, image_size_a=(16, 20))
        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.filter_inliers(cm, ver)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.filter_inliers(cm, ver)

        fast, fallback = NeuralFeatures.XFeatStar(), NeuralFeatures.TinyRoMa()
        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.AdaptivePipeline(fast, fallback; geometry=:homography)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.AdaptivePipeline(fast, fallback; geometry=:homography)
        fast_ckpt = _jet_checkpoint(:xfeat, "xfeat.safetensors"; tier = :light)
        fallback_ckpt = _jet_checkpoint(:tiny_roma, "tiny_roma_v1_outdoor.safetensors"; tier = :full)
        if fast_ckpt !== nothing && fallback_ckpt !== nothing
            paths = (fast = fast_ckpt, fallback = fallback_ckpt)
            spec = NeuralFeatures.AdaptivePipeline(fast, fallback; geometry=:homography)
            cascade = NeuralFeatures.prepare(spec; checkpoint_path=paths)
            img = rand(Float32, 64, 80)
            ws = NeuralFeatures.workspace(cascade; height=64, width=80)
            JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.match_images(cascade, img, img)
            JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.match_images(cascade, img, img)
            JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.match_images!(ws, cascade, img, img)
            JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.match_images!(ws, cascade, img, img)
        else
            _record_skip!("JET AdaptivePipeline CPU inference", "xfeat/tiny_roma checkpoints unavailable")
        end
    end

    @testset "Phase 5 pose, multi-scale and encoding JET analysis" begin
        a = Float64[1 9 3 12 5 10 2 7; 2 1 5 6 9 10 8 4]
        b = a .+ [1.0, 0.0]
        k = Matrix{Float64}(NeuralFeatures.LinearAlgebra.I, 3, 3)
        f = [0.0 0 0; 0 0 -1; 0 1 0]
        t = [1.0, 0.0, 0.0]
        cm = NeuralFeatures.CoordinateMatches(Float32.(a), Float32.(b), ones(Float32, size(a, 2)))
        ver = NeuralFeatures.GeometricVerification(:fundamental, f, fill(true, 8), 8, 1f0, 0f0)
        err = [1.0, 4.0, Inf]
        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.estimate_essential(a, b, k, k; lo_iters=3)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.estimate_essential(a, b, k, k; lo_iters=3)
        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.recover_pose(f, a, b, k, k; mask=ver.inliers)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.recover_pose(f, a, b, k, k; mask=ver.inliers)
        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.recover_pose(ver, cm, k, k)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.recover_pose(ver, cm, k, k)
        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.homography_corner_error(k, k, (32, 48))
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.homography_corner_error(k, k, (32, 48))
        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.pose_angular_error(k, t, k, t)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.pose_angular_error(k, t, k, t)
        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.compute_auc(err, (5, 10, 20))
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.compute_auc(err, (5, 10, 20))

        spec = NeuralFeatures.XFeatStar(; top_k=256)
        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.MultiScaleMatcher(spec; scales=(1.0, 0.75), flip_horizontal=true)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.MultiScaleMatcher(spec; scales=(1.0, 0.75), flip_horizontal=true)
        ckpt = _jet_checkpoint(:xfeat, "xfeat.safetensors"; tier = :light)
        if ckpt !== nothing
            prepared = NeuralFeatures.prepare(spec; checkpoint_path=ckpt)
            img = rand(Float32, 64, 80)
            stack = NeuralFeatures.prepare(prepared; scales=(1f0, 0.75f0))
            ws = NeuralFeatures.workspace(stack; height=64, width=80)
            cache = NeuralFeatures.FeatureCache(prepared; max_entries=2)
            enc = NeuralFeatures.encode_image(prepared, img)
            JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.match_images(stack, img, img)
            JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.match_images(stack, img, img)
            JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.match_images!(ws, stack, img, img)
            JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.match_images!(ws, stack, img, img)
            JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.FeatureCache(prepared; max_entries=2)
            JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.FeatureCache(prepared; max_entries=2)
            JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.encode_image(prepared, img)
            JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.encode_image(prepared, img)
            JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.encode_image(cache, :query, img)
            JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.encode_image(cache, :query, img)
            JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.match_encoded(prepared, enc, enc)
            JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.match_encoded(prepared, enc, enc)
        else
            _record_skip!("JET Phase 5 CPU inference", "xfeat checkpoint unavailable")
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

_report_skipped_suites()
