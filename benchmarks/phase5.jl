using CUDA
using cuDNN
using LinearAlgebra
using NeuralFeatures
using Statistics

const NF = NeuralFeatures
const ST = NF.SafeTensors

function load_suite(path::String)
    sf = ST.load_safetensors(path)
    # Note: safetensors stores (H, W, 3) float32 -> in Julia column-major view it is (3, W, H), permutedims -> (H, W, 3)
    to_hwc(name) = permutedims(ST.read_tensor(sf, name)::Array{Float32,3}, (3, 2, 1))
    # Python row-major (3, 3) float64 stored in safetensors is transpose in Julia when reshaped; permutedims fixes to (3, 3)
    to_mat3(name) = permutedims(ST.read_tensor(sf, name)::Matrix{Float64}, (2, 1))
    to_vec3(name) = ST.read_tensor(sf, name)::Vector{Float64}

    h_pairs = [
        (
            img_a = to_hwc("h_$(lpad(i, 2, '0'))_img_a"),
            img_b = to_hwc("h_$(lpad(i, 2, '0'))_img_b"),
            H_gt = to_mat3("h_$(lpad(i, 2, '0'))_H"),
        ) for i in 1:12
    ]
    p_pairs = [
        (
            img_a = to_hwc("p_$(lpad(i, 2, '0'))_img_a"),
            img_b = to_hwc("p_$(lpad(i, 2, '0'))_img_b"),
            K_a = to_mat3("p_$(lpad(i, 2, '0'))_K_a"),
            K_b = to_mat3("p_$(lpad(i, 2, '0'))_K_b"),
            R_gt = to_mat3("p_$(lpad(i, 2, '0'))_R"),
            t_gt = to_vec3("p_$(lpad(i, 2, '0'))_t"),
        ) for i in 1:12
    ]
    g_query = to_hwc("g_query")
    gallery = [to_hwc("g_$(lpad(k, 2, '0'))") for k in 1:8]
    return h_pairs, p_pairs, g_query, gallery
end

@inline function prep_input(img_hwc::Array{Float32,3}, ::NF.CPU)
    return NF.ImageTensor(img_hwc, :HWC)
end

@inline function prep_input(img_hwc::Array{Float32,3}, ::NF.CUDABackend)
    w, h = size(img_hwc, 2), size(img_hwc, 1)
    whcb = Array{Float32,4}(undef, w, h, 3, 1)
    @inbounds for ch in 1:3, y in 1:h, x in 1:w
        whcb[x, y, ch, 1] = img_hwc[y, x, ch]
    end
    return NF.ImageTensor(CUDA.CuArray(whcb), :WHCB)
end

function extract_coords(res)::NF.CoordinateMatches
    if res isa NF.DenseWarp
        return NF.sample_matches(res; num_samples = 4096, threshold = 0.05f0)
    end
    return res
end

function eval_homography_pair(model, ws, in_a, in_b, H_gt, h::Int, w::Int, sync::Bool)
    t0 = time_ns()
    raw = ws === nothing ? NF.match_images(model, in_a, in_b) : NF.match_images!(ws, model, in_a, in_b)
    cm = extract_coords(raw)
    sync && CUDA.synchronize()
    dt_ms = (time_ns() - t0) * 1e-6
    hm = NF.to_host(cm)
    ver = NF.verify_matches(hm; model = :homography, threshold = 3.0, max_iters = 2000, lo_iters = 10)
    err = ver.num_inliers >= 4 ? NF.homography_corner_error(ver.matrix, H_gt, (h, w)) : Inf
    return dt_ms, err, ver.num_inliers
end

function eval_pose_pair(model, ws, in_a, in_b, K_a, K_b, R_gt, t_gt, sync::Bool)
    t0 = time_ns()
    raw = ws === nothing ? NF.match_images(model, in_a, in_b) : NF.match_images!(ws, model, in_a, in_b)
    cm = extract_coords(raw)
    sync && CUDA.synchronize()
    dt_ms = (time_ns() - t0) * 1e-6
    hm = NF.to_host(cm)
    ver = NF.verify_matches(hm; model = :fundamental, threshold = 2.0, max_iters = 2000, lo_iters = 10)
    err = if ver.num_inliers >= 8
        pose = NF.recover_pose(ver, hm, K_a, K_b)
        if pose.num_inliers > 0
            r_err, t_err = NF.pose_angular_error(pose.R, pose.t, R_gt, t_gt)
            max(r_err, t_err)
        else
            Inf
        end
    else
        Inf
    end
    return dt_ms, err, ver.num_inliers
end

function run_suite_model(label::String, model, ws, h_inputs, p_inputs, h_pairs, p_pairs, sync::Bool)
    # Warmup once cleanly
    warmup_raw = ws === nothing ? NF.match_images(model, h_inputs[1][1], h_inputs[1][2]) :
                                  NF.match_images!(ws, model, h_inputs[1][1], h_inputs[1][2])
    extract_coords(warmup_raw)
    sync && CUDA.synchronize()

    times = Float64[]
    h_errs = Float64[]
    p_errs = Float64[]

    for (idx, p) in enumerate(h_pairs)
        in_a, in_b = h_inputs[idx]
        dt, err, _ = eval_homography_pair(model, ws, in_a, in_b, p.H_gt, size(p.img_a, 1), size(p.img_a, 2), sync)
        push!(times, dt)
        push!(h_errs, err)
    end
    for (idx, p) in enumerate(p_pairs)
        in_a, in_b = p_inputs[idx]
        dt, err, _ = eval_pose_pair(model, ws, in_a, in_b, p.K_a, p.K_b, p.R_gt, p.t_gt, sync)
        push!(times, dt)
        push!(p_errs, err)
    end

    p50 = median(times)
    p95 = quantile(times, 0.95)
    ha = round.(NF.compute_auc(h_errs, (3.0, 5.0, 10.0)) .* 100.0; digits = 1)
    pa = round.(NF.compute_auc(p_errs, (5.0, 10.0, 20.0)) .* 100.0; digits = 1)
    vram_str = sync ? " vram=$(round((CUDA.total_memory() - CUDA.free_memory()) / 1024^2; digits=0))MiB" : ""
    println("  $(rpad(label, 38)) p50=$(lpad(round(p50; digits=2), 7))ms p95=$(lpad(round(p95; digits=2), 7))ms H-AUC@3/5/10=$(ha) Pose-AUC@5/10/20=$(pa)$(vram_str)")
    flush(stdout)
    return (p50 = p50, p95 = p95, h_auc = ha, pose_auc = pa)
end

function bench_gallery_cache(label::String, model, gq_in, gal_in, sync::Bool)
    keys = ["g_$i" for i in 1:length(gal_in)]
    # Warmup
    NF.match_images(model, gq_in, gal_in[1])
    NF.match_encoded(model, NF.encode_image(model, gq_in), NF.encode_image(model, gal_in[1]))
    if sync
        GC.gc(true)
        CUDA.reclaim()
        CUDA.synchronize()
    end

    # Uncached 1-to-8 baseline
    t0 = time_ns()
    for gi in gal_in
        NF.match_images(model, gq_in, gi)
    end
    sync && CUDA.synchronize()
    uncached_ms = (time_ns() - t0) * 1e-6

    if sync
        GC.gc(true)
        CUDA.reclaim()
    end

    # Cached 1-to-8 (cold populate: 1 query + 8 gallery encodings)
    cache = NF.FeatureCache(model)
    t1 = time_ns()
    res1 = NF.match_many(cache, :query, gq_in, keys, gal_in)
    res1 = nothing
    sync && CUDA.synchronize()
    cold_1to8_ms = (time_ns() - t1) * 1e-6

    # Warm gallery + cached query repeat
    t2 = time_ns()
    res2 = NF.match_many(cache, :query, gq_in, keys, gal_in)
    res2 = nothing
    sync && CUDA.synchronize()
    warm_1to8_ms = (time_ns() - t2) * 1e-6

    # New query matched against already-cached 8-image gallery
    t3 = time_ns()
    res3 = NF.match_many(cache, :query2, gq_in, keys, gal_in)
    res3 = nothing
    sync && CUDA.synchronize()
    new_query_cached_gal_ms = (time_ns() - t3) * 1e-6

    cache = nothing
    println(
        "  $(rpad(label, 28)) uncached=$(round(uncached_ms; digits=1))ms | " *
        "cold_encode=$(round(cold_1to8_ms; digits=1))ms ($(round(uncached_ms / cold_1to8_ms; digits=2))x) | " *
        "cached_gal+new_q=$(round(new_query_cached_gal_ms; digits=1))ms ($(round(uncached_ms / new_query_cached_gal_ms; digits=2))x) | " *
        "full_hit=$(round(warm_1to8_ms; digits=1))ms",
    )
    flush(stdout)
end

function main()
    suite_path = joinpath(@__DIR__, "..", "test", "fixtures", "downloads", "phase5_bench_suite.safetensors")
    isfile(suite_path) || error("Missing $suite_path; run benchmarks/generate_phase5_suite.py first")

    dl = joinpath(@__DIR__, "..", "test", "fixtures", "downloads")
    xf_ckpt = joinpath(dl, "xfeat.safetensors")
    al_ckpt = joinpath(dl, "aliked_n16.safetensors")
    lg_al_ckpt = joinpath(dl, "lightglue_aliked.safetensors")
    loftr_ckpt = joinpath(dl, "loftr_outdoor.safetensors")
    tiny_ckpt = joinpath(dl, "tiny_roma_v1_outdoor.safetensors")
    roma_ckpt = joinpath(dl, "roma_outdoor.safetensors")

    h_pairs, p_pairs, g_query, gallery = load_suite(suite_path)
    println("Julia ", VERSION, " | Threads=", Threads.nthreads(), " | BLAS=", LinearAlgebra.BLAS.get_num_threads(), " @ 640x480")

    # CPU inputs
    if !("--cuda-only" in ARGS)
        cpu = NF.CPU()
        ctx_cpu = NF.InferenceContext(cpu; precision = NF.FP32())
        h_cpu = [(prep_input(p.img_a, cpu), prep_input(p.img_b, cpu)) for p in h_pairs]
        p_cpu = [(prep_input(p.img_a, cpu), prep_input(p.img_b, cpu)) for p in p_pairs]
        gq_cpu = prep_input(g_query, cpu)
        gal_cpu = [prep_input(g, cpu) for g in gallery]

        println("\n=== CPU Suites (FP32) ===")
        xf_cpu = prepare(NF.FeaturePipeline(NF.XFeat(), NF.MutualNearestNeighbors()); context = ctx_cpu, checkpoint_path = (extractor = xf_ckpt,))
        run_suite_model("Julia CPU XFeat + MNN", xf_cpu, NF.workspace(xf_cpu; height=480, width=640), h_cpu, p_cpu, h_pairs, p_pairs, false)
        xfs_cpu = prepare(NF.XFeatStar(); context = ctx_cpu, checkpoint_path = xf_ckpt)
        run_suite_model("Julia CPU XFeat*", xfs_cpu, NF.workspace(xfs_cpu; height=480, width=640), h_cpu, p_cpu, h_pairs, p_pairs, false)
        al_lg_cpu = prepare(NF.FeaturePipeline(NF.ALIKED(), NF.LightGlue(:aliked)); context = ctx_cpu, checkpoint_path = (extractor = al_ckpt, matcher = lg_al_ckpt))
        run_suite_model("Julia CPU ALIKED+LightGlue", al_lg_cpu, NF.workspace(al_lg_cpu; height=480, width=640), h_cpu, p_cpu, h_pairs, p_pairs, false)
        loftr_cpu = prepare(NF.LoFTR(); context = ctx_cpu, checkpoint_path = loftr_ckpt)
        run_suite_model("Julia CPU LoFTR", loftr_cpu, NF.workspace(loftr_cpu; height=480, width=640), h_cpu, p_cpu, h_pairs, p_pairs, false)

        println("\n=== CPU 1-to-8 FeatureCache ===")
        bench_gallery_cache("CPU XFeat*", xfs_cpu, gq_cpu, gal_cpu, false)
        bench_gallery_cache("CPU ALIKED+LightGlue", al_lg_cpu, gq_cpu, gal_cpu, false)
        if "--full-cpu-cache" in ARGS
            bench_gallery_cache("CPU LoFTR", loftr_cpu, gq_cpu, gal_cpu, false)
        end
        xf_cpu = xfs_cpu = al_lg_cpu = loftr_cpu = nothing
        GC.gc(true)
    end

    if CUDA.functional()
        CUDA.allowscalar(false)
        println("\n=== CUDA Suites ($(CUDA.name(CUDA.device()))) ===")
        gpu = NF.CUDABackend(; device = 0)
        ctx_gpu = NF.InferenceContext(gpu; precision = NF.FP32())
        ctx_mp = NF.InferenceContext(gpu; precision = NF.MixedPrecision(NF.FP16(), NF.FP32()))

        h_gpu = [(prep_input(p.img_a, gpu), prep_input(p.img_b, gpu)) for p in h_pairs]
        p_gpu = [(prep_input(p.img_a, gpu), prep_input(p.img_b, gpu)) for p in p_pairs]
        gq_gpu = prep_input(g_query, gpu)
        gal_gpu = [prep_input(g, gpu) for g in gallery]

        # 1. XFeat + MNN CUDA (FP32) & XFeat* CUDA (FP32)
        xf_g = prepare(NF.FeaturePipeline(NF.XFeat(), NF.MutualNearestNeighbors()); context = ctx_gpu, checkpoint_path = (extractor = xf_ckpt,))
        run_suite_model("Julia CUDA XFeat + MNN (FP32)", xf_g, NF.workspace(xf_g; height=480, width=640), h_gpu, p_gpu, h_pairs, p_pairs, true)
        xf_g = nothing; GC.gc(true); CUDA.reclaim()

        xfs_g = prepare(NF.XFeatStar(); context = ctx_gpu, checkpoint_path = xf_ckpt)
        run_suite_model("Julia CUDA XFeat* (FP32)", xfs_g, NF.workspace(xfs_g; height=480, width=640), h_gpu, p_gpu, h_pairs, p_pairs, true)
        ms_g = prepare(xfs_g; scales=(1.0f0, 0.75f0, 1.25f0), flip_horizontal=false, max_matches=4096)
        run_suite_model("Julia CUDA MultiScale XFeat*", ms_g, nothing, h_gpu, p_gpu, h_pairs, p_pairs, true)
        bench_gallery_cache("CUDA XFeat*", xfs_g, gq_gpu, gal_gpu, true)
        xfs_g = ms_g = nothing; GC.gc(true); CUDA.reclaim()

        # 2. ALIKED + LightGlue CUDA (FP32) & AdaptivePipeline(XFeat*, ALIKED+LG)
        allg_g = prepare(NF.FeaturePipeline(NF.ALIKED(), NF.LightGlue(:aliked)); context = ctx_gpu, checkpoint_path = (extractor = al_ckpt, matcher = lg_al_ckpt))
        run_suite_model("Julia CUDA ALIKED+LightGlue (FP32)", allg_g, NF.workspace(allg_g; height=480, width=640), h_gpu, p_gpu, h_pairs, p_pairs, true)
        xfs_g2 = prepare(NF.XFeatStar(); context = ctx_gpu, checkpoint_path = xf_ckpt)
        adap_allg = prepare(xfs_g2, allg_g; min_inliers=120, min_coverage=0.35f0, geometry=:fundamental)
        run_suite_model("Julia CUDA Adaptive(XF*->AL+LG)", adap_allg, NF.workspace(adap_allg; height=480, width=640), h_gpu, p_gpu, h_pairs, p_pairs, true)
        bench_gallery_cache("CUDA ALIKED+LightGlue", allg_g, gq_gpu, gal_gpu, true)
        allg_g = adap_allg = xfs_g2 = nothing; GC.gc(true); CUDA.reclaim()

        # 3. LoFTR CUDA (FP32)
        loftr_g = prepare(NF.LoFTR(); context = ctx_gpu, checkpoint_path = loftr_ckpt)
        run_suite_model("Julia CUDA LoFTR (FP32)", loftr_g, NF.workspace(loftr_g; height=480, width=640), h_gpu, p_gpu, h_pairs, p_pairs, true)
        bench_gallery_cache("CUDA LoFTR", loftr_g, gq_gpu, gal_gpu, true)
        loftr_g = nothing; GC.gc(true); CUDA.reclaim()

        # 4. TinyRoMa CUDA (FP32)
        tiny_g = prepare(NF.TinyRoMa(); context = ctx_gpu, checkpoint_path = tiny_ckpt)
        run_suite_model("Julia CUDA TinyRoMa (FP32)", tiny_g, NF.workspace(tiny_g; height=480, width=640), h_gpu, p_gpu, h_pairs, p_pairs, true)
        bench_gallery_cache("CUDA TinyRoMa", tiny_g, gq_gpu, gal_gpu, true)
        tiny_g = nothing; GC.gc(true); CUDA.reclaim()

        # 5. Full RoMa CUDA (MixedPrecision) & AdaptivePipeline(XFeat* -> RoMa)
        roma_g = prepare(NF.RoMa(; variant=:outdoor, coarse_size=(560, 560), upsample_size=(864, 864), upsample=true); context = ctx_mp, checkpoint_path = roma_ckpt)
        run_suite_model("Julia CUDA RoMa 560->864 (MP)", roma_g, NF.workspace(roma_g; height=480, width=640), h_gpu, p_gpu, h_pairs, p_pairs, true)
        xfs_mp = prepare(NF.XFeatStar(); context = ctx_mp, checkpoint_path = xf_ckpt)
        adap_roma = prepare(xfs_mp, roma_g; min_inliers=120, min_coverage=0.35f0, geometry=:fundamental, dense_samples=4096, dense_threshold=0.05f0)
        run_suite_model("Julia CUDA Adaptive(XF*->RoMa MP)", adap_roma, NF.workspace(adap_roma; height=480, width=640), h_gpu, p_gpu, h_pairs, p_pairs, true)
        xfs_mp = adap_roma = nothing; GC.gc(true); CUDA.reclaim()
        bench_gallery_cache("CUDA RoMa MP", roma_g, gq_gpu, gal_gpu, true)
        roma_g = nothing; GC.gc(true); CUDA.reclaim()
    end
end

main()
