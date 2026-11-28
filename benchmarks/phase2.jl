using CUDA
using cuDNN
using LinearAlgebra
using NeuralFeatures
using Random
using Statistics

const NF = NeuralFeatures

function bench_extractor(spec, ckpt_path::String, img::NF.ImageTensor, backend::NF.AbstractBackend, prec::NF.AbstractPrecision;
                         warmup::Int = 3, iters::Int = 10)
    ctx = NF.InferenceContext(backend; precision = prec)
    model = prepare(spec; context = ctx, checkpoint_path = ckpt_path)
    h, w = size(img.data, 2), size(img.data, 1)
    ws = NF.workspace(model; height = h, width = w, batch = 1)
    sync = backend isa NF.CUDABackend
    for _ in 1:warmup
        NF.extract!(ws, model, img)
    end
    sync && CUDA.synchronize()
    times = Vector{Float64}(undef, iters)
    n_kpts = 0
    for i in 1:iters
        t0 = time_ns()
        res = NF.extract!(ws, model, img)
        sync && CUDA.synchronize()
        times[i] = (time_ns() - t0) * 1e-6
        n_kpts = size(res.keypoints, 2)
    end
    return (p50_ms = median(times), p95_ms = quantile(times, 0.95), n_kpts = n_kpts)
end

function bench_pipeline(ext_spec, mat_spec, ext_ckpt::String, mat_ckpt::String,
                        img_a::NF.ImageTensor, img_b::NF.ImageTensor,
                        backend::NF.AbstractBackend, prec::NF.AbstractPrecision;
                        warmup::Int = 2, iters::Int = 6)
    ctx = NF.InferenceContext(backend; precision = prec)
    pipe = prepare(NF.FeaturePipeline(ext_spec, mat_spec); context = ctx, checkpoint_path = (extractor = ext_ckpt, matcher = mat_ckpt))
    h, w = size(img_a.data, 2), size(img_a.data, 1)
    ws = NF.workspace(pipe; height = h, width = w, batch = 1, max_keypoints_a = 4096, max_keypoints_b = 4096)
    sync = backend isa NF.CUDABackend
    for _ in 1:warmup
        NF.match_images!(ws, pipe, img_a, img_b)
    end
    sync && CUDA.synchronize()
    times = Vector{Float64}(undef, iters)
    n_matches = 0
    for i in 1:iters
        t0 = time_ns()
        res = NF.match_images!(ws, pipe, img_a, img_b)
        sync && CUDA.synchronize()
        times[i] = (time_ns() - t0) * 1e-6
        n_matches = size(res.keypoints_a, 2)
    end
    return (p50_ms = median(times), p95_ms = quantile(times, 0.95), n_matches = n_matches)
end

function main()
    CUDA.allowscalar(false)
    dl = joinpath(@__DIR__, "..", "test", "fixtures", "downloads")
    sp_ckpt = joinpath(dl, "superpoint.safetensors")
    al_ckpt = joinpath(dl, "aliked_n16.safetensors")
    lg_sp_ckpt = joinpath(dl, "lightglue_superpoint.safetensors")
    lg_al_ckpt = joinpath(dl, "lightglue_aliked.safetensors")

    w, h = 640, 480
    rng = Xoshiro(42)
    arr_a = rand(rng, Float32, w, h, 3, 1)
    arr_b = circshift(arr_a, (4, 0, 0, 0))
    img_a = NF.ImageTensor(arr_a, :WHCB)
    img_b = NF.ImageTensor(arr_b, :WHCB)
    img_a_gpu = NF.ImageTensor(CUDA.CuArray(arr_a), :WHCB)
    img_b_gpu = NF.ImageTensor(CUDA.CuArray(arr_b), :WHCB)

    sp_spec = NF.SuperPoint(; max_keypoints = 2048, keypoint_threshold = 0.005f0, nms_radius = 4)
    al_spec = NF.ALIKED(; variant = :n16, max_keypoints = 4096, detection_threshold = 0.2f0)
    lg_sp_spec = NF.LightGlue(:superpoint; depth_confidence = 0.95f0, width_confidence = 0.99f0, filter_threshold = 0.1f0)
    lg_al_spec = NF.LightGlue(:aliked; depth_confidence = 0.95f0, width_confidence = 0.99f0, filter_threshold = 0.1f0)

    println("Julia ", VERSION, " | Threads=", Threads.nthreads(), " | GPU=", CUDA.name(CUDA.device()), " @ $(w)×$(h)")
    mp = NF.MixedPrecision(NF.FP16(), NF.FP32())
    gpu = NF.CUDABackend(; device = 0)
    cpu = NF.CPU()
    fp32 = NF.FP32()

    for (label, fn) in (
        ("SuperPoint  CPU  FP32      ", () -> bench_extractor(sp_spec, sp_ckpt, img_a, cpu, fp32)),
        ("SuperPoint  CUDA FP32 (dev)", () -> bench_extractor(sp_spec, sp_ckpt, img_a_gpu, gpu, fp32)),
        ("SuperPoint  CUDA MP   (dev)", () -> bench_extractor(sp_spec, sp_ckpt, img_a_gpu, gpu, mp)),
        ("ALIKED-N16  CPU  FP32      ", () -> bench_extractor(al_spec, al_ckpt, img_a, cpu, fp32)),
        ("ALIKED-N16  CUDA FP32 (dev)", () -> bench_extractor(al_spec, al_ckpt, img_a_gpu, gpu, fp32)),
        ("ALIKED-N16  CUDA MP   (dev)", () -> bench_extractor(al_spec, al_ckpt, img_a_gpu, gpu, mp)),
    )
        r = fn()
        println("  $label: p50=$(round(r.p50_ms; digits=2))ms p95=$(round(r.p95_ms; digits=2))ms kpts=$(r.n_kpts)")
    end

    for (label, fn) in (
        ("SP+LG       CPU  FP32      ", () -> bench_pipeline(sp_spec, lg_sp_spec, sp_ckpt, lg_sp_ckpt, img_a, img_b, cpu, fp32)),
        ("SP+LG       CUDA FP32 (dev)", () -> bench_pipeline(sp_spec, lg_sp_spec, sp_ckpt, lg_sp_ckpt, img_a_gpu, img_b_gpu, gpu, fp32)),
        ("SP+LG       CUDA MP   (dev)", () -> bench_pipeline(sp_spec, lg_sp_spec, sp_ckpt, lg_sp_ckpt, img_a_gpu, img_b_gpu, gpu, mp)),
        ("ALIKED+LG   CPU  FP32      ", () -> bench_pipeline(al_spec, lg_al_spec, al_ckpt, lg_al_ckpt, img_a, img_b, cpu, fp32)),
        ("ALIKED+LG   CUDA FP32 (dev)", () -> bench_pipeline(al_spec, lg_al_spec, al_ckpt, lg_al_ckpt, img_a_gpu, img_b_gpu, gpu, fp32)),
        ("ALIKED+LG   CUDA MP   (dev)", () -> bench_pipeline(al_spec, lg_al_spec, al_ckpt, lg_al_ckpt, img_a_gpu, img_b_gpu, gpu, mp)),
    )
        r = fn()
        println("  $label: p50=$(round(r.p50_ms; digits=2))ms p95=$(round(r.p95_ms; digits=2))ms matches=$(r.n_matches)")
    end
end

main()
