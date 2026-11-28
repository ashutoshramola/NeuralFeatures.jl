using CUDA
using cuDNN
using LinearAlgebra
using NeuralFeatures
using Random
using Statistics

const NF = NeuralFeatures

function bench_cpu_sparse(ckpt_path::String, img::NF.ImageTensor; warmup::Int = 3, iters::Int = 15)
    ctx = NF.InferenceContext(NF.CPU(); precision = NF.FP32())
    xf = prepare(NF.XFeat(; top_k = 4096); context = ctx, checkpoint_path = ckpt_path)
    h, w = size(img.data, 2), size(img.data, 1)
    ws = NF.workspace(xf; height = h, width = w, batch = 1)
    for _ in 1:warmup
        NF.extract!(ws, xf, img)
    end
    times = Vector{Float64}(undef, iters)
    allocs = Vector{Int}(undef, iters)
    n_kpts = 0
    for i in 1:iters
        allocs[i] = @allocated begin
            t0 = time_ns()
            res = NF.extract!(ws, xf, img)
            times[i] = (time_ns() - t0) * 1e-6
            n_kpts = size(res.keypoints, 2)
        end
    end
    return (
        p50_ms = median(times),
        p95_ms = quantile(times, 0.95),
        min_bytes = minimum(allocs),
        median_bytes = round(Int, median(allocs)),
        n_kpts = n_kpts,
    )
end

function bench_cuda_sparse(
    ckpt_path::String,
    img::NF.ImageTensor,
    precision::NF.AbstractPrecision;
    warmup::Int = 5,
    iters::Int = 30,
)
    CUDA.allowscalar(false)
    ctx = NF.InferenceContext(NF.CUDABackend(; device = 0); precision = precision)
    xf = prepare(NF.XFeat(; top_k = 4096); context = ctx, checkpoint_path = ckpt_path)
    h, w = size(img.data, 2), size(img.data, 1)
    ws = NF.workspace(xf; height = h, width = w, batch = 1)
    for _ in 1:warmup
        NF.extract!(ws, xf, img)
    end
    CUDA.synchronize()
    times = Vector{Float64}(undef, iters)
    n_kpts = 0
    for i in 1:iters
        t0 = time_ns()
        res = NF.extract!(ws, xf, img)
        CUDA.synchronize()
        times[i] = (time_ns() - t0) * 1e-6
        n_kpts = size(res.keypoints, 2)
    end
    return (
        p50_ms = median(times),
        p95_ms = quantile(times, 0.95),
        n_kpts = n_kpts,
    )
end

function bench_star(
    ckpt_path::String,
    img_a::NF.ImageTensor,
    img_b::NF.ImageTensor,
    backend::NF.AbstractBackend,
    precision::NF.AbstractPrecision;
    warmup::Int = 2,
    iters::Int = 10,
)
    ctx = NF.InferenceContext(backend; precision = precision)
    xfs = prepare(NF.XFeatStar(; top_k = 4096); context = ctx, checkpoint_path = ckpt_path)
    sync = backend isa NF.CUDABackend
    for _ in 1:warmup
        NF.match_images(xfs, img_a, img_b)
    end
    sync && CUDA.synchronize()
    times = Vector{Float64}(undef, iters)
    n_matches = 0
    for i in 1:iters
        t0 = time_ns()
        res = NF.match_images(xfs, img_a, img_b)
        sync && CUDA.synchronize()
        times[i] = (time_ns() - t0) * 1e-6
        n_matches = size(res.keypoints_a, 2)
    end
    return (
        p50_ms = median(times),
        p95_ms = quantile(times, 0.95),
        n_matches = n_matches,
    )
end

function main()
    ckpt_path = joinpath(@__DIR__, "..", "test", "fixtures", "downloads", "xfeat.safetensors")
    isfile(ckpt_path) || error("Missing $ckpt_path")
    println(
        "Julia ",
        VERSION,
        " | Threads=",
        Threads.nthreads(),
        " | BLAS=",
        BLAS.get_num_threads(),
        " | GPU=",
        CUDA.name(CUDA.device()),
    )
    rng = Xoshiro(42)
    for (w, h) in ((640, 480), (1280, 960))
        arr_a = rand(rng, Float32, w, h, 3, 1)
        arr_b = circshift(arr_a, (4, 0, 0, 0))
        img_a = NF.ImageTensor(arr_a, :WHCB)
        img_b = NF.ImageTensor(arr_b, :WHCB)
        img_a_gpu = NF.ImageTensor(CUDA.CuArray(arr_a), :WHCB)
        img_b_gpu = NF.ImageTensor(CUDA.CuArray(arr_b), :WHCB)

        cpu_sp = bench_cpu_sparse(ckpt_path, img_a)
        gpu_fp32_host = bench_cuda_sparse(ckpt_path, img_a, NF.FP32())
        gpu_fp32_dev = bench_cuda_sparse(ckpt_path, img_a_gpu, NF.FP32())
        mp = NF.MixedPrecision(NF.FP16(), NF.FP32())
        gpu_mp_host = bench_cuda_sparse(ckpt_path, img_a, mp)
        gpu_mp_dev = bench_cuda_sparse(ckpt_path, img_a_gpu, mp)

        cpu_star = bench_star(ckpt_path, img_a, img_b, NF.CPU(), NF.FP32())
        gpu_star_fp32 = bench_star(ckpt_path, img_a_gpu, img_b_gpu, NF.CUDABackend(; device = 0), NF.FP32())
        gpu_star_mp = bench_star(ckpt_path, img_a_gpu, img_b_gpu, NF.CUDABackend(; device = 0), mp)

        println("[$w×$h] XFeat sparse extract!:")
        println("  CPU  FP32         : p50=$(round(cpu_sp.p50_ms; digits=2))ms p95=$(round(cpu_sp.p95_ms; digits=2))ms med_alloc=$(cpu_sp.median_bytes)B kpts=$(cpu_sp.n_kpts)")
        println("  CUDA FP32 (host)  : p50=$(round(gpu_fp32_host.p50_ms; digits=2))ms p95=$(round(gpu_fp32_host.p95_ms; digits=2))ms kpts=$(gpu_fp32_host.n_kpts)")
        println("  CUDA FP32 (dev)   : p50=$(round(gpu_fp32_dev.p50_ms; digits=2))ms p95=$(round(gpu_fp32_dev.p95_ms; digits=2))ms kpts=$(gpu_fp32_dev.n_kpts)")
        println("  CUDA FP16+FP32(h) : p50=$(round(gpu_mp_host.p50_ms; digits=2))ms p95=$(round(gpu_mp_host.p95_ms; digits=2))ms kpts=$(gpu_mp_host.n_kpts)")
        println("  CUDA FP16+FP32(d) : p50=$(round(gpu_mp_dev.p50_ms; digits=2))ms p95=$(round(gpu_mp_dev.p95_ms; digits=2))ms kpts=$(gpu_mp_dev.n_kpts)")
        println("[$w×$h] XFeatStar match_images:")
        println("  CPU  FP32         : p50=$(round(cpu_star.p50_ms; digits=2))ms p95=$(round(cpu_star.p95_ms; digits=2))ms matches=$(cpu_star.n_matches)")
        println("  CUDA FP32 (dev)   : p50=$(round(gpu_star_fp32.p50_ms; digits=2))ms p95=$(round(gpu_star_fp32.p95_ms; digits=2))ms matches=$(gpu_star_fp32.n_matches)")
        println("  CUDA FP16+FP32(d) : p50=$(round(gpu_star_mp.p50_ms; digits=2))ms p95=$(round(gpu_star_mp.p95_ms; digits=2))ms matches=$(gpu_star_mp.n_matches)")
    end
end

main()
