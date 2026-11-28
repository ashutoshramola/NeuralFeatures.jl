using CUDA
using cuDNN
using NeuralFeatures
using Random
using Statistics

const NF = NeuralFeatures

function bench_cpu(ckpt_path::String, img::NF.ImageTensor; warmup::Int = 3, iters::Int = 15)
    ctx = NF.InferenceContext(NF.CPU(); precision = NF.FP32())
    xf = prepare(NF.XFeat(); context = ctx, checkpoint_path = ckpt_path)
    h, w = size(img.data, 2), size(img.data, 1)
    ws = NF.workspace(xf; height = h, width = w, batch = 1)
    for _ in 1:warmup
        NF.extract!(ws, xf, img)
    end
    times = Vector{Float64}(undef, iters)
    allocs = Vector{Int}(undef, iters)
    for i in 1:iters
        allocs[i] = @allocated begin
            t0 = time_ns()
            NF.extract!(ws, xf, img)
            times[i] = (time_ns() - t0) * 1e-6
        end
    end
    return (
        p50_ms = median(times),
        p95_ms = quantile(times, 0.95),
        min_bytes = minimum(allocs),
        median_bytes = round(Int, median(allocs)),
    )
end

function bench_cuda(ckpt_path::String, img::NF.ImageTensor; warmup::Int = 5, iters::Int = 30)
    CUDA.allowscalar(false)
    ctx = NF.InferenceContext(NF.CUDABackend(; device = 0); precision = NF.FP32())
    xf = prepare(NF.XFeat(); context = ctx, checkpoint_path = ckpt_path)
    h, w = size(img.data, 2), size(img.data, 1)
    ws = NF.workspace(xf; height = h, width = w, batch = 1)
    for _ in 1:warmup
        NF.extract!(ws, xf, img)
    end
    CUDA.synchronize()
    times = Vector{Float64}(undef, iters)
    for i in 1:iters
        t0 = time_ns()
        res = NF.extract!(ws, xf, img)
        CUDA.synchronize()
        times[i] = (time_ns() - t0) * 1e-6
    end
    return (
        p50_ms = median(times),
        p95_ms = quantile(times, 0.95),
        n_kpts = size(NF.extract!(ws, xf, img).keypoints, 2),
    )
end

function main()
    ckpt_path = joinpath(@__DIR__, "..", "test", "fixtures", "downloads", "xfeat.safetensors")
    isfile(ckpt_path) || error("Missing $ckpt_path")
    println("Julia ", VERSION, " | CPU threads=", Threads.nthreads(), " | GPU=", CUDA.name(CUDA.device()))
    rng = Xoshiro(42)
    for (w, h) in ((640, 480), (1280, 960))
        arr = rand(rng, Float32, w, h, 3, 1)
        img = NF.ImageTensor(arr, :WHCB)
        cpu_res = bench_cpu(ckpt_path, img)
        gpu_res = bench_cuda(ckpt_path, img)
        println("[$w×$h] CPU extract! p50=$(round(cpu_res.p50_ms; digits=2))ms p95=$(round(cpu_res.p95_ms; digits=2))ms med_alloc=$(cpu_res.median_bytes)B | CUDA extract! p50=$(round(gpu_res.p50_ms; digits=2))ms p95=$(round(gpu_res.p95_ms; digits=2))ms kpts=$(gpu_res.n_kpts)")
    end
end

main()
