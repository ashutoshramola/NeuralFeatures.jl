using CUDA
using cuDNN
using LinearAlgebra
using NeuralFeatures
using Statistics

const NF = NeuralFeatures

function make_benchmark_pair(h::Int = 480, w::Int = 640)
    img_a = Array{Float32,4}(undef, w, h, 3, 1)
    @inbounds for y in 0:(h - 1), x in 0:(w - 1)
        base =
            0.35f0 * sin(Float32(x) * 0.13f0 + Float32(y) * 0.08f0) +
            0.25f0 * cos(Float32(x) * 0.27f0 - Float32(y) * 0.19f0) +
            0.20f0 * sin((Float32(x) - Float32(w) * 0.4f0)^2 * 0.002f0 + (Float32(y) - Float32(h) * 0.5f0)^2 * 0.002f0)
        v = clamp(0.5f0 + 0.35f0 * base, 0.0f0, 1.0f0)
        img_a[x + 1, y + 1, 1, 1] = v
        img_a[x + 1, y + 1, 2, 1] = clamp(v * 0.9f0 + 0.05f0, 0.0f0, 1.0f0)
        img_a[x + 1, y + 1, 3, 1] = clamp(v * 0.85f0 + 0.08f0, 0.0f0, 1.0f0)
    end
    img_b = similar(img_a)
    @inbounds for ch in 1:3, y in 1:h, x in 1:w
        xs = mod1(x + 6, w)
        ys = mod1(y - 4, h)
        img_b[x, y, ch, 1] = img_a[xs, ys, ch, 1]
    end
    return img_a, img_b
end

function bench(f::F; n_runs::Int = 10, sync::Bool = false) where {F}
    res = f()
    sync && CUDA.synchronize()
    times = Float64[]
    for _ in 1:n_runs
        t0 = time_ns()
        res = f()
        sync && CUDA.synchronize()
        push!(times, (time_ns() - t0) / 1e6)
    end
    return quantile(times, 0.5), quantile(times, 0.95), res
end

function main()
    ckpt = joinpath(@__DIR__, "..", "test", "fixtures", "downloads", "tiny_roma_v1_outdoor.safetensors")
    isfile(ckpt) || error("Missing $ckpt; run tools/oracle/generate_phase3b_fixtures.py first")

    img_a, img_b = make_benchmark_pair(480, 640)
    it_a = NF.ImageTensor(img_a, :WHCB)
    it_b = NF.ImageTensor(img_b, :WHCB)

    tr_cpu = prepare(NF.TinyRoMa(); context = NF.InferenceContext(NF.CPU(); precision = NF.FP32()), checkpoint_path = ckpt)
    ws_cpu = NF.workspace(tr_cpu; height = 480, width = 640, batch = 1)
    p50, p95, dw_cpu = bench(() -> NF.match_images!(ws_cpu, tr_cpu, it_a, it_b); n_runs = 8, sync = false)
    cm_cpu = NF.sample_matches(dw_cpu; num_samples = 5000, threshold = 0.05f0)
    println("Julia $(VERSION) | Threads=$(Threads.nthreads()) | BLAS threads=$(LinearAlgebra.BLAS.get_num_threads()) @ 640x480")
    println("  TinyRoMa CPU FP32       p50=$(round(p50; digits=2))ms p95=$(round(p95; digits=2))ms mean_conf=$(round(mean(dw_cpu.confidence); digits=4)) sampled=$(size(cm_cpu.keypoints_a, 2))")

    if CUDA.functional()
        CUDA.allowscalar(false)
        println("  GPU=$(CUDA.name(CUDA.device()))")
        it_a_dev = NF.ImageTensor(CUDA.CuArray(img_a), :WHCB)
        it_b_dev = NF.ImageTensor(CUDA.CuArray(img_b), :WHCB)

        for (label, prec) in (("FP32", NF.FP32()), ("MP  ", NF.MixedPrecision(NF.FP16(), NF.FP32())))
            ctx = NF.InferenceContext(NF.CUDABackend(; device = 0); precision = prec)
            tr_gpu = prepare(NF.TinyRoMa(); context = ctx, checkpoint_path = ckpt)
            ws_gpu = NF.workspace(tr_gpu; height = 480, width = 640, batch = 1)
            p50_g, p95_g, dw_g = bench(() -> NF.match_images!(ws_gpu, tr_gpu, it_a_dev, it_b_dev); n_runs = 20, sync = true)
            cm_g = NF.sample_matches(dw_g; num_samples = 5000, threshold = 0.05f0)
            mean_c = Float32(CUDA.sum(dw_g.confidence) / length(dw_g.confidence))
            println("  TinyRoMa CUDA $(label)      p50=$(round(p50_g; digits=2))ms p95=$(round(p95_g; digits=2))ms mean_conf=$(round(mean_c; digits=4)) sampled=$(size(cm_g.keypoints_a, 2))")
        end
    end
end

main()
