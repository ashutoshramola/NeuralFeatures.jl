using CUDA
using cuDNN
using LinearAlgebra
using NeuralFeatures
using Statistics

const NF = NeuralFeatures

function loftr_bench_images(w::Int, h::Int)
    # Identical integer texture and four-pixel circular shift in PyTorch.
    a = Array{Float32}(undef, w, h, 1, 1)
    @inbounds for y in 0:(h - 1), x in 0:(w - 1)
        gray = mod(743x + 457y + mod(17x*y, 5087) + (x ÷ 17) * (y ÷ 13), 251)
        a[x + 1, y + 1, 1, 1] = Float32(gray) / 250.0f0
    end
    return NF.ImageTensor(a, :WHCB), NF.ImageTensor(circshift(a, (4, 0, 0, 0)), :WHCB)
end

function bench_loftr(spec::NF.LoFTR, checkpoint::AbstractString, a::NF.ImageTensor, b::NF.ImageTensor,
                     backend::NF.AbstractBackend, precision::NF.AbstractPrecision;
                     warmup::Int=3, iterations::Int=10)
    model = prepare(spec; context=NF.InferenceContext(backend; precision), checkpoint_path=checkpoint)
    ws = NF.workspace(model; height=size(a.data, 2), width=size(a.data, 1), batch=1)
    on_cuda = backend isa NF.CUDABackend
    for _ in 1:warmup
        NF.match_images!(ws, model, a, b)
    end
    on_cuda && CUDA.synchronize()
    samples = Vector{Float64}(undef, iterations)
    matches = 0
    for i in eachindex(samples)
        start = time_ns()
        out = NF.match_images!(ws, model, a, b)
        on_cuda && CUDA.synchronize()
        samples[i] = (time_ns() - start) * 1e-6
        matches = length(out.scores)
    end
    return (p50=median(samples), p95=quantile(samples, 0.95), matches=matches)
end

function report_loftr(label, r)
    println("  ", rpad(label, 22), " p50=", round(r.p50; digits=2), "ms p95=",
            round(r.p95; digits=2), "ms matches=", r.matches)
end

function main()
    w, h = 640, 480
    checkpoint = joinpath(@__DIR__, "..", "test", "fixtures", "downloads", "loftr_outdoor.safetensors")
    spec = NF.LoFTR(; variant=:outdoor, match_threshold=0.2f0)
    a, b = loftr_bench_images(w, h)
    println("Julia ", VERSION, " | Threads=", Threads.nthreads(),
            " | BLAS threads=", LinearAlgebra.BLAS.get_num_threads(), " @ $(w)x$(h)")
    report_loftr("LoFTR CPU FP32", bench_loftr(spec, checkpoint, a, b, NF.CPU(), NF.FP32()))
    if CUDA.functional()
        CUDA.device!(0)
        CUDA.allowscalar(false)
        println("  GPU=", CUDA.name(CUDA.device()))
        da = NF.ImageTensor(CUDA.CuArray(a.data), :WHCB)
        db = NF.ImageTensor(CUDA.CuArray(b.data), :WHCB)
        gpu = NF.CUDABackend(; device=0)
        report_loftr("LoFTR CUDA FP32", bench_loftr(spec, checkpoint, da, db, gpu, NF.FP32()))
        mixed = NF.MixedPrecision(NF.FP16(), NF.FP32())
        report_loftr("LoFTR CUDA MP", bench_loftr(spec, checkpoint, da, db, gpu, mixed))
    else
        println("  CUDA unavailable")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
