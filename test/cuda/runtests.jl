using Test
using CUDA
using cuDNN
using ImageCore
using NeuralFeatures

include(joinpath(@__DIR__, "..", "test_helpers.jl"))

# Run `f` with a second context for device 0 current, so that work which leaves the model's
# device scope fails on a single GPU. Returns the result and whether that context was restored.
function _with_foreign_context(f)
    primary = CUDA.context()
    foreign = CUDA.CuContext(CUDA.device())
    try
        CUDA.context!(foreign)
        result = f()
        restored = CUDA.context() == foreign
        return result, restored
    finally
        CUDA.context!(primary)
        CUDA.unsafe_destroy!(foreign)
    end
end

@testset "MNN preserves host storage when the CUDA extension is loaded" begin
    d = zeros(Float32, 128, 2)
    d[1, 1] = d[2, 2] = 1f0
    f = NeuralFeatures.Features(NeuralFeatures.ALIKEDDescriptor(), zeros(Float32, 2, 2),
                                ones(Float32, 2), view(d, :, :), (16, 16))
    m = match_features(NeuralFeatures.MutualNearestNeighbors(), f, f)
    @test m.scores isa Vector{Float32}
    @test m.indices_b == Int32[1, 2]
end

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

@testset "CUDA GEMMs" begin
    CUDA.allowscalar(false)
    ext = NeuralFeatures._cuda_ext()
    backend = NeuralFeatures.CUDABackend(; device = 0)
    blas = CUDA.CUBLAS
    la = NeuralFeatures.LinearAlgebra

    # Attention against CPU reference
    q = reshape(Float32[(mod(11i, 31) - 15) / 16 for i in 1:40], 8, 5)
    k = reshape(Float32[(mod(11i + 3, 31) - 15) / 16 for i in 1:32], 8, 4)
    v = reshape(Float32[(mod(11i + 7, 31) - 15) / 16 for i in 1:32], 8, 4)
    scale = inv(sqrt(4.0f0))
    ref_sdpa = similar(q)
    NeuralFeatures.sdpa!(ref_sdpa, q, k, v, zeros(Float32, 6, 3); num_heads = 2, scale)

    dq, dk, dv = CUDA.CuArray(q), CUDA.CuArray(k), CUDA.CuArray(v)
    scratch32 = CUDA.zeros(Float32, 6, 3)
    probs32 = CUDA.zeros(Float32, 6, 3)
    out_sdpa = CUDA.CuMatrix{Float32}(undef, size(q))
    @test maximum(abs, Array(ext.cuda_sdpa!(out_sdpa, dq, dk, dv, scratch32; num_heads = 2, scale)) .- ref_sdpa) <= 1f-6
    fill!(out_sdpa, 0.0f0)
    @test maximum(abs, Array(ext.cuda_roma_sdpa!(out_sdpa, dq, dk, dv, scratch32, probs32; num_heads = 2, scale)) .- ref_sdpa) <= 1f-6

    dq16, dk16, dv16 = CUDA.CuArray(Float16.(q)), CUDA.CuArray(Float16.(k)), CUDA.CuArray(Float16.(v))
    probs16 = CUDA.zeros(Float16, 6, 3)
    out_sdpa16 = CUDA.CuMatrix{Float16}(undef, size(q))
    @test maximum(abs, Float32.(Array(ext.cuda_roma_sdpa!(out_sdpa16, dq16, dk16, dv16, scratch32, probs16; num_heads = 2, scale))) .- ref_sdpa) <= 2f-3

    # Linear and LightGlue matrix products against CPU reference
    w = reshape(Float32[(mod(13i, 31) - 15) / 16 for i in 1:42], 7, 6)
    wt = Matrix(la.transpose(w))
    x = reshape(Float32[(mod(7i + 5, 31) - 15) / 16 for i in 1:30], 6, 5)
    ref_lin = w * x
    dw, dwt, dx = CUDA.CuArray(w), CUDA.CuArray(wt), CUDA.CuArray(x)
    dwt_t = la.transpose(dwt)
    out_lin = CUDA.CuMatrix{Float32}(undef, size(ref_lin))
    @test maximum(abs, Array(ext.cuda_roma_linear!(out_lin, dx, dw, nothing)) .- ref_lin) <= 1f-6
    fill!(out_lin, 0.0f0)
    @test maximum(abs, Array(ext._lg_mul!(backend, out_lin, dw, dx)) .- ref_lin) <= 1f-6
    fill!(out_lin, 0.0f0)
    @test maximum(abs, Array(ext._lg_mul!(backend, out_lin, dwt_t, dx)) .- ref_lin) <= 1f-6

    dw16, dx16 = CUDA.CuArray(Float16.(w)), CUDA.CuArray(Float16.(x))
    out_lin16 = CUDA.CuMatrix{Float16}(undef, size(ref_lin))
    @test isapprox(Float32.(Array(ext._lg_mul!(backend, out_lin16, dw16, dx16))), ref_lin; atol = 1f-2, rtol = 1f-2)

    # Precision does not follow the caller's math mode (TF32 rounds 128 * 1.000244140625f0 to 128f0)
    prev_math_mode = CUDA.math_mode()
    prev_math_precision = CUDA.math_precision()
    CUDA.math_mode!(CUDA.FAST_MATH; precision = :TensorFloat32)
    try
        a_prec = CUDA.fill(1.000244140625f0, 128, 128)
        b_prec = CUDA.fill(1.0f0, 128, 128)
        c_prec = CUDA.CuMatrix{Float32}(undef, 128, 128)
        @test all(==(128.03125f0), Array(ext.cuda_roma_linear!(c_prec, b_prec, a_prec, nothing; pedantic = true)))
        fill!(c_prec, 0.0f0)
        @test all(==(128.03125f0), Array(ext.cuda_roma_linear!(c_prec, b_prec, a_prec, nothing; pedantic = false)))
        fill!(c_prec, 0.0f0)
        @test all(==(128.03125f0), Array(ext._lg_mul!(backend, c_prec, a_prec, b_prec)))
    finally
        CUDA.math_mode!(prev_math_mode; precision = prev_math_precision)
    end

    # Warm calls perform no GPU allocations
    CUDA.synchronize()
    @test CUDA.@allocated(ext.cuda_roma_linear!(out_lin, dx, dw, nothing)) == 0
    @test CUDA.@allocated(ext._lg_mul!(backend, out_lin, dw, dx)) == 0
    @test CUDA.@allocated(ext._lg_mul!(backend, out_lin, dwt_t, dx)) == 0
    @test CUDA.@allocated(ext._lg_mul!(backend, out_lin16, dw16, dx16)) == 0
    @test CUDA.@allocated(ext.cuda_sdpa!(out_sdpa, dq, dk, dv, scratch32; num_heads = 2, scale)) == 0
    @test CUDA.@allocated(ext.cuda_roma_sdpa!(out_sdpa, dq, dk, dv, scratch32, probs32; num_heads = 2, scale)) == 0
    @test CUDA.@allocated(ext.cuda_roma_sdpa!(out_sdpa16, dq16, dk16, dv16, scratch32, probs16; num_heads = 2, scale)) == 0

    # The first call in a task waits for the scalar upload, so another stream can read it
    fetch(Threads.@spawn begin
        slow = CUDA.rand(Float32, 4096, 4096)
        slow_out = similar(slow)
        la.mul!(slow_out, slow, slow)
        CUDA.synchronize()
        for _ in 1:8
            la.mul!(slow_out, slow, slow)
        end
        queued = !CUDA.isdone(CUDA.stream())
        finished = ext._cuda_with_gemm_scalars((h, a, b) -> CUDA.isdone(CUDA.stream()), Float32)
        CUDA.unsafe_free!(slow); CUDA.unsafe_free!(slow_out)
        @test queued
        @test finished
    end)

    # Handle pointer mode and math mode are preserved on success and throw
    get_ptr_mode(h) = (r = Ref{blas.cublasPointerMode_t}(); blas.cublasGetPointerMode_v2(h, r); r[])
    get_math_mode(h) = (r = Ref{UInt32}(); blas.cublasGetMathMode(h, r); r[])
    handle = blas.handle()
    orig_ptr = get_ptr_mode(handle)
    orig_math = get_math_mode(handle)
    ext.cuda_roma_linear!(out_lin, dx, dw, nothing)
    @test get_ptr_mode(handle) == orig_ptr
    @test get_math_mode(handle) == orig_math
    ext.cuda_sdpa!(out_sdpa, dq, dk, dv, scratch32; num_heads = 2, scale)
    @test get_ptr_mode(handle) == orig_ptr
    @test get_math_mode(handle) == orig_math
    @test_throws ErrorException ext._cuda_with_gemm_scalars((h, a, b) -> error("boom"), Float32)
    @test get_ptr_mode(handle) == orig_ptr
    @test get_math_mode(handle) == orig_math
    @test_throws ErrorException ext._cuda_with_blas_math(() -> error("boom"), true)
    @test get_math_mode(handle) == orig_math
    @test_throws ErrorException ext._cuda_with_blas_math(() -> error("boom"), false)
    @test get_math_mode(handle) == orig_math

    blas.cublasSetPointerMode_v2(handle, blas.CUBLAS_POINTER_MODE_HOST)
    try
        @test ext._cuda_with_gemm_scalars((h, a, b) -> get_ptr_mode(h), Float32) == blas.CUBLAS_POINTER_MODE_DEVICE
        @test get_ptr_mode(handle) == blas.CUBLAS_POINTER_MODE_HOST
        @test_throws ErrorException ext._cuda_with_gemm_scalars((h, a, b) -> error("boom"), Float32)
        @test get_ptr_mode(handle) == blas.CUBLAS_POINTER_MODE_HOST
    finally
        blas.cublasSetPointerMode_v2(handle, orig_ptr)
    end

    blas.cublasSetMathMode(handle, blas.CUBLAS_DEFAULT_MATH)
    try
        default_bits = get_math_mode(handle)
        @test_throws ErrorException ext._cuda_with_blas_math(() -> error("boom"), true)
        @test get_math_mode(handle) == default_bits
    finally
        blas.cublasSetMathMode(handle, reinterpret(blas.cublasMath_t, orig_math))
    end

    # Second context on the same GPU uses its own scalars without disturbing the primary context
    primary_ctx = CUDA.context()
    primary_pair = ext._cuda_with_gemm_scalars((h, a, b) -> (a, b), Float32)
    foreign_res, restored = _with_foreign_context() do
        fq = CUDA.CuArray(q)
        fk = CUDA.CuArray(k)
        fv = CUDA.CuArray(v)
        fscratch = CUDA.zeros(Float32, 6, 3)
        fout = CUDA.CuMatrix{Float32}(undef, size(q))
        ext.cuda_sdpa!(fout, fq, fk, fv, fscratch; num_heads = 2, scale)
        fpair_distinct = ext._cuda_with_gemm_scalars((h, a, b) -> (a, b) !== primary_pair, Float32)
        CUDA.synchronize()
        (Array(fout), fpair_distinct)
    end
    @test restored
    @test CUDA.context() == primary_ctx
    @test foreign_res[2]
    @test maximum(abs, foreign_res[1] .- ref_sdpa) <= 1f-6
    fill!(out_sdpa, 0.0f0)
    @test maximum(abs, Array(ext.cuda_sdpa!(out_sdpa, dq, dk, dv, scratch32; num_heads = 2, scale)) .- ref_sdpa) <= 1f-6
end

function _roma_fake_prepared_model(ext, ::Type{T}, precision) where {T<:Union{Float32,Float16}}
    a0(S) = CUDA.CuArray{S,4}(undef, 0, 0, 0, 0)
    m0(S) = CUDA.CuMatrix{S}(undef, 0, 0)
    v0(S) = CUDA.CuVector{S}(undef, 0)
    conv(S) = ext.XFeatCUDAConvLayer{S}(a0(S), a0(S), (1, 1), (0, 0))
    c_t, c_f32 = conv(T), conv(Float32)
    m_t, v_t = m0(T), v0(T)
    V = typeof(v_t)
    vgg = ext.RoMaVGG19CUDAWeights{T}((c_t, c_t), (c_t, c_t), (c_t, c_t, c_t, c_t), (c_t, c_t, c_t, c_t))
    d_blk = ext.RoMaTransformerBlockCUDAWeights{T,V,V}(
        v_t, v_t, m_t, v_t, m_t, v_t, m_t, v_t, m_t, v_t, v_t, v_t, v_t, m_t, v_t, m_t, v_t, v_t)
    dec_blk = ext.RoMaTransformerBlockCUDAWeights{T,Nothing,Nothing}(
        v_t, v_t, m_t, nothing, m_t, nothing, m_t, nothing, m_t, v_t, nothing, v_t, v_t, m_t, v_t, m_t, v_t, nothing)
    dino = ext.RoMaDINOv2CUDAWeights{T,V}(a0(T), a0(T), v_t, v_t, a0(T), ntuple(_ -> d_blk, 24), v_t, v_t)
    rblk = ext.RoMaConvRefinerBlockCUDAWeights{T}(c_t, c_t)
    ref = ext.RoMaConvRefinerCUDAWeights{T}(0, m0(Float32), v0(Float32), rblk, ntuple(_ -> rblk, 8), c_f32)
    weights = ext.RoMaCUDAWeights{T,typeof(dino)}(
        vgg, dino, c_t, c_t, c_t, c_t, c_t, m0(Float32), v0(Float32),
        ntuple(_ -> dec_blk, 5), m0(Float32), v0(Float32), ref, ref, ref, ref, ref, T === Float32)
    spec = NeuralFeatures.RoMa(; variant = :outdoor, coarse_size = (112, 140), upsample_size = (112, 140), upsample = false)
    ctx = NeuralFeatures.InferenceContext(NeuralFeatures.CUDABackend(; device = 0); precision = precision)
    return NeuralFeatures.PreparedModel{NeuralFeatures.RoMa,NeuralFeatures.CUDABackend,typeof(precision),typeof(weights)}(spec, ctx, weights)
end

@testset "CUDA cuDNN RoMa attention" begin
    CUDA.allowscalar(false)
    ext = NeuralFeatures._cuda_ext()
    empty32 = CUDA.CuMatrix{Float32}(undef, 0, 0)
    empty16 = CUDA.CuMatrix{Float16}(undef, 0, 0)

    # cuDNN's attention needs an Ampere GPU or newer; RoMa keeps the tiled attention on older ones.
    capable = CUDA.capability(CUDA.device()) >= v"8.0"
    capable || _record_skip!("CUDA cuDNN RoMa attention", "needs compute capability 8.0")
    for (hd, num_heads, ntok, scale) in ((64, 16, 257, 0.125f0), (128, 8, 256, inv(sqrt(128.0f0))))
        capable || continue
        d = hd * num_heads
        q16 = Float16[Float32(sin(0.13f0 * i + 0.37f0 * j)) for i in 1:d, j in 1:ntok]
        k16 = Float16[Float32(cos(0.29f0 * i + 0.11f0 * j)) for i in 1:d, j in 1:ntok]
        v16 = Float16[Float32(sin(0.19f0 * i - 0.23f0 * j)) for i in 1:d, j in 1:ntok]
        ref = Matrix{Float32}(undef, d, ntok)
        NeuralFeatures.sdpa!(ref, Float32.(q16), Float32.(k16), Float32.(v16),
                             zeros(Float32, ntok, min(ntok, 64)); num_heads, scale)

        dq16, dk16, dv16 = CUDA.CuArray(q16), CUDA.CuArray(k16), CUDA.CuArray(v16)
        out_old = CUDA.CuMatrix{Float16}(undef, d, ntok)
        out_cudnn = CUDA.CuMatrix{Float16}(undef, d, ntok)
        scratch32 = CUDA.CuMatrix{Float32}(undef, ntok, min(ntok, 64))
        probs16 = CUDA.CuMatrix{Float16}(undef, ntok, min(ntok, 64))

        ext.cuda_roma_sdpa!(out_old, dq16, dk16, dv16, scratch32, probs16; num_heads, scale, pedantic = false)
        @test ext._roma_cudnn_attention_supported(out_cudnn, dq16, dk16, dv16; num_heads)
        ext.cuda_roma_sdpa!(out_cudnn, dq16, dk16, dv16, empty32, empty16; num_heads, scale, pedantic = false, use_cudnn = true)
        @test maximum(abs, Float32.(Array(out_cudnn)) .- ref) <= 5f-3
        @test maximum(abs, Float32.(Array(out_cudnn)) .- Float32.(Array(out_old))) <= 5f-3

        CUDA.synchronize()
        @test CUDA.@allocated(ext.cuda_roma_sdpa!(out_cudnn, dq16, dk16, dv16, empty32, empty16;
                                                  num_heads, scale, pedantic = false, use_cudnn = true)) == 0

        # Peaked scores (logit ~512 for hd=64, ~362 for hd=128) require max subtraction in softmax.
        qp = fill(Float16(0.05f0), d, ntok)
        kp = fill(Float16(0.05f0), d, ntok)
        for t in 1:ntok, h in 1:num_heads
            qp[(h - 1) * hd + mod1(t, hd), t] = Float16(64)
        end
        for j in 1:hd, h in 1:num_heads
            kp[(h - 1) * hd + j, j] = Float16(64)
        end
        ref_p = Matrix{Float32}(undef, d, ntok)
        NeuralFeatures.sdpa!(ref_p, Float32.(qp), Float32.(kp), Float32.(v16),
                             zeros(Float32, ntok, min(ntok, 64)); num_heads, scale)
        dqp, dkp = CUDA.CuArray(qp), CUDA.CuArray(kp)
        ext.cuda_roma_sdpa!(out_old, dqp, dkp, dv16, scratch32, probs16; num_heads, scale, pedantic = false)
        ext.cuda_roma_sdpa!(out_cudnn, dqp, dkp, dv16, empty32, empty16; num_heads, scale, pedantic = true, use_cudnn = true)
        cudnn_p = Float32.(Array(out_cudnn))
        @test all(isfinite, cudnn_p)
        @test maximum(abs, cudnn_p .- ref_p) <= 5f-3
        @test maximum(abs, cudnn_p .- Float32.(Array(out_old))) <= 5f-3

        # Empty inputs and shape errors match the tiled path even with empty scratch.
        empty_q = CUDA.CuMatrix{Float16}(undef, d, 0)
        empty_out = CUDA.CuMatrix{Float16}(undef, d, 0)
        @test ext.cuda_roma_sdpa!(empty_out, empty_q, dk16, dv16, empty32, empty16;
                                  num_heads, scale, use_cudnn = true) === empty_out
        zero_out = CUDA.fill(Float16(3), d, ntok)
        @test iszero(Array(ext.cuda_roma_sdpa!(zero_out, dq16, empty_q, empty_q, empty32, empty16;
                                               num_heads, scale, use_cudnn = true)))
        @test_throws ArgumentError ext.cuda_roma_sdpa!(out_cudnn, dq16, dk16, dv16, empty32, empty16;
                                                       num_heads = 3, scale, use_cudnn = true)
        @test_throws DimensionMismatch ext.cuda_roma_sdpa!(CUDA.CuMatrix{Float16}(undef, d, ntok + 1),
                                                           dq16, dk16, dv16, empty32, empty16;
                                                           num_heads, scale, use_cudnn = true)
        @test_throws DimensionMismatch ext.cuda_roma_sdpa!(out_cudnn, dq16,
                                                           CUDA.CuMatrix{Float16}(undef, d, ntok - 1),
                                                           dv16, empty32, empty16;
                                                           num_heads, scale, use_cudnn = true)

        # Second task with PEDANTIC_MATH and a non-default stream.
        CUDA.synchronize()
        task_res, task_alloc = fetch(Threads.@spawn begin
            prev_mode = CUDA.math_mode()
            prev_prec = CUDA.math_precision()
            CUDA.math_mode!(CUDA.PEDANTIC_MATH)
            try
                s = CUDA.CuStream()
                CUDA.stream!(s) do
                    local_out = CUDA.CuMatrix{Float16}(undef, d, ntok)
                    ext.cuda_roma_sdpa!(local_out, dq16, dk16, dv16, empty32, empty16;
                                        num_heads, scale, pedantic = true, use_cudnn = true)
                    CUDA.synchronize(s)
                    alloc = CUDA.@allocated ext.cuda_roma_sdpa!(local_out, dq16, dk16, dv16, empty32, empty16;
                                                                num_heads, scale, pedantic = true, use_cudnn = true)
                    CUDA.synchronize(s)
                    (Array(local_out), alloc)
                end
            finally
                CUDA.math_mode!(prev_mode; precision = prev_prec)
            end
        end)
        @test maximum(abs, Float32.(task_res) .- ref) <= 5f-3
        @test task_alloc == 0
    end

    # Unsupported head sizes, Float32, and empty keys fall back.
    q12 = Float16[Float32(sin(0.17f0 * i + 0.23f0 * j)) for i in 1:24, j in 1:16]
    k12 = Float16[Float32(cos(0.11f0 * i + 0.31f0 * j)) for i in 1:24, j in 1:16]
    v12 = Float16[Float32(sin(0.29f0 * i - 0.13f0 * j)) for i in 1:24, j in 1:16]
    dq12, dk12, dv12 = CUDA.CuArray(q12), CUDA.CuArray(k12), CUDA.CuArray(v12)
    out12 = CUDA.CuMatrix{Float16}(undef, 24, 16)
    @test !ext._roma_cudnn_attention_supported(out12, dq12, dk12, dv12; num_heads = 2)
    @test !ext._roma_cudnn_attention_supported(CUDA.CuMatrix{Float16}(undef, 264, 16),
                                               CUDA.CuMatrix{Float16}(undef, 264, 16),
                                               CUDA.CuMatrix{Float16}(undef, 264, 16),
                                               CUDA.CuMatrix{Float16}(undef, 264, 16); num_heads = 1)
    @test !ext._roma_cudnn_attention_supported(CUDA.CuMatrix{Float32}(undef, 1024, 16),
                                               CUDA.CuMatrix{Float32}(undef, 1024, 16),
                                               CUDA.CuMatrix{Float32}(undef, 1024, 16),
                                               CUDA.CuMatrix{Float32}(undef, 1024, 16); num_heads = 16)
    @test !ext._roma_cudnn_attention_supported(out12, dq12,
                                               CUDA.CuMatrix{Float16}(undef, 24, 0),
                                               CUDA.CuMatrix{Float16}(undef, 24, 0); num_heads = 2)
    ref12 = Matrix{Float32}(undef, 24, 16)
    scale12 = inv(sqrt(12.0f0))
    NeuralFeatures.sdpa!(ref12, Float32.(q12), Float32.(k12), Float32.(v12), zeros(Float32, 16, 16); num_heads = 2, scale = scale12)
    use12 = ext._roma_cudnn_attention_supported(out12, dq12, dk12, dv12; num_heads = 2)
    ext.cuda_roma_sdpa!(out12, dq12, dk12, dv12, CUDA.CuMatrix{Float32}(undef, 16, 16), CUDA.CuMatrix{Float16}(undef, 16, 16);
                        num_heads = 2, scale = scale12, pedantic = false, use_cudnn = use12)
    @test maximum(abs, Float32.(Array(out12)) .- ref12) <= 5f-3

    # A workspace uses cuDNN where supported and then has no scratch for the tiled attention.
    fake_mp = _roma_fake_prepared_model(ext, Float16, NeuralFeatures.MixedPrecision(NeuralFeatures.FP16(), NeuralFeatures.FP32()))
    ws_def = NeuralFeatures.workspace(fake_mp; height = 112, width = 140)
    enc_ok = ext._roma_cudnn_attention_supported(ws_def.dino_attn, ws_def.dino_q, ws_def.dino_k, ws_def.dino_v; num_heads = 16)
    dec_ok = ext._roma_cudnn_attention_supported(ws_def.dec_attn, ws_def.dec_q, ws_def.dec_k, ws_def.dec_v; num_heads = 8)
    @test ws_def.dino_cudnn_attention == enc_ok
    @test ws_def.dec_cudnn_attention == dec_ok
    @test isempty(ws_def.dino_sdpa_scratch) == enc_ok
    @test isempty(ws_def.dino_sdpa_scratch_t) == enc_ok
    @test isempty(ws_def.dec_sdpa_scratch) == dec_ok
    @test isempty(ws_def.dec_sdpa_scratch_t) == dec_ok
    cached = ext._roma_cache_dino_cuda(Float16, 140, 112)
    @test cached.dino_cudnn_attention == enc_ok
    @test isempty(cached.dino_sdpa_scratch) == isempty(cached.dino_sdpa_scratch_t) == enc_ok
    ws_tiled = ext.roma_cuda_workspace(fake_mp, 112, 140; cudnn_attention = false)
    @test !ws_tiled.dino_cudnn_attention && !ws_tiled.dec_cudnn_attention
    @test size(ws_tiled.dino_sdpa_scratch) == size(ws_tiled.dino_sdpa_scratch_t) == (size(ws_tiled.dino_k, 2), 64)
    @test size(ws_tiled.dec_sdpa_scratch) == size(ws_tiled.dec_sdpa_scratch_t) == (size(ws_tiled.dec_k, 2), 64)
    fill!(ws_def.dino_q, Float16(0.1f0)); fill!(ws_def.dino_k, Float16(0.1f0)); fill!(ws_def.dino_v, Float16(0.2f0))
    fill!(ws_def.dec_q, Float16(0.1f0)); fill!(ws_def.dec_k, Float16(0.1f0)); fill!(ws_def.dec_v, Float16(0.2f0))
    ext.cuda_roma_sdpa!(ws_def.dino_attn, ws_def.dino_q, ws_def.dino_k, ws_def.dino_v,
                        ws_def.dino_sdpa_scratch, ws_def.dino_sdpa_scratch_t;
                        num_heads = 16, scale = 0.125f0, pedantic = false, use_cudnn = ws_def.dino_cudnn_attention)
    ext.cuda_roma_sdpa!(ws_def.dec_attn, ws_def.dec_q, ws_def.dec_k, ws_def.dec_v,
                        ws_def.dec_sdpa_scratch, ws_def.dec_sdpa_scratch_t;
                        num_heads = 8, scale = inv(sqrt(128.0f0)), pedantic = false, use_cudnn = ws_def.dec_cudnn_attention)
    CUDA.synchronize()
    @test CUDA.@allocated(ext.cuda_roma_sdpa!(ws_def.dino_attn, ws_def.dino_q, ws_def.dino_k, ws_def.dino_v,
                                              ws_def.dino_sdpa_scratch, ws_def.dino_sdpa_scratch_t;
                                              num_heads = 16, scale = 0.125f0, pedantic = false, use_cudnn = ws_def.dino_cudnn_attention)) == 0
    @test CUDA.@allocated(ext.cuda_roma_sdpa!(ws_def.dec_attn, ws_def.dec_q, ws_def.dec_k, ws_def.dec_v,
                                              ws_def.dec_sdpa_scratch, ws_def.dec_sdpa_scratch_t;
                                              num_heads = 8, scale = inv(sqrt(128.0f0)), pedantic = false, use_cudnn = ws_def.dec_cudnn_attention)) == 0

    fake_f32 = _roma_fake_prepared_model(ext, Float32, NeuralFeatures.FP32())
    ws32 = NeuralFeatures.workspace(fake_f32; height = 112, width = 140)
    @test !ws32.dino_cudnn_attention && !ws32.dec_cudnn_attention
    @test !isempty(ws32.dino_sdpa_scratch) && ws32.dino_sdpa_scratch_t === ws32.dino_sdpa_scratch
    @test !isempty(ws32.dec_sdpa_scratch) && ws32.dec_sdpa_scratch_t === ws32.dec_sdpa_scratch
end

@testset "XFeat & XFeat* CUDA Parity (RTX 4070)" begin
    CUDA.allowscalar(false)
    dl_dir = joinpath(@__DIR__, "..", "fixtures", "downloads")
    ckpt_path = joinpath(dl_dir, "xfeat.safetensors")
    golden_path = joinpath(dl_dir, "xfeat_golden.safetensors")

    if !(isfile(ckpt_path) && isfile(golden_path))
        _record_skip!("CUDA XFeat parity", "local checkpoints or golden reference missing")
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

        @testset "Case 4: MixedPrecision (FP16/FP32 Tensor Cores) & Zero-H2D CuArray Input" begin
            img_a = st.read_tensor(sf, "case2_img_a")::Array{Float32,4}
            img_b = st.read_tensor(sf, "case2_img_b")::Array{Float32,4}
            it_a_dev = NeuralFeatures.ImageTensor(CUDA.CuArray(img_a), :WHCB)
            it_b_dev = NeuralFeatures.ImageTensor(CUDA.CuArray(img_b), :WHCB)

            # Device-resident FP32 input must match host input bit-for-bit
            ws_fp32 = NeuralFeatures.workspace(xf; height = size(img_a, 2), width = size(img_a, 1), batch = 1)
            fa_host_in = NeuralFeatures.to_host(NeuralFeatures.extract!(ws_fp32, xf, NeuralFeatures.ImageTensor(img_a, :WHCB)))
            fa_dev_in = NeuralFeatures.to_host(NeuralFeatures.extract!(ws_fp32, xf, it_a_dev))
            @test fa_dev_in.keypoints == fa_host_in.keypoints
            @test fa_dev_in.scores == fa_host_in.scores
            @test fa_dev_in.descriptors == fa_host_in.descriptors

            # MixedPrecision(FP16(), FP32()) Tensor Core path
            ctx_mp = NeuralFeatures.InferenceContext(
                NeuralFeatures.CUDABackend(; device = 0);
                precision = NeuralFeatures.MixedPrecision(NeuralFeatures.FP16(), NeuralFeatures.FP32()),
            )
            xf_mp = prepare(NeuralFeatures.XFeat(); context = ctx_mp, checkpoint_path = ckpt_path)
            xfs_mp = prepare(NeuralFeatures.XFeatStar(); context = ctx_mp, checkpoint_path = ckpt_path)
            ws_mp = NeuralFeatures.workspace(xf_mp; height = size(img_a, 2), width = size(img_a, 1), batch = 1)

            fa_mp_dev = NeuralFeatures.extract!(ws_mp, xf_mp, it_a_dev)
            @test fa_mp_dev.keypoints isa CUDA.CuMatrix{Float32}
            fa_mp = NeuralFeatures.to_host(fa_mp_dev)
            @test size(fa_mp.keypoints, 2) > 0

            # FP16 descriptors and keypoints match FP32 reference strongly under MNN
            cross_m = NeuralFeatures.to_host(
                match_features(NeuralFeatures.MutualNearestNeighbors(; min_score = 0.90f0), fa_mp, fa_host_in),
            )
            @test length(cross_m.indices_a) >= round(Int, 0.85 * size(fa_host_in.keypoints, 2))
            @test sum(cross_m.scores) / length(cross_m.scores) > 0.99f0

            # End-to-end CUDA XFeat and XFeat* with device-resident MixedPrecision inputs
            m_sp_mp = NeuralFeatures.to_host(match_images(xf_mp, it_a_dev, it_b_dev))
            @test size(m_sp_mp.keypoints_a, 2) > 0
            star_mp = NeuralFeatures.to_host(match_images(xfs_mp, it_a_dev, it_b_dev))
            @test size(star_mp.keypoints_a, 2) > 0
            @test all(>(0.25f0), star_mp.scores)

            # Unsupported precision should throw a clear ArgumentError
            ctx_bad = NeuralFeatures.InferenceContext(
                NeuralFeatures.CUDABackend(; device = 0);
                precision = NeuralFeatures.MixedPrecision(NeuralFeatures.FP32(), NeuralFeatures.FP32()),
            )
            @test_throws ArgumentError prepare(NeuralFeatures.XFeat(); context = ctx_bad, checkpoint_path = ckpt_path)
        end

        sf = nothing
        GC.gc()
    end
end

function _cuda_read_i32_golden(path::String)
    st = NeuralFeatures.SafeTensors
    bytes = read(path)
    hlen = Int(ltoh(only(reinterpret(UInt64, view(bytes, 1:8)))))
    header = String(bytes[9:(8 + hlen)])
    adapted = replace(header, "\"dtype\":\"I32\"" => "\"dtype\":\"F32\"")
    @assert ncodeunits(adapted) == hlen
    copyto!(bytes, 9, codeunits(adapted), 1, hlen)
    md, ts, names = st._parse_header(bytes, 9, 8 + hlen)
    return st.SafeTensorsFile(path, bytes, 9 + hlen, md, ts, names)
end

@testset "SuperPoint, LightGlue & FeaturePipeline CUDA Parity (RTX 4070)" begin
    CUDA.allowscalar(false)
    dl_dir = joinpath(@__DIR__, "..", "fixtures", "downloads")
    sp_ckpt = joinpath(dl_dir, "superpoint.safetensors")
    lg_sp_ckpt = joinpath(dl_dir, "lightglue_superpoint.safetensors")
    lg_al_ckpt = joinpath(dl_dir, "lightglue_aliked.safetensors")
    golden_path = joinpath(dl_dir, "phase2a_golden.safetensors")

    if !(isfile(sp_ckpt) && isfile(lg_sp_ckpt) && isfile(lg_al_ckpt) && isfile(golden_path))
        _record_skip!("Phase 2A CUDA parity", "local checkpoints or golden reference missing")
    else
        st = NeuralFeatures.SafeTensors
        sf = _cuda_read_i32_golden(golden_path)
        read_i32(key) = reinterpret(Int32, st.read_tensor(sf, key)::Vector{Float32})

        ctx_fp32 = NeuralFeatures.InferenceContext(NeuralFeatures.CUDABackend(; device = 0); precision = NeuralFeatures.FP32())
        ctx_mp = NeuralFeatures.InferenceContext(
            NeuralFeatures.CUDABackend(; device = 0);
            precision = NeuralFeatures.MixedPrecision(NeuralFeatures.FP16(), NeuralFeatures.FP32()),
        )

        @testset "SuperPoint CUDA FP32, MixedPrecision & Zero-H2D" begin
            sp_gpu = prepare(
                NeuralFeatures.SuperPoint(; max_keypoints = 2048, keypoint_threshold = 0.005f0, nms_radius = 4);
                context = ctx_fp32,
                checkpoint_path = sp_ckpt,
            )
            img_a = st.read_tensor(sf, "sp_case1_img_a")::Array{Float32,4}
            it_a = NeuralFeatures.ImageTensor(img_a, :WHCB)
            it_a_dev = NeuralFeatures.ImageTensor(CUDA.CuArray(img_a), :WHCB)

            fa_dev = extract(sp_gpu, it_a)
            @test fa_dev.keypoints isa CUDA.CuMatrix{Float32}
            @test fa_dev.descriptors isa CUDA.CuMatrix{Float32}
            fa = NeuralFeatures.to_host(fa_dev)
            pt_kpts = st.read_tensor(sf, "sp_case1_kpts_a")::Matrix{Float32}
            pt_scores = st.read_tensor(sf, "sp_case1_scores_a")::Vector{Float32}
            pt_descs = st.read_tensor(sf, "sp_case1_descs_a")::Matrix{Float32}
            @test size(fa.keypoints) == size(pt_kpts)
            @test maximum(abs.((fa.keypoints .- 1.0f0) .- pt_kpts)) < 1.0f-3
            @test maximum(abs.(fa.scores .- pt_scores)) < 2.0f-4
            @test isapprox(fa.descriptors, pt_descs; atol = 2f-4, rtol = 2f-4)

            ws = NeuralFeatures.workspace(sp_gpu; height = 128, width = 160, batch = 1)
            fa_dev_in = NeuralFeatures.to_host(NeuralFeatures.extract!(ws, sp_gpu, it_a_dev))
            @test fa_dev_in.keypoints == fa.keypoints
            @test fa_dev_in.scores == fa.scores

            # Odd non-square RGB
            rgb_a = st.read_tensor(sf, "sp_case2_img_a")::Array{Float32,4}
            fa2 = NeuralFeatures.to_host(extract(sp_gpu, NeuralFeatures.ImageTensor(rgb_a, :WHCB)))
            @test size(fa2.keypoints) == size(st.read_tensor(sf, "sp_case2_kpts_a")::Matrix{Float32})

            # Flat image
            flat = st.read_tensor(sf, "sp_case3_flat")::Array{Float32,4}
            fa3 = NeuralFeatures.to_host(extract(sp_gpu, NeuralFeatures.ImageTensor(flat, :WHCB)))
            @test size(fa3.keypoints) == (2, 0)

            # MixedPrecision(FP16, FP32) SuperPoint
            sp_mp = prepare(
                NeuralFeatures.SuperPoint(; max_keypoints = 2048, keypoint_threshold = 0.005f0, nms_radius = 4);
                context = ctx_mp,
                checkpoint_path = sp_ckpt,
            )
            fa_mp = NeuralFeatures.to_host(extract(sp_mp, it_a_dev))
            @test size(fa_mp.keypoints, 2) > 0
            @test isapprox(fa_mp.descriptors, pt_descs; atol = 1f-2, rtol = 1f-2)
        end

        @testset "LightGlue CUDA Parity (:superpoint & :aliked)" begin
            for key in (:superpoint, :aliked)
                ckpt = key === :superpoint ? lg_sp_ckpt : lg_al_ckpt
                if key === :superpoint
                    ka = (st.read_tensor(sf, "sp_case1_kpts_a")::Matrix{Float32}) .+ 1.0f0
                    da = st.read_tensor(sf, "sp_case1_descs_a")::Matrix{Float32}
                    kb = (st.read_tensor(sf, "sp_case1_kpts_b")::Matrix{Float32}) .+ 1.0f0
                    db = st.read_tensor(sf, "sp_case1_descs_b")::Matrix{Float32}
                    fam = NeuralFeatures.SuperPointDescriptor()
                else
                    ka = (st.read_tensor(sf, "lg_al_kpts0")::Matrix{Float32}) .+ 1.0f0
                    da = st.read_tensor(sf, "lg_al_descs0")::Matrix{Float32}
                    kb = (st.read_tensor(sf, "lg_al_kpts1")::Matrix{Float32}) .+ 1.0f0
                    db = st.read_tensor(sf, "lg_al_descs1")::Matrix{Float32}
                    fam = NeuralFeatures.ALIKEDDescriptor()
                end
                fa_h = NeuralFeatures.Features(fam, ka, zeros(Float32, size(ka, 2)), da, (128, 160))
                fb_h = NeuralFeatures.Features(fam, kb, zeros(Float32, size(kb, 2)), db, (128, 160))
                fa_d = NeuralFeatures.Features(fam, CUDA.CuArray(ka), CUDA.zeros(Float32, size(ka, 2)), CUDA.CuArray(da), (128, 160))
                fb_d = NeuralFeatures.Features(fam, CUDA.CuArray(kb), CUDA.zeros(Float32, size(kb, 2)), CUDA.CuArray(db), (128, 160))

                for adaptive in (false, true)
                    prefix = (key === :superpoint ? "lg_sp_" : "lg_al_") * (adaptive ? "adapt_" : "full_")
                    spec = NeuralFeatures.LightGlue(
                        key;
                        depth_confidence = adaptive ? 0.95f0 : -1.0f0,
                        width_confidence = adaptive ? 0.99f0 : -1.0f0,
                    )
                    lg_fp32 = prepare(spec; context = ctx_fp32, checkpoint_path = ckpt)
                    m_dev = match_features(lg_fp32, fa_d, fb_d)
                    @test m_dev.indices_a isa CUDA.CuVector{Int32}
                    m_h = NeuralFeatures.to_host(m_dev)
                    @test m_h.indices_a == read_i32(prefix * "idx_a") .+ Int32(1)
                    @test m_h.indices_b == read_i32(prefix * "idx_b") .+ Int32(1)
                    @test isapprox(m_h.scores, st.read_tensor(sf, prefix * "scores")::Vector{Float32}; atol = 5f-4, rtol = 5f-4)

                    # Host Features staged onto GPU
                    m_from_host = NeuralFeatures.to_host(match_features(lg_fp32, fa_h, fb_h))
                    @test m_from_host.indices_a == m_h.indices_a

                    # MixedPrecision FP16/FP32
                    lg_mp = prepare(spec; context = ctx_mp, checkpoint_path = ckpt)
                    m_mp = NeuralFeatures.to_host(match_features(lg_mp, fa_d, fb_d))
                    @test m_mp.indices_a == m_h.indices_a
                    @test m_mp.indices_b == m_h.indices_b
                end
            end
        end

        @testset "FeaturePipeline(SuperPoint, LightGlue) CUDA End-to-End" begin
            img_a = st.read_tensor(sf, "sp_case1_img_a")::Array{Float32,4}
            img_b = st.read_tensor(sf, "sp_case1_img_b")::Array{Float32,4}
            it_a_dev = NeuralFeatures.ImageTensor(CUDA.CuArray(img_a), :WHCB)
            it_b_dev = NeuralFeatures.ImageTensor(CUDA.CuArray(img_b), :WHCB)

            pipe_spec = NeuralFeatures.FeaturePipeline(
                NeuralFeatures.SuperPoint(; max_keypoints = 2048, keypoint_threshold = 0.005f0, nms_radius = 4),
                NeuralFeatures.LightGlue(:superpoint; depth_confidence = 0.95f0, width_confidence = 0.99f0, filter_threshold = 0.1f0),
            )
            pipe_gpu = prepare(pipe_spec; context = ctx_fp32, checkpoint_path = (extractor = sp_ckpt, matcher = lg_sp_ckpt))
            cm_dev = match_images(pipe_gpu, it_a_dev, it_b_dev)
            @test cm_dev.keypoints_a isa CUDA.CuMatrix{Float32}
            cm = NeuralFeatures.to_host(cm_dev)
            pt_ia = Int.(read_i32("lg_sp_adapt_idx_a")) .+ 1
            pt_ib = Int.(read_i32("lg_sp_adapt_idx_b")) .+ 1
            pt_kpts_a = st.read_tensor(sf, "sp_case1_kpts_a")::Matrix{Float32}
            pt_kpts_b = st.read_tensor(sf, "sp_case1_kpts_b")::Matrix{Float32}
            @test size(cm.keypoints_a) == (2, length(pt_ia))
            @test maximum(abs.((cm.keypoints_a .- 1.0f0) .- pt_kpts_a[:, pt_ia])) < 1.0f-3
            @test maximum(abs.((cm.keypoints_b .- 1.0f0) .- pt_kpts_b[:, pt_ib])) < 1.0f-3

            ws_pipe = NeuralFeatures.workspace(pipe_gpu; height = 128, width = 160, batch = 1, max_keypoints_a = 64, max_keypoints_b = 64)
            cm2 = NeuralFeatures.to_host(NeuralFeatures.match_images!(ws_pipe, pipe_gpu, it_a_dev, it_b_dev))
            @test cm2.keypoints_a == cm.keypoints_a
            @test cm2.scores == cm.scores
        end

        sf = nothing
        GC.gc()
    end
end

@testset "ALIKED-N16 & FeaturePipeline(ALIKED, LightGlue) CUDA Parity (RTX 4070)" begin
    CUDA.allowscalar(false)
    dl_dir = joinpath(@__DIR__, "..", "fixtures", "downloads")
    al_ckpt = joinpath(dl_dir, "aliked_n16.safetensors")
    lg_al_ckpt = joinpath(dl_dir, "lightglue_aliked.safetensors")
    golden_path = joinpath(dl_dir, "phase2b_golden.safetensors")

    if !(isfile(al_ckpt) && isfile(lg_al_ckpt) && isfile(golden_path))
        _record_skip!("Phase 2B ALIKED CUDA parity", "local checkpoints or golden reference missing")
    else
        st = NeuralFeatures.SafeTensors
        sf = st.load_safetensors(golden_path)
        ctx_fp32 = NeuralFeatures.InferenceContext(NeuralFeatures.CUDABackend(; device = 0); precision = NeuralFeatures.FP32())
        ctx_mp = NeuralFeatures.InferenceContext(
            NeuralFeatures.CUDABackend(; device = 0);
            precision = NeuralFeatures.MixedPrecision(NeuralFeatures.FP16(), NeuralFeatures.FP32()),
        )

        @testset "ALIKED-N16 CUDA FP32, MixedPrecision & Zero-H2D" begin
            al_gpu = prepare(
                NeuralFeatures.ALIKED(; variant = :n16, max_keypoints = 4096, detection_threshold = 0.2f0);
                context = ctx_fp32,
                checkpoint_path = al_ckpt,
            )

            # Case 1: Grayscale (128x160)
            img_a = st.read_tensor(sf, "al_case1_img_a")::Array{Float32,4}
            it_a = NeuralFeatures.ImageTensor(img_a, :WHCB)
            it_a_dev = NeuralFeatures.ImageTensor(CUDA.CuArray(img_a), :WHCB)

            fa_dev = extract(al_gpu, it_a)
            @test fa_dev.keypoints isa CUDA.CuMatrix{Float32}
            @test fa_dev.descriptors isa CUDA.CuMatrix{Float32}
            fa = NeuralFeatures.to_host(fa_dev)
            pt_kpts1 = st.read_tensor(sf, "al_case1_kpts_a")::Matrix{Float32}
            pt_scores1 = st.read_tensor(sf, "al_case1_scores_a")::Vector{Float32}
            pt_descs1 = st.read_tensor(sf, "al_case1_descs_a")::Matrix{Float32}
            @test size(fa.keypoints) == size(pt_kpts1)
            @test maximum(abs.((fa.keypoints .- 1.0f0) .- pt_kpts1)) < 1.0f-3
            @test maximum(abs.(fa.scores .- pt_scores1)) < 2.0f-4
            @test isapprox(fa.descriptors, pt_descs1; atol = 5f-4, rtol = 5f-4)

            ws = NeuralFeatures.workspace(al_gpu; height = 128, width = 160, batch = 1)
            fa_dev_in = NeuralFeatures.to_host(NeuralFeatures.extract!(ws, al_gpu, it_a_dev))
            @test fa_dev_in.keypoints == fa.keypoints
            @test fa_dev_in.scores == fa.scores
            @test isapprox(fa_dev_in.descriptors, fa.descriptors; atol = 1f-5, rtol = 1f-5)

            # Case 2: Odd non-square RGB (137x195x3)
            img2_a = st.read_tensor(sf, "al_case2_img_a")::Array{Float32,4}
            fa2 = NeuralFeatures.to_host(extract(al_gpu, NeuralFeatures.ImageTensor(img2_a, :WHCB)))
            pt_kpts2 = st.read_tensor(sf, "al_case2_kpts_a")::Matrix{Float32}
            pt_descs2 = st.read_tensor(sf, "al_case2_descs_a")::Matrix{Float32}
            @test size(fa2.keypoints) == size(pt_kpts2)
            @test maximum(abs.((fa2.keypoints .- 1.0f0) .- pt_kpts2)) < 1.0f-3
            @test isapprox(fa2.descriptors, pt_descs2; atol = 5f-4, rtol = 5f-4)

            # Case 3: Flat constant (96x96) fallback threshold
            flat = st.read_tensor(sf, "al_case3_flat")::Array{Float32,4}
            fa3 = NeuralFeatures.to_host(extract(al_gpu, NeuralFeatures.ImageTensor(flat, :WHCB)))
            pt_kpts3 = st.read_tensor(sf, "al_case3_kpts")::Matrix{Float32}
            @test size(fa3.keypoints) == size(pt_kpts3)
            @test maximum(abs.((fa3.keypoints .- 1.0f0) .- pt_kpts3)) < 1.0f-3

            # MixedPrecision(FP16, FP32)
            al_mp = prepare(
                NeuralFeatures.ALIKED(; variant = :n16, max_keypoints = 4096, detection_threshold = 0.2f0);
                context = ctx_mp,
                checkpoint_path = al_ckpt,
            )
            fa_mp = NeuralFeatures.to_host(extract(al_mp, it_a_dev))
            @test size(fa_mp.keypoints, 2) >= round(Int, 0.9 * size(pt_kpts1, 2))
            @test maximum(abs.(fa_mp.scores)) <= 1.0f0
        end

        @testset "FeaturePipeline(ALIKED, LightGlue) Commercial-Safe CUDA End-to-End" begin
            img_a = st.read_tensor(sf, "al_case1_img_a")::Array{Float32,4}
            img_b = st.read_tensor(sf, "al_case1_img_b")::Array{Float32,4}
            it_a_dev = NeuralFeatures.ImageTensor(CUDA.CuArray(img_a), :WHCB)
            it_b_dev = NeuralFeatures.ImageTensor(CUDA.CuArray(img_b), :WHCB)

            pipe_spec = NeuralFeatures.FeaturePipeline(
                NeuralFeatures.ALIKED(; variant = :n16, max_keypoints = 4096, detection_threshold = 0.2f0),
                NeuralFeatures.LightGlue(:aliked; depth_confidence = 0.95f0, width_confidence = 0.99f0, filter_threshold = 0.1f0),
            )
            pipe_gpu = prepare(pipe_spec; context = ctx_fp32, checkpoint_path = (extractor = al_ckpt, matcher = lg_al_ckpt))
            cm_dev = match_images(pipe_gpu, it_a_dev, it_b_dev)
            @test cm_dev.keypoints_a isa CUDA.CuMatrix{Float32}
            cm = NeuralFeatures.to_host(cm_dev)
            pt_ia = Int.(st.read_tensor(sf, "al_case1_lg_idx_a")) .+ 1
            pt_ib = Int.(st.read_tensor(sf, "al_case1_lg_idx_b")) .+ 1
            pt_kpts_a = st.read_tensor(sf, "al_case1_kpts_a")::Matrix{Float32}
            pt_kpts_b = st.read_tensor(sf, "al_case1_kpts_b")::Matrix{Float32}
            pt_scores = st.read_tensor(sf, "al_case1_lg_scores")::Vector{Float32}
            @test size(cm.keypoints_a) == (2, length(pt_ia))
            @test maximum(abs.((cm.keypoints_a .- 1.0f0) .- pt_kpts_a[:, pt_ia])) < 1.0f-3
            @test maximum(abs.((cm.keypoints_b .- 1.0f0) .- pt_kpts_b[:, pt_ib])) < 1.0f-3
            @test isapprox(cm.scores, pt_scores; atol = 5f-4, rtol = 5f-4)

            ws_pipe = NeuralFeatures.workspace(pipe_gpu; height = 128, width = 160, batch = 1, max_keypoints_a = 128, max_keypoints_b = 128)
            cm2 = NeuralFeatures.to_host(NeuralFeatures.match_images!(ws_pipe, pipe_gpu, it_a_dev, it_b_dev))
            @test cm2.keypoints_a == cm.keypoints_a
            @test cm2.scores == cm.scores
        end

        sf = nothing
        GC.gc()
    end
end

include(joinpath(@__DIR__, "..", "loftr_ops.jl"))

@testset "LoFTR Outdoor CUDA Parity (RTX 4070)" begin
    CUDA.allowscalar(false)
    dl_dir = joinpath(@__DIR__, "..", "fixtures", "downloads")
    loftr_ckpt = joinpath(dl_dir, "loftr_outdoor.safetensors")
    golden_path = joinpath(dl_dir, "phase3a_golden.safetensors")

    if !(isfile(loftr_ckpt) && isfile(golden_path))
        _record_skip!("Phase 3A LoFTR CUDA parity", "local checkpoints or golden reference missing")
    else
        st = NeuralFeatures.SafeTensors
        sf = st.load_safetensors(golden_path)
        ctx_fp32 = NeuralFeatures.InferenceContext(NeuralFeatures.CUDABackend(; device = 0); precision = NeuralFeatures.FP32())
        ctx_mp = NeuralFeatures.InferenceContext(
            NeuralFeatures.CUDABackend(; device = 0);
            precision = NeuralFeatures.MixedPrecision(NeuralFeatures.FP16(), NeuralFeatures.FP32()),
        )

        loftr_gpu = prepare(
            NeuralFeatures.LoFTR(; variant = :outdoor, match_threshold = 0.2f0);
            context = ctx_fp32,
            checkpoint_path = loftr_ckpt,
        )

        # Case 1: Grayscale 128x160
        img1_a = st.read_tensor(sf, "loftr_case1_img_a")::Array{Float32,4}
        img1_b = st.read_tensor(sf, "loftr_case1_img_b")::Array{Float32,4}
        it1_a_dev = NeuralFeatures.ImageTensor(CUDA.CuArray(img1_a), :WHCB)
        it1_b_dev = NeuralFeatures.ImageTensor(CUDA.CuArray(img1_b), :WHCB)

        cm1_dev = match_images(loftr_gpu, NeuralFeatures.ImageTensor(img1_a, :WHCB), NeuralFeatures.ImageTensor(img1_b, :WHCB))
        @test cm1_dev.keypoints_a isa CUDA.CuMatrix{Float32}
        @test cm1_dev.keypoints_b isa CUDA.CuMatrix{Float32}
        @test cm1_dev.scores isa CUDA.CuVector{Float32}
        cm1 = NeuralFeatures.to_host(cm1_dev)
        pt_k0_1 = st.read_tensor(sf, "loftr_case1_mkpts0_f")::Matrix{Float32}
        pt_k1_1 = st.read_tensor(sf, "loftr_case1_mkpts1_f")::Matrix{Float32}
        pt_conf_1 = st.read_tensor(sf, "loftr_case1_mconf")::Vector{Float32}
        @test size(cm1.keypoints_a) == size(pt_k0_1)
        @test maximum(abs.((cm1.keypoints_a .- 1.0f0) .- pt_k0_1)) < 1.0f-4
        @test maximum(abs.((cm1.keypoints_b .- 1.0f0) .- pt_k1_1)) < 1.0f-3
        @test isapprox(cm1.scores, pt_conf_1; atol = 5f-4, rtol = 5f-4)

        ws1 = NeuralFeatures.workspace(loftr_gpu; height = 128, width = 160, batch = 1)
        cm1_zero = NeuralFeatures.to_host(NeuralFeatures.match_images!(ws1, loftr_gpu, it1_a_dev, it1_b_dev))
        @test cm1_zero.keypoints_a == cm1.keypoints_a
        @test isapprox(cm1_zero.keypoints_b, cm1.keypoints_b; atol = 1f-5, rtol = 1f-5)
        @test isapprox(cm1_zero.scores, cm1.scores; atol = 1f-5, rtol = 1f-5)

        # Case 2: Unequal non-square RGB (128x192 vs 160x128)
        img2_a = st.read_tensor(sf, "loftr_case2_img_a")::Array{Float32,4}
        img2_b = st.read_tensor(sf, "loftr_case2_img_b")::Array{Float32,4}
        cm2 = NeuralFeatures.to_host(match_images(loftr_gpu, NeuralFeatures.ImageTensor(img2_a, :WHCB), NeuralFeatures.ImageTensor(img2_b, :WHCB)))
        pt_k0_2 = st.read_tensor(sf, "loftr_case2_mkpts0_f")::Matrix{Float32}
        pt_k1_2 = st.read_tensor(sf, "loftr_case2_mkpts1_f")::Matrix{Float32}
        pt_conf_2 = st.read_tensor(sf, "loftr_case2_mconf")::Vector{Float32}
        @test size(cm2.keypoints_a) == size(pt_k0_2)
        @test maximum(abs.((cm2.keypoints_a .- 1.0f0) .- pt_k0_2)) < 1.0f-4
        @test maximum(abs.((cm2.keypoints_b .- 1.0f0) .- pt_k1_2)) < 1.0f-3
        @test isapprox(cm2.scores, pt_conf_2; atol = 5f-4, rtol = 5f-4)

        # Case 3: Flat constant (96x96) -> empty
        img3_a = st.read_tensor(sf, "loftr_case3_img_a")::Array{Float32,4}
        img3_b = st.read_tensor(sf, "loftr_case3_img_b")::Array{Float32,4}
        cm3 = NeuralFeatures.to_host(match_images(loftr_gpu, NeuralFeatures.ImageTensor(img3_a, :WHCB), NeuralFeatures.ImageTensor(img3_b, :WHCB)))
        @test size(cm3.keypoints_a) == (2, 0)
        @test size(cm3.keypoints_b) == (2, 0)
        @test isempty(cm3.scores)

        # MixedPrecision(FP16, FP32)
        loftr_mp = prepare(
            NeuralFeatures.LoFTR(; variant = :outdoor, match_threshold = 0.2f0);
            context = ctx_mp,
            checkpoint_path = loftr_ckpt,
        )
        cm1_mp = NeuralFeatures.to_host(match_images(loftr_mp, it1_a_dev, it1_b_dev))
        @test size(cm1_mp.keypoints_a, 2) >= round(Int, 0.9 * size(pt_k0_1, 2))
        @test maximum(abs.(cm1_mp.scores)) <= 1.0f0

        sf = nothing
        GC.gc()
    end
end

include(joinpath(@__DIR__, "..", "tiny_roma_ops.jl"))

@testset "TinyRoMa Outdoor CUDA Parity & DenseWarp (RTX 4070)" begin
    CUDA.allowscalar(false)
    dl_dir = joinpath(@__DIR__, "..", "fixtures", "downloads")
    tr_ckpt = joinpath(dl_dir, "tiny_roma_v1_outdoor.safetensors")
    golden_path = joinpath(dl_dir, "phase3b_golden.safetensors")

    if !(isfile(tr_ckpt) && isfile(golden_path))
        _record_skip!("Phase 3B TinyRoMa CUDA parity", "local checkpoints or golden reference missing")
    else
        st = NeuralFeatures.SafeTensors
        sf = st.load_safetensors(golden_path)
        ctx_fp32 = NeuralFeatures.InferenceContext(NeuralFeatures.CUDABackend(; device = 0); precision = NeuralFeatures.FP32())
        ctx_mp = NeuralFeatures.InferenceContext(
            NeuralFeatures.CUDABackend(; device = 0);
            precision = NeuralFeatures.MixedPrecision(NeuralFeatures.FP16(), NeuralFeatures.FP32()),
        )

        tr_gpu = prepare(
            NeuralFeatures.TinyRoMa(; variant = :outdoor, exact_softmax = false);
            context = ctx_fp32,
            checkpoint_path = tr_ckpt,
        )

        # Case 1: RGB 128x160
        img1_a = st.read_tensor(sf, "tiny_case1_img_a")::Array{Float32,4}
        img1_b = st.read_tensor(sf, "tiny_case1_img_b")::Array{Float32,4}
        it1_a_dev = NeuralFeatures.ImageTensor(CUDA.CuArray(img1_a), :WHCB)
        it1_b_dev = NeuralFeatures.ImageTensor(CUDA.CuArray(img1_b), :WHCB)

        dw1_dev = match_images(tr_gpu, NeuralFeatures.ImageTensor(img1_a, :WHCB), NeuralFeatures.ImageTensor(img1_b, :WHCB))
        @test dw1_dev.warp isa CUDA.CuArray{Float32,3}
        @test dw1_dev.confidence isa CUDA.CuMatrix{Float32}
        dw1 = NeuralFeatures.to_host(dw1_dev)
        pt_warp1 = st.read_tensor(sf, "tiny_case1_warp_px")::Array{Float32,3}
        pt_conf1 = st.read_tensor(sf, "tiny_case1_conf")::Matrix{Float32}
        @test maximum(abs.(dw1.warp .- pt_warp1)) < 1.0f-2
        @test maximum(abs.(dw1.confidence .- pt_conf1)) < 5.0f-4

        ws1 = NeuralFeatures.workspace(tr_gpu; height = 128, width = 160, batch = 1)
        dw1_zero_dev = NeuralFeatures.match_images!(ws1, tr_gpu, it1_a_dev, it1_b_dev)
        dw1_zero = NeuralFeatures.to_host(dw1_zero_dev)
        @test isapprox(dw1_zero.warp, dw1.warp; atol = 1f-5, rtol = 1f-5)
        @test isapprox(dw1_zero.confidence, dw1.confidence; atol = 1f-5, rtol = 1f-5)

        cm1_dev = NeuralFeatures.sample_matches(dw1_zero_dev; num_samples = 500, threshold = 0.05f0)
        @test cm1_dev.keypoints_a isa CUDA.CuMatrix{Float32}
        cm1_h = NeuralFeatures.to_host(cm1_dev)
        cm1_cpu = NeuralFeatures.sample_matches(dw1_zero; num_samples = 500, threshold = 0.05f0)
        @test cm1_h.keypoints_a == cm1_cpu.keypoints_a
        @test cm1_h.keypoints_b == cm1_cpu.keypoints_b
        @test cm1_h.scores == cm1_cpu.scores

        # Case 2: Unequal non-32-divisible RGB (137x195 vs 150x140)
        img2_a = st.read_tensor(sf, "tiny_case2_img_a")::Array{Float32,4}
        img2_b = st.read_tensor(sf, "tiny_case2_img_b")::Array{Float32,4}
        dw2 = NeuralFeatures.to_host(match_images(tr_gpu, NeuralFeatures.ImageTensor(img2_a, :WHCB), NeuralFeatures.ImageTensor(img2_b, :WHCB)))
        pt_warp2 = st.read_tensor(sf, "tiny_case2_warp_px")::Array{Float32,3}
        pt_conf2 = st.read_tensor(sf, "tiny_case2_conf")::Matrix{Float32}
        @test maximum(abs.(dw2.warp .- pt_warp2)) < 1.0f-2
        @test maximum(abs.(dw2.confidence .- pt_conf2)) < 5.0f-4

        # Case 3: exact_softmax = true
        tr_exact_gpu = prepare(
            NeuralFeatures.TinyRoMa(; variant = :outdoor, exact_softmax = true);
            context = ctx_fp32,
            checkpoint_path = tr_ckpt,
        )
        dw3 = NeuralFeatures.to_host(match_images(tr_exact_gpu, it1_a_dev, it1_b_dev))
        pt_warp3 = st.read_tensor(sf, "tiny_case3_warp_px")::Array{Float32,3}
        pt_conf3 = st.read_tensor(sf, "tiny_case3_conf")::Matrix{Float32}
        @test maximum(abs.(dw3.warp .- pt_warp3)) < 5.0f-2
        @test maximum(abs.(dw3.confidence .- pt_conf3)) < 5.0f-4

        # MixedPrecision(FP16, FP32)
        tr_mp = prepare(
            NeuralFeatures.TinyRoMa(; variant = :outdoor, exact_softmax = false);
            context = ctx_mp,
            checkpoint_path = tr_ckpt,
        )
        dw1_mp = NeuralFeatures.to_host(match_images(tr_mp, it1_a_dev, it1_b_dev))
        @test all(isfinite, dw1_mp.warp) && all(isfinite, dw1_mp.confidence)
        @test all(c -> 0.0f0 <= c <= 1.0f0, dw1_mp.confidence)
        @test sum(abs, dw1_mp.confidence .- pt_conf1) / length(pt_conf1) < 2.0f-2
        @test sum(abs, dw1_mp.warp .- pt_warp1) / length(pt_warp1) < 3.0f0

        sf = nothing
        GC.gc()
    end
end

include(joinpath(@__DIR__, "..", "roma_ops.jl"))

@noinline function _cuda_test_roma_case1(sf, roma_ckpt, ctx_fp32)
    st = NeuralFeatures.SafeTensors
    roma_c = prepare(
        NeuralFeatures.RoMa(; variant = :outdoor, coarse_size = (112, 140), upsample_size = (160, 200), upsample = false);
        context = ctx_fp32,
        checkpoint_path = roma_ckpt,
    )
    img1_a = st.read_tensor(sf, "roma_case1_img_a")::Array{Float32,4}
    img1_b = st.read_tensor(sf, "roma_case1_img_b")::Array{Float32,4}
    it1_a_dev = NeuralFeatures.ImageTensor(CUDA.CuArray(img1_a), :WHCB)
    it1_b_dev = NeuralFeatures.ImageTensor(CUDA.CuArray(img1_b), :WHCB)

    dw1_dev = match_images(roma_c, NeuralFeatures.ImageTensor(img1_a, :WHCB), NeuralFeatures.ImageTensor(img1_b, :WHCB))
    @test dw1_dev.warp isa CUDA.CuArray{Float32,3}
    @test dw1_dev.confidence isa CUDA.CuMatrix{Float32}
    dw1 = NeuralFeatures.to_host(dw1_dev)
    pt_warp1 = st.read_tensor(sf, "roma_case1_warp_px")::Array{Float32,3}
    pt_conf1 = st.read_tensor(sf, "roma_case1_conf")::Matrix{Float32}
    @test maximum(abs.(dw1.warp .- pt_warp1)) < 5.0f-2
    @test maximum(abs.(dw1.confidence .- pt_conf1)) < 1.0f-3

    ws1 = NeuralFeatures.workspace(roma_c; height = 112, width = 140, batch = 1)
    dw1_zero_dev = NeuralFeatures.match_images!(ws1, roma_c, it1_a_dev, it1_b_dev)
    dw1_zero = NeuralFeatures.to_host(dw1_zero_dev)
    @test isapprox(dw1_zero.warp, dw1.warp; atol = 1f-5, rtol = 1f-5)
    @test isapprox(dw1_zero.confidence, dw1.confidence; atol = 1f-5, rtol = 1f-5)

    cm1_dev = NeuralFeatures.sample_matches(dw1_zero_dev; num_samples = 500, threshold = 0.05f0)
    @test cm1_dev.keypoints_a isa CUDA.CuMatrix{Float32}
    cm1_h = NeuralFeatures.to_host(cm1_dev)
    cm1_cpu = NeuralFeatures.sample_matches(dw1_zero; num_samples = 500, threshold = 0.05f0)
    @test cm1_h.keypoints_a == cm1_cpu.keypoints_a
    @test cm1_h.keypoints_b == cm1_cpu.keypoints_b
    @test cm1_h.scores == cm1_cpu.scores
    return nothing
end

@noinline function _cuda_test_roma_case2(sf, roma_ckpt, ctx_fp32)
    st = NeuralFeatures.SafeTensors
    roma_u = prepare(
        NeuralFeatures.RoMa(; variant = :outdoor, coarse_size = (112, 140), upsample_size = (160, 200), upsample = true);
        context = ctx_fp32,
        checkpoint_path = roma_ckpt,
    )
    img2_a = st.read_tensor(sf, "roma_case2_img_a")::Array{Float32,4}
    img2_b = st.read_tensor(sf, "roma_case2_img_b")::Array{Float32,4}
    dw2 = NeuralFeatures.to_host(match_images(roma_u, NeuralFeatures.ImageTensor(img2_a, :WHCB), NeuralFeatures.ImageTensor(img2_b, :WHCB)))
    pt_warp2 = st.read_tensor(sf, "roma_case2_warp_px")::Array{Float32,3}
    pt_conf2 = st.read_tensor(sf, "roma_case2_conf")::Matrix{Float32}
    @test maximum(abs.(dw2.warp .- pt_warp2)) < 5.0f-2
    @test maximum(abs.(dw2.confidence .- pt_conf2)) < 1.0f-3
    return nothing
end

@noinline function _cuda_test_roma_mp_case1(sf, roma_ckpt, ctx_mp)
    st = NeuralFeatures.SafeTensors
    img1_a = st.read_tensor(sf, "roma_case1_img_a")::Array{Float32,4}
    img1_b = st.read_tensor(sf, "roma_case1_img_b")::Array{Float32,4}
    pt_warp1 = st.read_tensor(sf, "roma_case1_warp_px")::Array{Float32,3}
    pt_conf1 = st.read_tensor(sf, "roma_case1_conf")::Matrix{Float32}
    roma_mp_c = prepare(
        NeuralFeatures.RoMa(; variant = :outdoor, coarse_size = (112, 140), upsample_size = (160, 200), upsample = false);
        context = ctx_mp,
        checkpoint_path = roma_ckpt,
    )
    dw1_mp = NeuralFeatures.to_host(match_images(roma_mp_c, NeuralFeatures.ImageTensor(CUDA.CuArray(img1_a), :WHCB), NeuralFeatures.ImageTensor(CUDA.CuArray(img1_b), :WHCB)))
    @test all(isfinite, dw1_mp.warp) && all(isfinite, dw1_mp.confidence)
    @test all(c -> 0.0f0 <= c <= 1.0f0, dw1_mp.confidence)
    @test sum(abs, dw1_mp.confidence .- pt_conf1) / length(pt_conf1) < 2.0f-2
    @test sum(abs, dw1_mp.warp .- pt_warp1) / length(pt_warp1) < 3.0f0
    return nothing
end

@noinline function _cuda_test_roma_default(roma_ckpt, ctx, max_pool_bytes::Int)
    it_def_a = NeuralFeatures.ImageTensor(CUDA.CuArray(zeros(Float32, 640, 480, 3, 1)), :WHCB)
    it_def_b = NeuralFeatures.ImageTensor(CUDA.CuArray(zeros(Float32, 640, 480, 3, 1)), :WHCB)
    roma_def = prepare(NeuralFeatures.RoMa(; variant = :outdoor); context = ctx, checkpoint_path = roma_ckpt)
    ws_def = NeuralFeatures.workspace(roma_def; height = 480, width = 640, batch = 1)
    dw_def = NeuralFeatures.match_images!(ws_def, roma_def, it_def_a, it_def_b)
    CUDA.synchronize()
    @test size(dw_def.warp) == (2, 864, 864)
    @test all(isfinite, dw_def.confidence)
    @test CUDA.used_memory() < max_pool_bytes
    return nothing
end

@testset "Full RoMa Outdoor CUDA Parity, MixedPrecision & 8GB Memory Budget (RTX 4070)" begin
    CUDA.allowscalar(false)
    dl_dir = joinpath(@__DIR__, "..", "fixtures", "downloads")
    roma_ckpt = joinpath(dl_dir, "roma_outdoor.safetensors")
    golden_path = joinpath(dl_dir, "phase3c_golden.safetensors")

    if !(isfile(roma_ckpt) && isfile(golden_path))
        _record_skip!("Phase 3C Full RoMa CUDA parity", "local checkpoints or golden reference missing")
    else
        GC.gc(true)
        CUDA.reclaim()
        st = NeuralFeatures.SafeTensors
        sf = st.load_safetensors(golden_path)
        ctx_fp32 = NeuralFeatures.InferenceContext(NeuralFeatures.CUDABackend(; device = 0); precision = NeuralFeatures.FP32())
        ctx_mp = NeuralFeatures.InferenceContext(
            NeuralFeatures.CUDABackend(; device = 0);
            precision = NeuralFeatures.MixedPrecision(NeuralFeatures.FP16(), NeuralFeatures.FP32()),
        )

        _cuda_test_roma_case1(sf, roma_ckpt, ctx_fp32)
        GC.gc(true); CUDA.reclaim()

        _cuda_test_roma_case2(sf, roma_ckpt, ctx_fp32)
        GC.gc(true); CUDA.reclaim()

        _cuda_test_roma_default(roma_ckpt, ctx_fp32, 4 * 1024^3)
        GC.gc(true); CUDA.reclaim()

        _cuda_test_roma_mp_case1(sf, roma_ckpt, ctx_mp)
        GC.gc(true); CUDA.reclaim()

        _cuda_test_roma_default(roma_ckpt, ctx_mp, 3 * 1024^3)
        sf = nothing
        GC.gc(true); CUDA.reclaim()
    end
end

@noinline function _cuda_test_geometry()
    a = Float32[3 14 9 1 7 2 15 5; 2 6 12 14 9 5 2 15]
    b = a .+ Float32[1, 2]
    b[:, end] .= (12, 3)
    scores = Float32.(1:8) ./ 8
    host = NeuralFeatures.CoordinateMatches(a, b, scores)
    gpu = NeuralFeatures.CoordinateMatches(CuArray(a), CuArray(b), CuArray(scores))
    opts = (model=:homography, image_size_a=(16, 16), threshold=0.1, grid=(4, 4))
    expected = NeuralFeatures.verify_matches(host; opts...)
    res = NeuralFeatures.verify_matches(gpu; opts...)
    @test res.inliers == expected.inliers == [true,true,true,true,true,true,true,false]
    @test res.matrix == expected.matrix && res.coverage == expected.coverage
    @test NeuralFeatures.spatial_coverage(gpu.keypoints_a, CuArray(res.inliers), (16, 16)) ==
        NeuralFeatures.spatial_coverage(a, res.inliers, (16, 16))
    filtered = NeuralFeatures.filter_inliers(gpu, res)
    @test filtered.keypoints_a isa CuMatrix{Float32}
    @test filtered.keypoints_b isa CuMatrix{Float32}
    @test filtered.scores isa CuVector{Float32}
    on_host = NeuralFeatures.to_host(filtered)
    @test on_host.keypoints_a == a[:, 1:7] && on_host.keypoints_b == b[:, 1:7] && on_host.scores == scores[1:7]

    empty = NeuralFeatures.GeometricVerification(:homography, zeros(3, 3), fill(false, 8), 0, 0f0, 0f0)
    none = NeuralFeatures.filter_inliers(gpu, empty)
    @test size(none.keypoints_a) == size(none.keypoints_b) == (2, 0)
    @test none.scores isa CuVector{Float32} && isempty(none.scores)
    return nothing
end

@noinline function _cuda_test_adaptive(xfeat_path, tiny_path, golden)
    st = NeuralFeatures.SafeTensors
    sf = st.load_safetensors(golden)
    input = st.read_tensor(sf, "case1_img_a")::Array{Float32,4}
    img = NeuralFeatures.ImageTensor(CuArray(input), :WHCB)
    w, h = size(input, 1), size(input, 2)
    ctx = NeuralFeatures.InferenceContext(NeuralFeatures.CUDABackend())
    star = prepare(NeuralFeatures.XFeatStar(); context=ctx, checkpoint_path=xfeat_path)
    tiny = prepare(NeuralFeatures.TinyRoMa(); context=ctx, checkpoint_path=tiny_path)
    expected = NeuralFeatures.to_host(match_images(star, img, img))
    v = NeuralFeatures.verify_matches(expected; model=:homography, image_size_a=(h, w))
    @test v.num_inliers >= 8 && v.coverage >= 0.05f0
    cascade = prepare(star, tiny; geometry=:homography, min_inliers=8, min_coverage=0.05f0, dense_samples=30)
    actual_gpu = @inferred match_images(cascade, img, img)
    @test actual_gpu.keypoints_a isa CuMatrix{Float32} && actual_gpu.scores isa CuVector{Float32}
    actual = NeuralFeatures.to_host(actual_gpu)
    @test actual.keypoints_a ≈ expected.keypoints_a && actual.keypoints_b ≈ expected.keypoints_b && actual.scores ≈ expected.scores

    forced = prepare(star, tiny; geometry=:homography, min_inliers=100_000, dense_samples=30)
    ws = NeuralFeatures.workspace(forced; height=h, width=w)
    sampled_gpu = @inferred NeuralFeatures.match_images!(ws, forced, img, img)
    @test sampled_gpu.keypoints_b isa CuMatrix{Float32} && sampled_gpu.scores isa CuVector{Float32}
    sampled = NeuralFeatures.to_host(sampled_gpu)
    fallback = NeuralFeatures.to_host(NeuralFeatures.sample_matches(match_images(tiny, img, img); num_samples=30))
    @test length(sampled.scores) == 30
    @test sampled.keypoints_a ≈ fallback.keypoints_a && sampled.keypoints_b ≈ fallback.keypoints_b && sampled.scores ≈ fallback.scores
    return nothing
end

@testset "CUDA geometry and AdaptivePipeline" begin
    CUDA.allowscalar(false)
    _cuda_test_geometry()
    GC.gc(true); CUDA.reclaim()
    dl = joinpath(@__DIR__, "..", "fixtures", "downloads")
    xfeat, tiny, golden = joinpath.(Ref(dl), ("xfeat.safetensors", "tiny_roma_v1_outdoor.safetensors", "xfeat_golden.safetensors"))
    if all(isfile, (xfeat, tiny, golden))
        _cuda_test_adaptive(xfeat, tiny, golden)
        GC.gc(true); CUDA.reclaim()
    else
        _record_skip!("CUDA adaptive parity", "XFeat, TinyRoMa or golden reference missing")
    end
end

@noinline function _cuda_phase5_cache_check(model, a, b, device_a, device_b)
    ea = @inferred NeuralFeatures.encode_image(model, device_a)
    eb = NeuralFeatures.encode_image(model, device_b)
    result = NeuralFeatures.match_encoded(model, ea, eb)
    expected = NeuralFeatures.to_host(match_images(model, a, b))
    if result isa NeuralFeatures.DenseWarp
        @test result.warp isa CuArray && result.confidence isa CuMatrix
    else
        @test result.keypoints_a isa CuMatrix && result.keypoints_b isa CuMatrix && result.scores isa CuVector
    end
    _cuda_phase5_compare(NeuralFeatures.to_host(result), expected)
    cache = NeuralFeatures.FeatureCache(model; max_entries=2)
    @test NeuralFeatures.encode_image(cache, :a, device_a).image_size == size(a)
    NeuralFeatures.encode_image(cache, :b, device_b)
    many = NeuralFeatures.match_many(cache, :a, nothing, [:b, :b], [device_b, device_b])
    @test length(many) == 2 && (cache.hits, cache.misses) == (3, 2)
    _cuda_phase5_compare(NeuralFeatures.to_host(many[1]), expected)
    _cuda_phase5_compare(NeuralFeatures.to_host(many[2]), expected)
    return nothing
end

function _cuda_phase5_compare(actual::NeuralFeatures.CoordinateMatches, expected::NeuralFeatures.CoordinateMatches)
    @test actual.keypoints_a ≈ expected.keypoints_a atol=3f-5 rtol=1f-6
    @test actual.keypoints_b ≈ expected.keypoints_b atol=3f-5 rtol=1f-6
    @test actual.scores ≈ expected.scores atol=3f-5 rtol=1f-6
end

function _cuda_phase5_compare(actual::NeuralFeatures.DenseWarp, expected::NeuralFeatures.DenseWarp)
    @test actual.size_a == expected.size_a && actual.size_b == expected.size_b
    @test actual.warp ≈ expected.warp atol=3f-5 rtol=1f-6
    @test actual.confidence ≈ expected.confidence atol=3f-5 rtol=1f-6
end

@noinline function _cuda_phase5_models(spec, paths, ctx, a, b)
    model = prepare(spec; checkpoint_path=paths, context=ctx)
    # Exercise device input conversion from a layout other than WHCB.
    da = NeuralFeatures.ImageTensor(CuArray(a), :HW)
    db = NeuralFeatures.ImageTensor(CuArray(b), :HW)
    _cuda_phase5_cache_check(model, a, b, da, db)
    if spec isa NeuralFeatures.XFeatStar
        multiscale = prepare(model; scales=(1.0, 0.75), flip_horizontal=true, max_matches=25)
        ws = NeuralFeatures.workspace(multiscale; height=size(a, 1), width=size(a, 2))
        result = @inferred NeuralFeatures.match_images!(ws, multiscale, da, db)
        @test result.keypoints_a isa CuMatrix && result.scores isa CuVector
        @test 0 < length(result.scores) <= 25 && issorted(Array(result.scores); rev=true)
        _cuda_phase5_compare(NeuralFeatures.to_host(result), NeuralFeatures.to_host(match_images(multiscale, a, b)))
        many = NeuralFeatures.match_many(model, da, [db])
        @test only(many).scores isa CuVector
    elseif spec isa NeuralFeatures.TinyRoMa
        multiscale = prepare(model; scales=(0.85, 1.15), max_matches=20, dense_samples=26)
        result = @inferred match_images(multiscale, da, db)
        @test result.keypoints_a isa CuMatrix && length(result.scores) == 20
    end
    return nothing
end

@noinline function _cuda_phase5_feature_cascade(paths, ctx, a, b)
    star = prepare(NeuralFeatures.XFeatStar(; top_k=256); checkpoint_path=paths.xfeat, context=ctx)
    pipeline = prepare(NeuralFeatures.FeaturePipeline(NeuralFeatures.ALIKED(; max_keypoints=128), NeuralFeatures.LightGlue(:aliked));
                       checkpoint_path=(extractor=paths.aliked, matcher=paths.glue), context=ctx)
    cascade = prepare(star, pipeline; min_inliers=100_000)
    result = @inferred match_images(cascade, a, b)
    @test result.keypoints_a isa CuMatrix && result.scores isa CuVector
    _cuda_phase5_compare(NeuralFeatures.to_host(result), NeuralFeatures.to_host(match_images(pipeline, a, b)))
    return nothing
end

@noinline function _cuda_phase5_pose()
    a = Float32[1 1 2 4 3 2 5 7; 2 4 1 3 5 4 2 6]
    b = a .+ Float32[1, 0]
    cm = NeuralFeatures.CoordinateMatches(CuArray(a), CuArray(b), CUDA.ones(Float32, size(a, 2)))
    f = [0.0 0 0; 0 0 -1; 0 1 0]
    k = Matrix{Float64}(NeuralFeatures.LinearAlgebra.I, 3, 3)
    v = NeuralFeatures.GeometricVerification(:fundamental, f, fill(true, 8), 8, 1f0, 0f0)
    p = NeuralFeatures.recover_pose(v, cm, k, k)
    @test p.num_inliers == 8 && p.t[1] > 0
    @test p.R ≈ k
    return nothing
end

@testset "Phase 5 CUDA multi-scale, pose and backbone caching" begin
    CUDA.allowscalar(false)
    _cuda_phase5_pose()
    dl = joinpath(@__DIR__, "..", "fixtures", "downloads")
    mode = lowercase(get(ENV, "NEURALFEATURES_ARTIFACT_TESTS", ""))
    mode in ("", "light", "full") || error("Invalid CUDA artifact test mode: $mode")
    function test_checkpoint(id, file)
        if mode == "full" || (mode == "light" && id in (:xfeat, :aliked_n16, :lightglue_aliked))
            return NeuralFeatures.resolve_checkpoint(NeuralFeatures.checkpoint_info(id))
        end
        return joinpath(dl, file)
    end
    paths = (xfeat=test_checkpoint(:xfeat, "xfeat.safetensors"),
             tiny=test_checkpoint(:tiny_roma, "tiny_roma_v1_outdoor.safetensors"),
             loftr=test_checkpoint(:loftr_outdoor, "loftr_outdoor.safetensors"),
             aliked=test_checkpoint(:aliked_n16, "aliked_n16.safetensors"),
             glue=test_checkpoint(:lightglue_aliked, "lightglue_aliked.safetensors"),
             roma=test_checkpoint(:roma_outdoor, "roma_outdoor.safetensors"))
    ctx = NeuralFeatures.InferenceContext(NeuralFeatures.CUDABackend())
    mixed = NeuralFeatures.InferenceContext(NeuralFeatures.CUDABackend(); precision=NeuralFeatures.MixedPrecision())
    a = Float32[mod((29x + 17y)^2 + 7x*y, 251) / 250 for y in 1:64, x in 1:80]
    b = circshift(a, (0, 8))
    if mode == "full"
        @testset "LightGlue SuperPoint CUDA artifact inference" begin
            # Synthetic descriptors avoid downloading the restricted extractor.
            checkpoint = test_checkpoint(:lightglue_superpoint, "lightglue_superpoint.safetensors")
            lg = prepare(NeuralFeatures.LightGlue(:superpoint); context=ctx, checkpoint_path=checkpoint)
            d = Float32[sin(0.17 * i * j) for i in 1:256, j in 1:4]
            d ./= sqrt.(sum(abs2, d; dims=1))
            f = NeuralFeatures.Features(NeuralFeatures.SuperPointDescriptor(),
                Float32[12 28 40 60; 12 22 35 46], ones(Float32, 4), d, size(a))
            matches = match_features(lg, f, f)
            @test matches.scores isa CuVector{Float32}
            @test !isempty(matches.scores) && all(isfinite, matches.scores)
        end
    end
    for (name, spec, path, run_ctx) in (
        ("XFeatStar", NeuralFeatures.XFeatStar(; top_k=512, confidence_threshold=0.12), paths.xfeat, ctx),
        ("LoFTR", NeuralFeatures.LoFTR(), paths.loftr, ctx),
        ("TinyRoMa", NeuralFeatures.TinyRoMa(), paths.tiny, mixed),
        ("RoMa FP32", NeuralFeatures.RoMa(; coarse_size=(56, 56), upsample_size=(64, 64)), paths.roma, ctx),
        ("RoMa mixed", NeuralFeatures.RoMa(; coarse_size=(56, 56), upsample=false), paths.roma, mixed),
    )
        if isfile(path)
            @testset "$name cached inference" begin
                _cuda_phase5_models(spec, path, run_ctx, a, b)
            end
            GC.gc(true); CUDA.reclaim()
        end
    end
    if isfile(paths.aliked) && isfile(paths.glue)
        spec = NeuralFeatures.FeaturePipeline(NeuralFeatures.ALIKED(; max_keypoints=128), NeuralFeatures.LightGlue(:aliked))
        _cuda_phase5_models(spec, (extractor=paths.aliked, matcher=paths.glue), ctx, a, b)
        GC.gc(true); CUDA.reclaim()
        if isfile(paths.xfeat)
            _cuda_phase5_feature_cascade(paths, ctx, a, b)
            tex_a = Float32[
                0.5f0 + 0.45f0 * sin(0.25f0 * r) * cos(0.30f0 * c)
                for r in 1:128, c in 1:160
            ]
            tex_b = circshift(tex_a, (2, 3))
            @testset "v0.1.1 CUDA XFeatStar top_k" begin
                for ms in (true, false), k in (1, 2, 4, 5)
                    pstar = NeuralFeatures.prepare(
                        NeuralFeatures.XFeatStar(; top_k=k, multiscale=ms);
                        context=ctx, checkpoint_path=paths.xfeat,
                    )
                    enc = NeuralFeatures.encode_image(pstar, tex_a)
                    @test size(enc.data.keypoints, 2) <= k
                    @test size(enc.data.descriptors, 2) <= k
                    @test length(enc.data.scales) <= k
                    res = NeuralFeatures.match_images(pstar, tex_a, tex_b)
                    @test length(res.scores) <= k
                    @test size(res.keypoints_a, 2) <= k
                    @test size(res.keypoints_b, 2) <= k
                end
            end
            GC.gc(true); CUDA.reclaim()
        end

        @testset "v0.1.2 CUDA input dispatch & MNN pipelines" begin
            if isfile(paths.xfeat)
                xf_cuda = NeuralFeatures.prepare(NeuralFeatures.XFeat(; top_k=256); context=ctx, checkpoint_path=paths.xfeat)
                xfs_cuda = NeuralFeatures.prepare(
                    NeuralFeatures.XFeatStar(; top_k=256, confidence_threshold=0.12);
                    context=ctx, checkpoint_path=paths.xfeat,
                )
                ga = CUDA.CuArray(a)
                gb = CUDA.CuArray(b)
                ga_u8 = CUDA.CuArray(round.(UInt8, clamp.(a, 0f0, 1f0) .* 255f0))
                gb_u8 = CUDA.CuArray(round.(UInt8, clamp.(b, 0f0, 1f0) .* 255f0))

                fa_gpu = NeuralFeatures.extract(xf_cuda, ga)
                fa_host = NeuralFeatures.extract(xf_cuda, a)
                @test Array(fa_gpu.keypoints) == Array(fa_host.keypoints)
                @test Array(fa_gpu.descriptors) == Array(fa_host.descriptors)
                @test !isempty(NeuralFeatures.extract(xf_cuda, ga_u8).scores)

                res_gpu = NeuralFeatures.match_images(xfs_cuda, ga, gb)
                res_host = NeuralFeatures.match_images(xfs_cuda, a, b)
                @test Array(res_gpu.keypoints_a) == Array(res_host.keypoints_a)
                @test Array(res_gpu.keypoints_b) == Array(res_host.keypoints_b)
                @test Array(res_gpu.scores) == Array(res_host.scores)
                res_enc = NeuralFeatures.match_encoded(
                    xfs_cuda, NeuralFeatures.encode_image(xfs_cuda, ga), NeuralFeatures.encode_image(xfs_cuda, gb),
                )
                @test Array(res_enc.scores) == Array(res_gpu.scores)
                @test !isempty(NeuralFeatures.match_images(xfs_cuda, ga_u8, gb_u8).scores)

                host_whcb = permutedims(cat(a, b; dims=4), (2, 1, 3, 4))
                host_view_a = NeuralFeatures.ImageTensor(view(host_whcb, :, :, :, 1:1), :WHCB)
                host_view_b = NeuralFeatures.ImageTensor(view(host_whcb, :, :, :, 2:2), :WHCB)
                @test Array(NeuralFeatures.extract(xf_cuda, host_view_a).keypoints) == Array(fa_host.keypoints)
                @test Array(NeuralFeatures.match_images(xfs_cuda, host_view_a, host_view_b).scores) == Array(res_host.scores)

                cu_whcb = CUDA.CuArray(host_whcb)
                cu_view_a = NeuralFeatures.ImageTensor(view(cu_whcb, :, :, :, 1:1), :WHCB)
                cu_view_b = NeuralFeatures.ImageTensor(view(cu_whcb, :, :, :, 2:2), :WHCB)
                @test Array(NeuralFeatures.match_images(xfs_cuda, cu_view_a, cu_view_b).scores) == Array(res_host.scores)

                cu_hwc_a = NeuralFeatures.ImageTensor(CUDA.CuArray(repeat(a, 1, 1, 3)), :HWC)
                cu_hwc_b = NeuralFeatures.ImageTensor(CUDA.CuArray(repeat(b, 1, 1, 3)), :HWC)
                @test !isempty(NeuralFeatures.match_images(xfs_cuda, cu_hwc_a, cu_hwc_b).scores)
            end

            if isfile(paths.aliked)
                al_mnn = NeuralFeatures.prepare(
                    NeuralFeatures.FeaturePipeline(NeuralFeatures.ALIKED(; max_keypoints=128), NeuralFeatures.MutualNearestNeighbors());
                    context=ctx, checkpoint_path=(extractor=paths.aliked,),
                )
                al_cm = NeuralFeatures.match_images(al_mnn, a, b)
                al_enc = NeuralFeatures.match_encoded(al_mnn, NeuralFeatures.encode_image(al_mnn, a), NeuralFeatures.encode_image(al_mnn, b))
                @test !isempty(al_cm.scores)
                @test Array(al_enc.scores) == Array(al_cm.scores)
            end

            sp_path = joinpath(dl, "superpoint.safetensors")
            if isfile(sp_path)
                sq_a = Float32[(((x ÷ 12) + (y ÷ 12)) % 2 == 0 ? 0.9f0 : 0.1f0) for y in 1:128, x in 1:160]
                sq_b = circshift(sq_a, (0, 8))
                sp_mnn = NeuralFeatures.prepare(
                    NeuralFeatures.FeaturePipeline(NeuralFeatures.SuperPoint(; max_keypoints=128), NeuralFeatures.MutualNearestNeighbors());
                    context=ctx, checkpoint_path=(extractor=sp_path,),
                )
                sp_cm = NeuralFeatures.match_images(sp_mnn, sq_a, sq_b)
                sp_enc = NeuralFeatures.match_encoded(sp_mnn, NeuralFeatures.encode_image(sp_mnn, sq_a), NeuralFeatures.encode_image(sp_mnn, sq_b))
                @test !isempty(sp_cm.scores)
                @test Array(sp_enc.scores) == Array(sp_cm.scores)
            end

            fa_al_gpu = NeuralFeatures.Features(
                NeuralFeatures.ALIKEDDescriptor(), CUDA.zeros(Float32, 2, 2), CUDA.ones(Float32, 2), CUDA.zeros(Float32, 128, 2), (64, 64),
            )
            fb_sp_gpu = NeuralFeatures.Features(
                NeuralFeatures.SuperPointDescriptor(), CUDA.zeros(Float32, 2, 2), CUDA.ones(Float32, 2), CUDA.zeros(Float32, 256, 2), (64, 64),
            )
            @test_throws ArgumentError NeuralFeatures.match_features(NeuralFeatures.MutualNearestNeighbors(), fa_al_gpu, fb_sp_gpu)
            GC.gc(true); CUDA.reclaim()
        end

        @testset "v0.2.0 CUDA XFeatStarWorkspace Reuse & Lease" begin
            if isfile(paths.xfeat)
                ga = CUDA.CuArray(a)
                gb = CUDA.CuArray(b)
                host_whcb = permutedims(cat(a, b; dims=4), (2, 1, 3, 4))
                host_view_a = NeuralFeatures.ImageTensor(view(host_whcb, :, :, :, 1:1), :WHCB)
                host_view_b = NeuralFeatures.ImageTensor(view(host_whcb, :, :, :, 2:2), :WHCB)

                for ms in (true, false)
                    m = NeuralFeatures.prepare(
                        NeuralFeatures.XFeatStar(; top_k=256, multiscale=ms, confidence_threshold=0.12);
                        context=ctx, checkpoint_path=paths.xfeat,
                    )
                    ws = NeuralFeatures.workspace(m; height=size(a, 1), width=size(a, 2))
                    if ms
                        @test_throws ArgumentError NeuralFeatures.workspace(m; height=53, width=80)
                    end
                    @test typeof(ws).name.name === :XFeatStarCUDAWorkspace

                    ref = NeuralFeatures.match_images(m, a, b)
                    for (ia, ib) in ((a, b), (ga, gb), (host_view_a, host_view_b))
                        got = NeuralFeatures.match_images!(ws, m, ia, ib)
                        @test Array(got.keypoints_a) == Array(ref.keypoints_a)
                        @test Array(got.keypoints_b) == Array(ref.keypoints_b)
                        @test Array(got.scores) == Array(ref.scores)
                    end

                    @test_throws DimensionMismatch NeuralFeatures.match_images!(ws, m, a, b[:, 1:32])
                    @test_throws ErrorException Base.invokelatest(
                        NeuralFeatures._cuda_ext()._with_cuda_lease,
                        _ -> NeuralFeatures.match_images!(ws, m, a, b),
                        ws,
                    )
                end
                GC.gc(true); CUDA.reclaim()
            end
        end
    end

    @testset "v0.2.2 CUDA Dispatch, MNN Thresholds, NaN Safety & ImageCore" begin
        CUDA.allowscalar(false)
        primary_ctx = CUDA.context()
        k_host = Float32[1 2 3 4; 5 6 7 8]
        d_host = Float32[1 0 0 0; 0 1 0 0]
        fa_view = NeuralFeatures.Features(NeuralFeatures.ALIKEDDescriptor(), view(k_host, :, :), ones(Float32, 4), d_host, (16, 16))
        m_view = NeuralFeatures.SparseMatches(view(Int32[1, 3], 1:2), view(Int32[2, 4], 1:2), view(Float32[0.8f0, 0.6f0], 1:2))
        cm_host = NeuralFeatures._gather_pipeline_coordinates(fa_view, fa_view, m_view)
        @test cm_host.keypoints_a isa Matrix{Float32}
        @test cm_host.scores isa Vector{Float32}
        @test cm_host.keypoints_a == Float32[1 3; 5 7] && cm_host.keypoints_b == Float32[2 4; 6 8]

        k_gpu = CUDA.CuArray(k_host)
        idx_gpu = CUDA.CuArray(Int32[1, 2, 3, 4])
        scores_gpu = CUDA.CuArray(Float32[0.9f0, 0.8f0, 0.7f0, 0.6f0])
        fa_gpu_view = NeuralFeatures.Features(NeuralFeatures.ALIKEDDescriptor(), view(k_gpu, :, 1:4), CUDA.ones(Float32, 4), CUDA.CuArray(d_host), (16, 16))
        m_gpu_strided = NeuralFeatures.SparseMatches(view(idx_gpu, 1:2:4), view(idx_gpu, 2:2:4), view(scores_gpu, 1:2:4))
        cm_gpu, restored = _with_foreign_context(() -> NeuralFeatures._gather_pipeline_coordinates(fa_gpu_view, fa_gpu_view, m_gpu_strided))
        @test restored
        @test cm_gpu.keypoints_a isa CUDA.CuMatrix{Float32}
        @test cm_gpu.scores isa CUDA.CuVector{Float32}
        @test Array(cm_gpu.keypoints_a) == Float32[1 3; 5 7]
        @test Array(cm_gpu.keypoints_b) == Float32[2 4; 6 8]
        @test Array(cm_gpu.scores) == Float32[0.9f0, 0.7f0]
        @test_throws ArgumentError NeuralFeatures._gather_pipeline_coordinates(fa_view, fa_gpu_view, m_gpu_strided)

        da_g = CUDA.CuArray(Float32[1 0; 0 1])
        db_g = CUDA.CuArray(Float32[-0.5f0 -0.9f0; -0.9f0 0.5f0])
        fa_mnn = NeuralFeatures.Features(NeuralFeatures.XFeatDescriptor(), CUDA.CuArray(Float32[1 2; 3 4]), CUDA.ones(Float32, 2), da_g, (16, 16))
        fb_mnn = NeuralFeatures.Features(NeuralFeatures.XFeatDescriptor(), CUDA.CuArray(Float32[1 2; 3 4]), CUDA.ones(Float32, 2), db_g, (16, 16))
        @test Array(match_features(NeuralFeatures.MutualNearestNeighbors(), fa_mnn, fb_mnn).indices_a) == Int32[1, 2]
        @test Array(match_features(NeuralFeatures.MutualNearestNeighbors(; min_score = -0.6f0), fa_mnn, fb_mnn).indices_a) == Int32[1, 2]
        @test Array(match_features(NeuralFeatures.MutualNearestNeighbors(; min_score = -0.2f0), fa_mnn, fb_mnn).indices_a) == Int32[2]
        @test Array(match_features(NeuralFeatures.MutualNearestNeighbors(; min_score = 0.0f0), fa_mnn, fb_mnn).indices_a) == Int32[2]
        @test_throws ArgumentError NeuralFeatures._cuda_ext().cuda_mnn_striped(da_g, db_g; min_score = NaN32)
        m_foreign, restored = _with_foreign_context(() -> match_features(NeuralFeatures.MutualNearestNeighbors(), fa_mnn, fb_mnn))
        @test restored
        @test Array(m_foreign.indices_a) == Int32[1, 2]

        # Wrong-device arrays are rejected before any work starts.
        ext = NeuralFeatures._cuda_ext()
        @test ext._cuda_check_device(k_gpu, 0) === k_gpu
        @test_throws ArgumentError ext._cuda_check_device(k_gpu, 1)
        lg_out = NeuralFeatures.SparseMatches(CUDA.zeros(Int32, 2), CUDA.zeros(Int32, 2), CUDA.zeros(Float32, 2))
        @test NeuralFeatures._lg_validate_output(NeuralFeatures.CUDABackend(; device = 0), lg_out) === nothing
        @test_throws ArgumentError NeuralFeatures._lg_validate_output(NeuralFeatures.CUDABackend(; device = 1), lg_out)

        xg = CUDA.ones(Float32, 6, 6, 2, 1)
        gg = CUDA.CuArray(Float32[NaN32 Inf32 -Inf32 1.0f30; 0.0f0 0.0f0 0.0f0 1.0f30])
        og = CUDA.fill(9.0f0, 2, 4)
        for mode in (:nearest, :bilinear, :bicubic)
            NeuralFeatures._cuda_ext().cuda_grid_sample_2d!(og, xg, gg, 1; mode = mode)
            @test all(iszero, Array(og))
        end

        rgba_it = NeuralFeatures.ImageTensor(fill(ImageCore.RGBA{ImageCore.N0f8}(0.25, 0.5, 0.75, 0.5), 8, 8))
        graya_it = NeuralFeatures.ImageTensor(fill(ImageCore.GrayA{ImageCore.N0f8}(0.5, 0.25), 8, 8))
        @test rgba_it.layout === :HWC && size(rgba_it.data) == (8, 8, 3)
        @test graya_it.layout === :HW && size(graya_it.data) == (8, 8)

        ctx_d = NeuralFeatures.InferenceContext(NeuralFeatures.CUDABackend(; device = 0))
        if isfile(paths.xfeat)
            xf_d = prepare(NeuralFeatures.XFeat(; top_k = 256); context = ctx_d, checkpoint_path = paths.xfeat)
            blank = zeros(Float32, 64, 64)
            for (img_a, img_b, matched) in ((a, b, true), (a, b[:, 1:64], true), (blank, blank, false))
                expected = NeuralFeatures.to_host(match_images(xf_d, img_a, img_b))
                @test !isempty(expected.scores) == matched
                cm, restored = _with_foreign_context(() -> match_images(xf_d, img_a, img_b))
                @test restored
                @test CUDA.context(cm.keypoints_a) == CUDA.context(cm.keypoints_b) == CUDA.context(cm.scores) == primary_ctx
                got = NeuralFeatures.to_host(cm)
                @test got.keypoints_a == expected.keypoints_a && got.keypoints_b == expected.keypoints_b
                @test got.scores == expected.scores
            end
        end
        if isfile(paths.aliked)
            al_nan = prepare(NeuralFeatures.ALIKED(; detection_threshold = 0.0f0, max_keypoints = 16); context = ctx_d, checkpoint_path = paths.aliked)

            # Keep some, all and none of the features.
            al_ws = NeuralFeatures.workspace(al_nan; height = 64, width = 64)
            f_k, f_s, f_d = Float32[1 2 3 4; 1 2 3 4], Float32[1, NaN32, 3, 4], ones(Float32, 128, 4)
            f_d[100, 3] = NaN32
            k, s, d = ext._aliked_finite_features_cuda!(al_ws, CUDA.CuArray(f_k), CUDA.CuArray(f_s), CUDA.CuArray(f_d))
            @test Array(k) == Float32[1 4; 1 4] && Array(s) == Float32[1, 4] && Array(d) == ones(Float32, 128, 2)
            k2, s2, d2 = ext._aliked_finite_features_cuda!(al_ws, k, s, d)
            @test k2 === k && s2 === s && d2 === d
            k0, s0, d0 = ext._aliked_finite_features_cuda!(al_ws, k, CUDA.fill(NaN32, 2), d)
            @test size(k0) == (2, 0) && isempty(s0) && size(d0) == (128, 0)

            for side in (64, 256)
                nan_img = Float32[0.5 + 0.4 * sin(0.37 * x * c) * cos(0.23 * y) for y in 1:side, x in 1:side, c in 1:3]
                @test length(extract(al_nan, NeuralFeatures.ImageTensor(nan_img, :HWC)).scores) == 16
                nan_img[10, 10, 1] = NaN32
                feats, restored = _with_foreign_context(() -> extract(al_nan, NeuralFeatures.ImageTensor(nan_img, :HWC)))
                @test restored
                feats_nan = NeuralFeatures.to_host(feats)
                @test side == 64 ? isempty(feats_nan.scores) : 0 < length(feats_nan.scores) <= 16
                @test all(isfinite, feats_nan.keypoints) && all(isfinite, feats_nan.scores) && all(isfinite, feats_nan.descriptors)
                @test size(feats_nan.keypoints, 2) == size(feats_nan.descriptors, 2) == length(feats_nan.scores)
            end
        end
        @test CUDA.context() == primary_ctx
    end
end

_report_skipped_suites()
