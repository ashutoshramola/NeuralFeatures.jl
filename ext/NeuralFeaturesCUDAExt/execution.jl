cuda_available()::Bool = CUDA.functional()

_cuda_array_device(arr::CUDA.CuArray) = CUDA.device(arr)
_cuda_array_device(arr::CUDA.AnyCuArray) = _cuda_array_device(parent(arr))
_cuda_device_id(arr::CUDA.AnyCuArray) = CUDA.deviceid(_cuda_array_device(arr))

function _cuda_check_device(arr::CUDA.AnyCuArray, device::Int, label::AbstractString = "CUDA tensor")
    actual = _cuda_device_id(arr)
    actual == device || throw(ArgumentError("$label resides on CUDA device $actual, expected device $device"))
    return arr
end

@inline function _with_cuda_context(f::F, ctx::NeuralFeatures.InferenceContext{NeuralFeatures.CUDABackend}) where {F}
    CUDA.functional() || error("CUDA is not functional on this host.")
    cuDNN.functional() || error("cuDNN is not functional on this host.")
    return CUDA.device!(ctx.backend.device) do
        f()
    end
end

function _cpu_conv2d_ref(
    x::Array{Float32,4},
    w::Array{Float32,4};
    padding::Int = 1,
)
    W, H, Cin, B = size(x)
    KW, KH, CinW, Cout = size(w)
    @assert Cin == CinW
    Wout = W + 2 * padding - KW + 1
    Hout = H + 2 * padding - KH + 1
    y = zeros(Float32, Wout, Hout, Cout, B)
    for b in 1:B, co in 1:Cout, oy in 1:Hout, ox in 1:Wout
        acc = 0.0f0
        for ci in 1:Cin, ky in 1:KH, kx in 1:KW
            ix = ox - 1 + kx - padding
            iy = oy - 1 + ky - padding
            if 1 <= ix <= W && 1 <= iy <= H
                acc += x[ix, iy, ci, b] * w[kx, ky, ci, co]
            end
        end
        y[ox, oy, co, b] = acc
    end
    return y
end

function _relu_add_kernel!(out, inp, bias::Float32, n::Int)
    idx = (CUDA.blockIdx().x - Int32(1)) * CUDA.blockDim().x + CUDA.threadIdx().x
    if idx <= n
        @inbounds v = inp[idx] + bias
        @inbounds out[idx] = v > 0.0f0 ? v : 0.0f0
    end
    return nothing
end

function _scale_shift_kernel!(out, inp, scale::Float32, n::Int)
    idx = (CUDA.blockIdx().x - Int32(1)) * CUDA.blockDim().x + CUDA.threadIdx().x
    if idx <= n
        @inbounds out[idx] = inp[idx] * scale + 1.0f0
    end
    return nothing
end

function cuda_smoke_test(; device::Int = 0)
    CUDA.functional() || error("CUDA is not functional on this host.")
    cuDNN.functional() || error("cuDNN is not functional on this host.")
    CUDA.allowscalar(false)
    return CUDA.device!(device) do
        dev = CUDA.device()

        # 1. cuDNN convolution parity (cross-correlation, TF32 disabled)
        x_cpu = reshape(Float32.(1:(8 * 8 * 3)), 8, 8, 3, 1) ./ 64.0f0
        w_cpu = reshape(Float32.(1:(3 * 3 * 3 * 4)), 3, 3, 3, 4) ./ 54.0f0 .- 0.25f0
        y_ref = _cpu_conv2d_ref(x_cpu, w_cpu; padding = 1)

        x_gpu = CUDA.CuArray(x_cpu)
        w_gpu = CUDA.CuArray(w_cpu)
        y_gpu = CUDA.CuArray{Float32}(undef, size(y_ref)...)
        cuDNN.convolution!(
            y_gpu,
            x_gpu,
            w_gpu;
            padding = 1,
            stride = 1,
            dilation = 1,
            mode = :cross_correlation,
            compute_type = Float32,
            math_mode = CUDA.PEDANTIC_MATH,
        )
        CUDA.synchronize()
        y_host = Array(y_gpu)
        conv_diff = abs.(y_host .- y_ref)
        conv_max_err = maximum(conv_diff)
        conv_rel_err = maximum(conv_diff ./ max.(abs.(y_ref), 1.0f-6))

        # 2. cuBLAS GEMM via LinearAlgebra.mul!
        a_cpu = Float32[1 2 3 4 5 6; 0.5 -1 2 0 1 -2; -1 3 0.5 2 -1 4; 2 1 -1 0.5 3 -1]
        b_cpu = Float32[1 -1 2 0 1; 0 2 -1 1 0.5; 3 1 0 -2 1; -1 0.5 2 1 -1; 2 -1 1 3 0; 0.5 1 -2 1 2]
        c_ref = a_cpu * b_cpu
        c_gpu = CUDA.CuArray{Float32}(undef, size(c_ref)...)
        CUDA.CUBLAS.cublasSetMathMode(CUDA.CUBLAS.handle(), CUDA.CUBLAS.CUBLAS_PEDANTIC_MATH)
        LinearAlgebra.mul!(c_gpu, CUDA.CuArray(a_cpu), CUDA.CuArray(b_cpu))
        CUDA.synchronize()
        gemm_max_err = maximum(abs.(Array(c_gpu) .- c_ref))

        # 3. Custom @cuda kernel
        n = 128
        k_in = Float32.(collect(-64:63)) ./ 16.0f0
        k_ref = max.(k_in .+ 0.5f0, 0.0f0)
        k_in_gpu = CUDA.CuArray(k_in)
        k_out_gpu = CUDA.CuArray{Float32}(undef, n)
        threads = 64
        blocks = cld(n, threads)
        CUDA.@cuda threads = threads blocks = blocks _relu_add_kernel!(k_out_gpu, k_in_gpu, 0.5f0, n)
        CUDA.synchronize()
        kernel_max_err = maximum(abs.(Array(k_out_gpu) .- k_ref))

        # 4. Explicit stream + event handoff across two streams
        stream_a = CUDA.CuStream()
        stream_b = CUDA.CuStream()
        ev = CUDA.CuEvent(CUDA.EVENT_DISABLE_TIMING)
        s_buf1 = CUDA.CuArray{Float32}(undef, n)
        s_buf2 = CUDA.CuArray{Float32}(undef, n)
        s_ref = k_ref .* 2.0f0 .+ 1.0f0

        CUDA.@cuda threads = threads blocks = blocks stream = stream_a _relu_add_kernel!(s_buf1, k_in_gpu, 0.5f0, n)
        CUDA.record(ev, stream_a)
        CUDA.wait(ev, stream_b)
        CUDA.@cuda threads = threads blocks = blocks stream = stream_b _scale_shift_kernel!(s_buf2, s_buf1, 2.0f0, n)
        CUDA.synchronize(stream_b)
        stream_max_err = maximum(abs.(Array(s_buf2) .- s_ref))

        free_bytes = CUDA.free_memory()
        total_bytes = CUDA.total_memory()
        return (;
            julia_version = VERSION,
            gpu_name = CUDA.name(dev),
            driver_version = CUDA.driver_version(),
            runtime_version = CUDA.runtime_version(),
            cudnn_version = cuDNN.version(),
            free_bytes = free_bytes,
            total_bytes = total_bytes,
            conv_max_err = conv_max_err,
            conv_rel_err = conv_rel_err,
            gemm_max_err = gemm_max_err,
            kernel_max_err = kernel_max_err,
            stream_max_err = stream_max_err,
        )
    end
end
