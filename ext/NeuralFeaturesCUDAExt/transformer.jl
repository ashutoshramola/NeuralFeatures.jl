@static if isdefined(CUDA, :erf)
    @inline _cuda_lg_erf(x::Float32) = CUDA.erf(x)
else
    # CUDA.jl 6.5 exposes libdevice but does not bind erf in the CUDA namespace.
    @inline _cuda_lg_erf(x::Float32) = ccall("extern __nv_erff", llvmcall, Float32, (Float32,), x)
end

@inline _cuda_lg_gelu(x::Float32) = 0.5f0 * x * (1.0f0 + _cuda_lg_erf(x * 0.70710678f0))

function _cuda_lg_gelu_kernel!(out,x)
    i = _cuda_operator_index()
    if i <= length(out)
        d = size(out,1)
        row,col = mod(i-1,d)+1,fld(i-1,d)+1
        @inbounds out[row,col] = _cuda_lg_gelu(Float32(x[row,col]))
    end
    return nothing
end

function cuda_gelu!(out,x)
    size(out) == size(x) || throw(DimensionMismatch("GELU input and output shapes differ"))
    isempty(out) && return out
    threads = _CUDA_OPERATOR_THREADS
    CUDA.@cuda threads=threads blocks=cld(length(out),threads) _cuda_lg_gelu_kernel!(out,x)
    return out
end

function _cuda_lg_norm_kernel!(out,x,gamma,beta,eps::Float32,::Val{G}) where {G}
    j,t = Int(CUDA.blockIdx().x),Int(CUDA.threadIdx().x)
    d = size(x,1)
    shared = CUDA.CuStaticSharedArray(Float32,_CUDA_OPERATOR_THREADS)
    total = 0.0f0
    @inbounds for i in t:_CUDA_OPERATOR_THREADS:d
        total += Float32(x[i,j])
    end
    mu = _cuda_sum_block!(shared,t,total) / Float32(d)
    CUDA.sync_threads()
    squared = 0.0f0
    @inbounds for i in t:_CUDA_OPERATOR_THREADS:d
        delta = Float32(x[i,j]) - mu
        squared += delta*delta
    end
    invstd = inv(CUDA.sqrt(_cuda_sum_block!(shared,t,squared)/Float32(d) + eps))
    @inbounds for i in t:_CUDA_OPERATOR_THREADS:d
        val = (Float32(x[i,j])-mu)*invstd*Float32(gamma[i]) + Float32(beta[i])
        out[i,j] = G ? _cuda_lg_gelu(val) : val
    end
    return nothing
end

function _cuda_lg_norm!(out,x,gamma,beta,eps::Float32,mode::Val{G}) where {G}
    size(out) == size(x) && length(gamma) == length(beta) == size(x,1) || throw(DimensionMismatch("invalid layer norm shapes"))
    isempty(out) && return out
    CUDA.@cuda threads=_CUDA_OPERATOR_THREADS blocks=size(x,2) _cuda_lg_norm_kernel!(out,x,gamma,beta,eps,mode)
    return out
end

cuda_layernorm!(out,x,gamma,beta;eps::Float32=1f-5) = _cuda_lg_norm!(out,x,gamma,beta,eps,Val(false))
cuda_layernorm_gelu!(out,x,gamma,beta;eps::Float32=1f-5) = _cuda_lg_norm!(out,x,gamma,beta,eps,Val(true))

function _cuda_lg_rotary_kernel!(x,ct,st,hd::Int)
    i = _cuda_operator_index()
    if i <= length(x)÷2
        pairs = size(x,1)÷2
        pair,j = mod(i-1,pairs)+1,fld(i-1,pairs)+1
        f,r = mod(pair-1,hd÷2)+1,2pair-1
        @inbounds begin
            a,b = Float32(x[r,j]),Float32(x[r+1,j])
            c,s = ct[f,j],st[f,j]
            x[r,j],x[r+1,j] = a*c-b*s,b*c+a*s
        end
    end
    return nothing
end

function cuda_rotary_embed_2d!(x::AbstractMatrix,ct,st;head_dim::Int=64,num_heads::Int=4)
    NeuralFeatures._check_rotary(size(x)...,ct,st,head_dim,num_heads)
    isempty(x) && return x
    threads = _CUDA_OPERATOR_THREADS
    CUDA.@cuda threads=threads blocks=cld(length(x)÷2,threads) _cuda_lg_rotary_kernel!(x,ct,st,head_dim)
    return x
end

function cuda_rotary_embed_2d!(x::CUDA.CuArray{T,3},ct,st;head_dim::Int=64,num_heads::Int=4) where {T}
    size(x,1) == head_dim && size(x,2) == num_heads || throw(DimensionMismatch("expected (head_dim, heads, tokens)"))
    cuda_rotary_embed_2d!(reshape(x,head_dim*num_heads,size(x,3)),ct,st;head_dim,num_heads)
    return x
end

function _cuda_lg_softmax_kernel!(scores,scale::Float32)
    j,t = Int(CUDA.blockIdx().x),Int(CUDA.threadIdx().x)
    rows = size(scores,1)
    high = -Inf32
    @inbounds for i in t:_CUDA_OPERATOR_THREADS:rows
        val = scores[i,j]*scale
        scores[i,j] = val
        high = max(high,val)
    end
    shared = CUDA.CuStaticSharedArray(Float32,_CUDA_OPERATOR_THREADS)
    @inbounds shared[t] = high
    CUDA.sync_threads()
    step = _CUDA_OPERATOR_THREADS÷2
    while step > 0
        if t <= step
            @inbounds shared[t] = max(shared[t],shared[t+step])
        end
        CUDA.sync_threads()
        step ÷= 2
    end
    @inbounds high = shared[1]
    CUDA.sync_threads()
    s = 0.0f0
    @inbounds for i in t:_CUDA_OPERATOR_THREADS:rows
        val = exp(scores[i,j]-high)
        scores[i,j] = val
        s += val
    end
    total = _cuda_sum_block!(shared,t,s)
    @inbounds for i in t:_CUDA_OPERATOR_THREADS:rows
        scores[i,j] /= total
    end
    return nothing
end

const _CUDA_GEMM_SCALARS_KEY = :_neuralfeatures_cuda_gemm_scalars

function _cuda_with_gemm_scalars(f::F, ::Type{T}) where {F,T}
    blas = CUDA.CUBLAS
    handle = blas.handle()
    ctx = CUDA.context()
    tls = task_local_storage()
    scalars = if haskey(tls,_CUDA_GEMM_SCALARS_KEY)
        tls[_CUDA_GEMM_SCALARS_KEY]::Dict{Tuple{CUDA.CuContext,DataType},Any}
    else
        cache = Dict{Tuple{CUDA.CuContext,DataType},Any}()
        tls[_CUDA_GEMM_SCALARS_KEY] = cache
        cache
    end
    key = (ctx,T)
    pair = if haskey(scalars,key)
        scalars[key]::Tuple{CUDA.CUDACore.CuRefValue{T},CUDA.CUDACore.CuRefValue{T}}
    else
        created = (CUDA.CuRef{T}(one(T)),CUDA.CuRef{T}(zero(T)))
        CUDA.synchronize()  # the upload is asynchronous; later calls may use another stream
        scalars[key] = created
        created
    end
    alpha,beta = pair
    previous = Ref{blas.cublasPointerMode_t}()
    blas.cublasGetPointerMode_v2(handle,previous)
    old = previous[]
    old == blas.CUBLAS_POINTER_MODE_DEVICE && return f(handle,alpha,beta)
    blas.cublasSetPointerMode_v2(handle,blas.CUBLAS_POINTER_MODE_DEVICE)
    try
        return f(handle,alpha,beta)
    finally
        blas.cublasSetPointerMode_v2(handle,old)
    end
end

# Numbers passed to cuBLAS's public gemm! would be uploaded on every call,
# and gemm! follows the caller's math mode.
function _cuda_lg_gemm!(handle,alpha,beta,out::AbstractMatrix{T},a::AbstractMatrix{T},
                        b::AbstractMatrix{T},transpose_a::Bool) where {T<:Union{Float16,Float32}}
    blas = CUDA.CUBLAS
    transa = transpose_a ? blas.CUBLAS_OP_T : blas.CUBLAS_OP_N
    dtype = convert(blas.cudaDataType,T)
    compute = T === Float32 ? blas.CUBLAS_COMPUTE_32F : blas.CUBLAS_COMPUTE_16F
    GC.@preserve a b out alpha beta begin
        ap = Base.unsafe_convert(CUDA.CuPtr{Cvoid},alpha)
        bp = Base.unsafe_convert(CUDA.CuPtr{Cvoid},beta)
        blas.cublasGemmEx(handle,transa,blas.CUBLAS_OP_N,size(out,1),size(out,2),size(b,1),
                          ap,pointer(a),dtype,stride(a,2),pointer(b),dtype,stride(b,2),
                          bp,pointer(out),dtype,stride(out,2),compute,blas.CUBLAS_GEMM_DEFAULT)
    end
    return out
end

function cuda_sdpa!(out,q,k,v,scratch;num_heads::Int=4,
                    scale::Float32=inv(sqrt(Float32(size(q,1)÷max(num_heads,1)))))
    hd,nq,nk = NeuralFeatures._check_sdpa(out,q,k,v,scratch,num_heads)
    nq == 0 && return out
    nk == 0 && return fill!(out,0.0f0)
    tile = size(scratch,2)
    _cuda_with_blas_math(true) do
        _cuda_with_gemm_scalars(Float32) do handle,alpha,beta
            for h in 1:num_heads
                rows = ((h-1)*hd+1):(h*hd)
                kh,vh = view(k,rows,:),view(v,rows,:)
                for lo in 1:tile:nq
                    hi = min(lo+tile-1,nq)
                    scores = view(scratch,1:nk,1:(hi-lo+1))
                    _cuda_lg_gemm!(handle,alpha,beta,scores,kh,view(q,rows,lo:hi),true)
                    CUDA.@cuda threads=_CUDA_OPERATOR_THREADS blocks=(hi-lo+1) _cuda_lg_softmax_kernel!(scores,scale)
                    _cuda_lg_gemm!(handle,alpha,beta,view(out,rows,lo:hi),vh,scores,false)
                end
            end
        end
    end
    return out
end

function _cuda_lg_dense_lse!(lse,sim,nrows::Int,ncols::Int,::Val{R}) where {R}
    i = _cuda_operator_index()
    if i <= (R ? nrows : ncols)
        high,total = -Inf32,0.0f0
        @inbounds for j in 1:(R ? ncols : nrows)
            s = R ? sim[i,j] : sim[j,i]
            high,total = NeuralFeatures._lg_lse_step(high,total,s)
        end
        @inbounds lse[i] = high + log(total)
    end
    return nothing
end

function _cuda_lg_dense_assignment!(out,sim,za,zb,ra,rb,m::Int,n::Int)
    i = _cuda_operator_index()
    if i <= length(out)
        row,col = mod(i-1,m+1)+1,fld(i-1,m+1)+1
        @inbounds out[row,col] = if row <= m && col <= n
            NeuralFeatures._lg_logscore(sim[row,col],ra[row],rb[col],za[row],zb[col])
        elseif row <= m
            NeuralFeatures._lg_logsigmoid(-za[row])
        elseif col <= n
            NeuralFeatures._lg_logsigmoid(-zb[col])
        else
            0.0f0
        end
    end
    return nothing
end

function cuda_sigmoid_log_double_softmax!(out,sim,za,zb,ra,rb)
    m,n = size(sim)
    size(out) == (m+1,n+1) && length(za) == m && length(zb) == n && length(ra) >= m && length(rb) >= n ||
        throw(DimensionMismatch("invalid LightGlue assignment shapes"))
    t = _CUDA_OPERATOR_THREADS
    if m > 0
        CUDA.@cuda threads=t blocks=cld(m,t) _cuda_lg_dense_lse!(ra,sim,m,n,Val(true))
    end
    if n > 0
        CUDA.@cuda threads=t blocks=cld(n,t) _cuda_lg_dense_lse!(rb,sim,m,n,Val(false))
    end
    CUDA.@cuda threads=t blocks=cld(length(out),t) _cuda_lg_dense_assignment!(out,sim,za,zb,ra,rb,m,n)
    return out
end
