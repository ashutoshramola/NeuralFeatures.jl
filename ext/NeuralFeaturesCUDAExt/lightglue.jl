import NeuralFeatures: _lg_matrix, _lg_vector, _lg_linear!, _lg_mul!, _lg_layernorm_gelu!, _lg_rotary!,
                       _lg_sdpa!, _lg_copy!, _lg_scale!, _lg_add!, _lg_init_side!, _lg_sincos!,
                       _lg_count_low, _lg_prune!, _lg_assignment_reduce!,
                       _lg_finish_lse!, _lg_certainties!, _lg_assignment_max!, _lg_collect_matches!,
                       _lg_with_backend, _lg_owned_matches, _lg_validate_output

const _LGCuda = NeuralFeatures.CUDABackend

_lg_matrix(::_LGCuda, ::Type{T}, d::Int, n::Int) where {T} = CUDA.CuMatrix{T}(undef,d,n)
_lg_vector(::_LGCuda, ::Type{T}, n::Int) where {T} = CUDA.CuVector{T}(undef,n)

function _lg_cuda_linear(::Type{T}, l::NeuralFeatures._LGLinear) where {T}
    return NeuralFeatures._LGLinear(CUDA.CuArray{T}(l.weight),CUDA.CuArray{T}(l.bias))
end

function _lg_cuda_ffn(::Type{T}, f::NeuralFeatures._LGFFN) where {T}
    return NeuralFeatures._LGFFN(_lg_cuda_linear(T,f.input),CUDA.CuArray(f.gamma),CUDA.CuArray(f.beta),_lg_cuda_linear(T,f.output))
end

function _lg_cuda_layer(::Type{T}, l::NeuralFeatures._LGLayer) where {T}
    return NeuralFeatures._LGLayer(_lg_cuda_linear(T,l.qkv),_lg_cuda_linear(T,l.self_out),_lg_cuda_ffn(T,l.self_ffn),
                                   _lg_cuda_linear(T,l.cross_qk),_lg_cuda_linear(T,l.cross_v),_lg_cuda_linear(T,l.cross_out),
                                   _lg_cuda_ffn(T,l.cross_ffn),_lg_cuda_linear(Float32,l.final_proj),_lg_cuda_linear(Float32,l.matchability))
end

_lg_cuda_dtype(::NeuralFeatures.FP32) = Float32
_lg_cuda_dtype(::Union{NeuralFeatures.FP16,NeuralFeatures.MixedPrecision{NeuralFeatures.FP16,NeuralFeatures.FP32}}) = Float16
_lg_cuda_dtype(p::NeuralFeatures.AbstractPrecision) = throw(ArgumentError("unsupported CUDA LightGlue precision $(typeof(p))"))

function prepare_lightglue_cuda(spec::NeuralFeatures.LightGlue, ctx::NeuralFeatures.InferenceContext{_LGCuda},
                                w::NeuralFeatures.LightGlueWeights)
    T = _lg_cuda_dtype(ctx.precision)
    return CUDA.device!(ctx.backend.device) do
        layers = map(l -> _lg_cuda_layer(T,l),w.layers)
        token = map(l -> _lg_cuda_linear(Float32,l),w.token_confidence)
        input = w.input_proj === nothing ? nothing : _lg_cuda_linear(T,w.input_proj)
        gpu = NeuralFeatures.LightGlueWeights(layers,token,w.confidence_thresholds,CUDA.CuArray(w.posenc),input)
        NeuralFeatures.PreparedModel(spec,ctx,gpu)
    end
end

function lightglue_cuda_workspace(model::NeuralFeatures.PreparedModel{NeuralFeatures.LightGlue,_LGCuda}, a::Int, b::Int)
    backend = model.context.backend
    return CUDA.device!(backend.device) do
        NeuralFeatures._lg_workspace(backend,_lg_cuda_dtype(model.context.precision),a,b,NeuralFeatures.descriptor_dim(model.spec))
    end
end

function _lg_with_backend(f::F, backend::_LGCuda) where {F}
    return CUDA.device!(backend.device) do
        res = f()
        CUDA.synchronize()
        res
    end
end
function _lg_mul!(::_LGCuda,out,w,x)
    return _cuda_with_blas_math(eltype(out) === Float32) do
        _cuda_lg_with_host_scalars(eltype(out)) do handle,alpha,beta
            if w isa LinearAlgebra.Transpose
                _cuda_lg_gemm!(handle,alpha,beta,out,parent(w),x,true)
            else
                _cuda_lg_gemm!(handle,alpha,beta,out,w,x,false)
            end
        end
    end
end

function _lg_linear!(backend::_LGCuda,out,x,l::NeuralFeatures._LGLinear)
    _lg_mul!(backend,out,l.weight,x)
    out .+= l.bias
    return out
end

_lg_layernorm_gelu!(::_LGCuda,x,f::NeuralFeatures._LGFFN) = cuda_layernorm_gelu!(x,x,f.gamma,f.beta)
_lg_rotary!(::_LGCuda,x,ct,st) =
    cuda_rotary_embed_2d!(x,ct,st;head_dim=NeuralFeatures._LG_HEAD_DIM,num_heads=NeuralFeatures._LG_HEADS)
_lg_sdpa!(::_LGCuda,out,q,k,v,scratch,scale) =
    cuda_sdpa!(out,q,k,v,scratch;num_heads=NeuralFeatures._LG_HEADS,scale)
_lg_copy!(::_LGCuda,out,x) = (out .= x)
_lg_scale!(::_LGCuda,x,scale::Float32) = (x .*= scale)
_lg_add!(::_LGCuda,out,x) = (out .+= x)

function _cuda_lg_stage!(dest, src::AbstractMatrix{Float32})
    if src isa CUDA.AnyCuArray
        dest .= src
    else
        copyto!(dest,src isa Matrix{Float32} ? src : Matrix(src))
    end
    return dest
end

function _cuda_lg_normalize_kernel!(out,indices,n::Int,w::Int,h::Int)
    j = _cuda_operator_index()
    if j <= n
        sx,sy,scale = Float32(w)*0.5f0,Float32(h)*0.5f0,Float32(max(w,h))*0.5f0
        @inbounds begin
            out[1,j] = ((out[1,j]-1.0f0)-sx)/scale
            out[2,j] = ((out[2,j]-1.0f0)-sy)/scale
            indices[j] = Int32(j)
        end
    end
    return nothing
end

function _lg_init_side!(backend::_LGCuda, side::NeuralFeatures._LGSide, features::NeuralFeatures.Features,
                        weights::NeuralFeatures.LightGlueWeights, n::Int)
    features.keypoints isa CUDA.AnyCuArray && _cuda_check_device(features.keypoints, backend.device, "LightGlue keypoints")
    features.descriptors isa CUDA.AnyCuArray && _cuda_check_device(features.descriptors, backend.device, "LightGlue descriptors")
    h,w = features.image_size
    _cuda_lg_stage!(NeuralFeatures._lg_cols(side.normalized,n),features.keypoints)
    t = _CUDA_OPERATOR_THREADS
    CUDA.@cuda threads=t blocks=cld(n,t) _cuda_lg_normalize_kernel!(side.normalized,side.original,n,w,h)
    desc32 = NeuralFeatures._lg_cols(side.input_fp32,n)
    _cuda_lg_stage!(desc32,features.descriptors)
    dest = NeuralFeatures._lg_cols(side.tokens,n)
    if weights.input_proj === nothing
        _lg_copy!(backend,dest,desc32)
    else
        input = NeuralFeatures._lg_cols(side.input,n)
        side.input === side.input_fp32 || _lg_copy!(backend,input,desc32)
        _lg_linear!(backend,dest,input,weights.input_proj)
    end
    NeuralFeatures._lg_init_position!(backend,side,weights.posenc,n)
    return nothing
end

function _cuda_lg_sincos_kernel!(ct,st,angles,n::Int)
    i = _cuda_operator_index()
    if i <= n*size(angles,1)
        @inbounds begin
            x = angles[i]
            ct[i],st[i] = cos(x),sin(x)
        end
    end
    return nothing
end

function _lg_sincos!(::_LGCuda,ct,st,angles,n::Int)
    t = _CUDA_OPERATOR_THREADS
    CUDA.@cuda threads=t blocks=cld(n*size(angles,1),t) _cuda_lg_sincos_kernel!(ct,st,angles,n)
    return nothing
end

function _cuda_lg_count_low_kernel!(count,confidence,n::Int,limit::Float32)
    t = Int(CUDA.threadIdx().x)
    shared = CUDA.CuStaticSharedArray(Int32,_CUDA_OPERATOR_THREADS)
    low = Int32(0)
    @inbounds for j in t:_CUDA_OPERATOR_THREADS:n
        low += Int32(NeuralFeatures._lg_sigmoid(confidence[1,j]) < limit)
    end
    @inbounds shared[t] = low
    CUDA.sync_threads()
    step = _CUDA_OPERATOR_THREADS÷2
    while step > 0
        if t <= step
            @inbounds shared[t] += shared[t+step]
        end
        CUDA.sync_threads()
        step ÷= 2
    end
    if t == 1
        @inbounds count[1] = shared[1]
    end
    return nothing
end

function _cuda_lg_read_count!(status::Vector{Int32}, count, i::Int)
    copyto!(status,1,count,i,1)
    return Int(status[1])
end

function _lg_count_low(::_LGCuda,side::NeuralFeatures._LGSide,n::Int,limit::Float32,status)
    CUDA.@cuda threads=_CUDA_OPERATOR_THREADS blocks=1 _cuda_lg_count_low_kernel!(side.scan,side.confidence,n,limit)
    return _cuda_lg_read_count!(status,side.scan,1)
end

function _cuda_lg_prune_mask_kernel!(mask,z,confidence,n::Int,match_limit::Float32,conf_limit::Float32,use_conf::Bool)
    i = _cuda_operator_index()
    if i <= n
        @inbounds mask[i] = Int32(NeuralFeatures._lg_sigmoid(z[1,i]) > match_limit ||
                                  (use_conf && NeuralFeatures._lg_sigmoid(confidence[1,i]) <= conf_limit))
    end
    return nothing
end

function _cuda_lg_scan_blocks!(scan,totals,mask,n::Int)
    t = Int(CUDA.threadIdx().x)
    block = Int(CUDA.blockIdx().x)
    i = (block-1)*_CUDA_OPERATOR_THREADS+t
    warp,lane = fld(t-1,32)+1,mod(t-1,32)
    value = i <= n ? (@inbounds mask[i]) : Int32(0)
    for delta in (1,2,4,8,16)
        previous = CUDA.shfl_up_sync(0xffffffff,value,delta)
        lane >= delta && (value += previous)
    end
    totals_shared = CUDA.CuStaticSharedArray(Int32,_CUDA_OPERATOR_THREADS÷32)
    lane == 31 && (@inbounds totals_shared[warp] = value)
    CUDA.sync_threads()
    for w in 1:warp-1
        @inbounds value += totals_shared[w]
    end
    i <= n && (@inbounds scan[i] = value)
    t == _CUDA_OPERATOR_THREADS && (@inbounds totals[block] = value)
    return nothing
end

function _cuda_lg_scan_totals!(totals,nblocks::Int)
    prefix = Int32(0)
    @inbounds for i in 1:nblocks
        value = totals[i]
        totals[i] = prefix
        prefix += value
    end
    return nothing
end

function _cuda_lg_scan_add!(scan,totals,n::Int)
    i = _cuda_operator_index()
    if i <= n
        @inbounds scan[i] += totals[Int(CUDA.blockIdx().x)]
    end
    return nothing
end

function _cuda_lg_scan_mask!(side::NeuralFeatures._LGSide,n::Int)
    threads = _CUDA_OPERATOR_THREADS
    blocks = cld(n,threads)
    # The old-index temporary is free until the subsequent scatter.
    CUDA.@cuda threads=threads blocks=blocks _cuda_lg_scan_blocks!(side.scan,side.index_spare,side.mask,n)
    if blocks > 1
        CUDA.@cuda threads=1 blocks=1 _cuda_lg_scan_totals!(side.index_spare,blocks)
        CUDA.@cuda threads=threads blocks=blocks _cuda_lg_scan_add!(side.scan,side.index_spare,n)
    end
    return nothing
end

function _cuda_lg_prune_scatter_kernel!(spare,cos_spare,sin_spare,index_spare,tokens,ct,st,orig,mask,scan,n::Int)
    i = _cuda_operator_index()
    if i <= n && (@inbounds mask[i] != 0)
        @inbounds begin
            dst = scan[i]
            for k in axes(tokens,1)
                spare[k,dst] = tokens[k,i]
            end
            for k in axes(ct,1)
                cos_spare[k,dst],sin_spare[k,dst] = ct[k,i],st[k,i]
            end
            index_spare[dst] = orig[i]
        end
    end
    return nothing
end

function _lg_prune!(::_LGCuda, side::NeuralFeatures._LGSide, n::Int, match_limit::Float32, conf_limit::Float32,
                    use_conf::Bool, status)
    t = _CUDA_OPERATOR_THREADS
    blocks = cld(n,t)
    CUDA.@cuda threads=t blocks=blocks _cuda_lg_prune_mask_kernel!(side.mask,side.z,side.confidence,n,match_limit,conf_limit,use_conf)
    _cuda_lg_scan_mask!(side,n)
    count = _cuda_lg_read_count!(status,side.scan,n)
    if 0 < count < n
        CUDA.@cuda threads=t blocks=blocks _cuda_lg_prune_scatter_kernel!(side.spare,side.cos_spare,side.sin_spare,
            side.index_spare,side.tokens,side.cosines,side.sines,side.original,side.mask,side.scan,n)
        for (dest,src) in ((side.tokens,side.spare),(side.cosines,side.cos_spare),(side.sines,side.sin_spare))
            copyto!(dest,1,src,1,size(dest,1)*count)
        end
        copyto!(side.original,1,side.index_spare,1,count)
    end
    return count
end

function _cuda_lg_assign_stats_kernel!(highs,totals,sim,m::Int,n::Int,offset::Int,::Val{R}) where {R}
    i = _cuda_operator_index()
    if i <= (R ? m : n)
        @inbounds begin
            high,total = R ? (highs[i],totals[i]) : (-Inf32,0.0f0)
            for j in 1:(R ? n : m)
                s = R ? sim[i,j] : sim[j,i]
                high,total = NeuralFeatures._lg_lse_step(high,total,s)
            end
            if R
                highs[i],totals[i] = high,total
            else
                highs[offset+i] = high + log(total)
            end
        end
    end
    return nothing
end

function _lg_assignment_reduce!(::_LGCuda, a::NeuralFeatures._LGSide, b::NeuralFeatures._LGSide, sim,m::Int,n::Int,offset::Int)
    t = _CUDA_OPERATOR_THREADS
    CUDA.@cuda threads=t blocks=cld(m,t) _cuda_lg_assign_stats_kernel!(a.lse,a.total,sim,m,n,offset,Val(true))
    CUDA.@cuda threads=t blocks=cld(n,t) _cuda_lg_assign_stats_kernel!(b.lse,b.total,sim,m,n,offset,Val(false))
    return nothing
end

function _lg_finish_lse!(::_LGCuda,a::NeuralFeatures._LGSide,n::Int)
    lse = view(a.lse,1:n)
    lse .+= log.(view(a.total,1:n))
    return nothing
end

function _lg_certainties!(::_LGCuda,side::NeuralFeatures._LGSide,n::Int)
    view(side.total,1:n) .= NeuralFeatures._lg_logsigmoid.(view(side.z,1,1:n))
    return nothing
end

function _cuda_lg_assign_max_kernel!(best,idx,sim,ra,rb,ca,cb,m::Int,n::Int,offset::Int,::Val{R}) where {R}
    i = _cuda_operator_index()
    if i <= (R ? m : n)
        @inbounds begin
            target = R ? i : offset+i
            score,k = best[target],idx[target]
            for j in 1:(R ? n : m)
                a,b = R ? (i,j) : (j,i)
                other = offset+b
                v = NeuralFeatures._lg_logscore_certainty(sim[a,b],ra[a],rb[other],ca[a],cb[other])
                if NeuralFeatures._lg_better(v,score,k)
                    score,k = v,Int32(R ? other : a)
                end
            end
            best[target],idx[target] = score,k
        end
    end
    return nothing
end

function _lg_assignment_max!(::_LGCuda, a::NeuralFeatures._LGSide, b::NeuralFeatures._LGSide, sim,m::Int,n::Int,offset::Int)
    t = _CUDA_OPERATOR_THREADS
    CUDA.@cuda threads=t blocks=cld(m,t) _cuda_lg_assign_max_kernel!(a.best,a.argmax,sim,a.lse,b.lse,a.total,b.total,m,n,offset,Val(true))
    CUDA.@cuda threads=t blocks=cld(n,t) _cuda_lg_assign_max_kernel!(b.best,b.argmax,sim,a.lse,b.lse,a.total,b.total,m,n,offset,Val(false))
    return nothing
end

function _cuda_lg_match_mask_kernel!(mask,aidx,bidx,best,n::Int,threshold::Float32)
    i = _cuda_operator_index()
    if i <= n
        @inbounds begin
            j = aidx[i]
            mask[i] = Int32(j != 0 && bidx[j] == i && exp(best[i]) > threshold)
        end
    end
    return nothing
end

function _cuda_lg_match_scatter_kernel!(a,b,scores,mask,scan,aidx,orig_a,orig_b,best,n::Int)
    i = _cuda_operator_index()
    if i <= n && (@inbounds mask[i] != 0)
        @inbounds begin
            j = scan[i]
            a[j],b[j],scores[j] = orig_a[i],orig_b[aidx[i]],exp(best[i])
        end
    end
    return nothing
end

function _lg_collect_matches!(::_LGCuda,ws::NeuralFeatures.LightGlueWorkspace,m::Int,threshold::Float32)
    a,b = ws.a,ws.b
    t = _CUDA_OPERATOR_THREADS
    blocks = cld(m,t)
    CUDA.@cuda threads=t blocks=blocks _cuda_lg_match_mask_kernel!(a.mask,a.argmax,b.argmax,a.best,m,threshold)
    _cuda_lg_scan_mask!(a,m)
    count = _cuda_lg_read_count!(ws.status,a.scan,m)
    if count > 0
        CUDA.@cuda threads=t blocks=blocks _cuda_lg_match_scatter_kernel!(ws.idx_a,ws.idx_b,ws.scores,a.mask,a.scan,a.argmax,a.original,b.original,a.best,m)
    end
    return count
end

function _lg_owned_matches(ws::NeuralFeatures.LightGlueWorkspace{_LGCuda},n::Int)
    out = NeuralFeatures.SparseMatches(CUDA.CuVector{Int32}(undef,n),CUDA.CuVector{Int32}(undef,n),CUDA.CuVector{Float32}(undef,n))
    if n > 0
        copyto!(out.indices_a,1,ws.idx_a,1,n)
        copyto!(out.indices_b,1,ws.idx_b,1,n)
        copyto!(out.scores,1,ws.scores,1,n)
    end
    return out
end

function _lg_validate_output(backend::_LGCuda,out::NeuralFeatures.SparseMatches)
    out.indices_a isa CUDA.AnyCuArray && out.indices_b isa CUDA.AnyCuArray && out.scores isa CUDA.AnyCuArray ||
        throw(ArgumentError("CUDA LightGlue requires device output buffers"))
    _cuda_check_device(out.indices_a,backend.device,"LightGlue output indices_a")
    _cuda_check_device(out.indices_b,backend.device,"LightGlue output indices_b")
    _cuda_check_device(out.scores,backend.device,"LightGlue output scores")
    return nothing
end
