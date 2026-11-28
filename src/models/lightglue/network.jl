struct _LGSide{A,F,V,I}
    tokens::A
    spare::A
    input::A
    input_fp32::F
    normalized::F
    angles::F
    cosines::F
    sines::F
    cos_spare::F
    sin_spare::F
    qkv::A
    cross_v::A
    q::F
    k::F
    v::F
    attended::F
    message::A
    joined::A
    hidden::A
    fp32_tokens::F
    projected::F
    z::F
    confidence::F
    lse::V
    total::V
    best::V
    argmax::I
    original::I
    index_spare::I
    mask::I
    scan::I
end

mutable struct LightGlueWorkspace{B,S,F,V,I} <: AbstractWorkspace
    const backend::B
    const a::S
    const b::S
    const attention::F
    const similarity::F
    const idx_a::I
    const idx_b::I
    const scores::V
    const status::Vector{Int32}
    const in_use::Threads.Atomic{Bool}
    active_a::Int
    active_b::Int
    stop_layer::Int
end

const LightGlueCPUWorkspace = LightGlueWorkspace{CPU}

_lg_matrix(::CPU, ::Type{T}, d::Int, n::Int) where {T} = Matrix{T}(undef, d, n)
_lg_vector(::CPU, ::Type{T}, n::Int) where {T} = Vector{T}(undef, n)

function _lg_side(backend::AbstractBackend, ::Type{T}, cap::Int, input_dim::Int) where {T}
    a(d) = _lg_matrix(backend, T, d, cap)
    f(d) = _lg_matrix(backend, Float32, d, cap)
    v() = _lg_vector(backend, Float32, cap)
    i() = _lg_vector(backend, Int32, cap)
    tokens = a(256)
    fp32 = T === Float32 ? tokens : f(256)
    input = a(input_dim)
    input32 = T === Float32 ? input : f(input_dim)
    return _LGSide(tokens, a(256), input, input32, f(2), f(32), f(32), f(32), f(32), f(32),
                   a(768), a(256), f(256), f(256), f(256), f(256), a(256), a(512), a(512),
                   fp32, f(256), f(1), f(1), v(), v(), v(), i(), i(), i(), i(), i())
end

function _lg_workspace(backend::AbstractBackend, ::Type{T}, cap_a::Int, cap_b::Int, input_dim::Int) where {T}
    0 <= min(cap_a,cap_b) && max(cap_a,cap_b) <= typemax(Int32) || throw(ArgumentError("invalid LightGlue capacity"))
    cap, output = max(cap_a,cap_b), min(cap_a,cap_b)
    return LightGlueWorkspace(backend, _lg_side(backend,T,cap_a,input_dim), _lg_side(backend,T,cap_b,input_dim),
                              _lg_matrix(backend,Float32,cap,min(cap,128)),
                              _lg_matrix(backend,Float32,cap_a,min(cap_b,128)),
                              _lg_vector(backend,Int32,output), _lg_vector(backend,Int32,output),
                              _lg_vector(backend,Float32,output), zeros(Int32,1), Threads.Atomic{Bool}(false), 0,0,0)
end

LightGlueWorkspace{CPU}(cap_a::Int, cap_b::Int, input_dim::Int=256) = _lg_workspace(CPU(),Float32,cap_a,cap_b,input_dim)

@inline function _acquire_lease!(ws::LightGlueWorkspace)
    Threads.atomic_cas!(ws.in_use, false, true) && error("LightGlue workspace is already leased")
    return nothing
end

@inline function _release_lease!(ws::LightGlueWorkspace)
    ws.in_use[] = false
    return nothing
end

@inline function _with_lease(f::F, ws::LightGlueWorkspace) where {F}
    _acquire_lease!(ws)
    try
        return f(ws)
    finally
        _release_lease!(ws)
    end
end

@inline _lg_cols(x::AbstractMatrix, n::Int) = view(x,:,1:n)
@inline _lg_prefix(x::AbstractVector, n::Int) = view(x,1:n)

_lg_linear!(::CPU, out, x, layer::_LGLinear) = linear!(out,x,layer.weight,layer.bias)
_lg_mul!(::CPU, out, w, x) = LinearAlgebra.mul!(out,w,x)
_lg_layernorm_gelu!(::CPU, x, ffn::_LGFFN) = layernorm_gelu!(x,x,ffn.gamma,ffn.beta)
_lg_rotary!(::CPU, x, ct, st) = rotary_embed_2d!(x,ct,st; head_dim=_LG_HEAD_DIM,num_heads=_LG_HEADS)
_lg_sdpa!(::CPU, out,q,k,v,scratch,scale) = sdpa!(out,q,k,v,scratch; num_heads=_LG_HEADS,scale)

function _lg_copy!(::CPU, out::AbstractMatrix{Float32}, x::AbstractMatrix{Float32})
    @inbounds for j in axes(out,2), i in axes(out,1)
        out[i,j] = x[i,j]
    end
    return out
end

function _lg_scale!(::CPU, x::AbstractMatrix{Float32}, scale::Float32)
    @inbounds for j in axes(x,2), i in axes(x,1)
        x[i,j] *= scale
    end
    return x
end

function _lg_add!(::CPU, out::AbstractMatrix{Float32}, x::AbstractMatrix{Float32})
    @inbounds for j in axes(out,2), i in axes(out,1)
        out[i,j] += x[i,j]
    end
    return out
end

function _lg_normalize!(::CPU, out, xy, indices, n::Int, h::Int, w::Int)
    sx, sy, scale = Float32(w)*0.5f0, Float32(h)*0.5f0, Float32(max(h,w))*0.5f0
    @inbounds for j in 1:n
        out[1,j] = ((xy[1,j]-1.0f0)-sx) / scale
        out[2,j] = ((xy[2,j]-1.0f0)-sy) / scale
        indices[j] = Int32(j)
    end
    return nothing
end

function _lg_sincos!(::CPU, ct,st,angles,n::Int)
    @inbounds for j in 1:n, i in axes(angles,1)
        s,c = sincos(angles[i,j])
        ct[i,j], st[i,j] = c,s
    end
    return nothing
end

function _lg_init_side!(backend::CPU, side::_LGSide, features::Features, weights::LightGlueWeights, n::Int)
    h,w = features.image_size
    _lg_normalize!(backend,side.normalized,features.keypoints,side.original,n,h,w)
    input = _lg_cols(side.tokens,n)
    if weights.input_proj === nothing
        _lg_copy!(backend,input,features.descriptors)
    else
        _lg_linear!(backend,input,features.descriptors,weights.input_proj)
    end
    _lg_init_position!(backend,side,weights.posenc,n)
    return nothing
end

function _lg_init_position!(backend::AbstractBackend, side::_LGSide, posenc, n::Int)
    _lg_mul!(backend,_lg_cols(side.angles,n),posenc,_lg_cols(side.normalized,n))
    _lg_sincos!(backend,side.cosines,side.sines,side.angles,n)
    return nothing
end

function _lg_ffn!(backend::AbstractBackend, side::_LGSide, ffn::_LGFFN, n::Int)
    tokens = _lg_cols(side.tokens,n)
    _lg_copy!(backend,view(side.joined,1:256,1:n),tokens)
    _lg_copy!(backend,view(side.joined,257:512,1:n),_lg_cols(side.message,n))
    hidden = _lg_cols(side.hidden,n)
    _lg_linear!(backend,hidden,_lg_cols(side.joined,n),ffn.input)
    _lg_layernorm_gelu!(backend,hidden,ffn)
    message = _lg_cols(side.message,n)
    _lg_linear!(backend,message,hidden,ffn.output)
    _lg_add!(backend,tokens,message)
    return nothing
end

function _lg_self!(backend::AbstractBackend, side::_LGSide, layer::_LGLayer, scratch, n::Int)
    _lg_linear!(backend,_lg_cols(side.qkv,n),_lg_cols(side.tokens,n),layer.qkv)
    q,k,v = _lg_cols(side.q,n), _lg_cols(side.k,n), _lg_cols(side.v,n)
    _lg_copy!(backend,q,view(side.qkv,1:256,1:n))
    _lg_copy!(backend,k,view(side.qkv,257:512,1:n))
    _lg_copy!(backend,v,view(side.qkv,513:768,1:n))
    ct,st = _lg_cols(side.cosines,n), _lg_cols(side.sines,n)
    _lg_rotary!(backend,q,ct,st)
    _lg_rotary!(backend,k,ct,st)
    _lg_attend!(backend,side,side.k,side.v,layer.self_out,scratch,n,n,0.125f0)
    _lg_ffn!(backend,side,layer.self_ffn,n)
    return nothing
end

function _lg_cross_project!(backend::AbstractBackend, side::_LGSide, layer::_LGLayer, n::Int)
    tokens = _lg_cols(side.tokens,n)
    q = view(side.qkv,1:256,1:n)
    v = _lg_cols(side.cross_v,n)
    _lg_linear!(backend,q,tokens,layer.cross_qk)
    _lg_linear!(backend,v,tokens,layer.cross_v)
    target_q = _lg_cols(side.q,n)
    _lg_copy!(backend,target_q,q)
    # Cross-attention applies the square root of the scale to each side.
    _lg_scale!(backend,target_q,0.35355338f0)
    _lg_copy!(backend,_lg_cols(side.v,n),v)
    return nothing
end

function _lg_attend!(backend::AbstractBackend, side::_LGSide, keys, values, proj::_LGLinear, scratch,
                     nq::Int, nk::Int, scale::Float32)
    attn = _lg_cols(side.attended,nq)
    _lg_sdpa!(backend,attn,_lg_cols(side.q,nq),_lg_cols(keys,nk),_lg_cols(values,nk),scratch,scale)
    # The projection expects the backbone dtype. These self-QKV rows are free.
    input = view(side.qkv,1:256,1:nq)
    _lg_copy!(backend,input,attn)
    _lg_linear!(backend,_lg_cols(side.message,nq),input,proj)
    return nothing
end

function _lg_layer!(ws::LightGlueWorkspace, layer::_LGLayer, m::Int, n::Int)
    backend, a, b = ws.backend, ws.a, ws.b
    _lg_self!(backend,a,layer,ws.attention,m)
    _lg_self!(backend,b,layer,ws.attention,n)
    _lg_cross_project!(backend,a,layer,m)
    _lg_cross_project!(backend,b,layer,n)
    _lg_attend!(backend,a,b.q,b.v,layer.cross_out,ws.attention,m,n,1.0f0)
    _lg_attend!(backend,b,a.q,a.v,layer.cross_out,ws.attention,n,m,1.0f0)
    _lg_ffn!(backend,a,layer.cross_ffn,m)
    _lg_ffn!(backend,b,layer.cross_ffn,n)
    return nothing
end

function _lg_fp32!(backend::AbstractBackend, side::_LGSide, n::Int)
    x = _lg_cols(side.fp32_tokens,n)
    side.fp32_tokens === side.tokens || _lg_copy!(backend,x,_lg_cols(side.tokens,n))
    return x
end

function _lg_assignment_project!(backend::AbstractBackend, side::_LGSide, layer::_LGLayer, n::Int)
    x = _lg_fp32!(backend,side,n)
    _lg_linear!(backend,_lg_cols(side.z,n),x,layer.matchability)
    y = _lg_cols(side.projected,n)
    _lg_linear!(backend,y,x,layer.final_proj)
    _lg_scale!(backend,y,0.25f0)
    return nothing
end
