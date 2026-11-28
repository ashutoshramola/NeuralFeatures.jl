function prepare(spec::LightGlue; context::InferenceContext=InferenceContext(),
                 checkpoint_path::Union{Nothing,AbstractString}=nothing)
    return _prepare_lightglue(spec,context,checkpoint_path)
end

function _lg_checkpoint(spec::LightGlue, path::Union{Nothing,AbstractString})
    id = spec.features === :aliked ? :lightglue_aliked : :lightglue_superpoint
    resolved = resolve_checkpoint(checkpoint_info(id); path, verify_hash=true)
    return load_lightglue_weights(resolved,descriptor_dim(spec))
end

_prepare_lightglue(spec::LightGlue, ctx::InferenceContext{CPU,FP32}, path) = PreparedModel(spec,ctx,_lg_checkpoint(spec,path))

function _prepare_lightglue(::LightGlue, ::InferenceContext{CPU}, path)
    throw(ArgumentError("LightGlue CPU supports FP32()"))
end

function _prepare_lightglue(spec::LightGlue, ctx::InferenceContext{CUDABackend}, path)
    ext = _cuda_ext()
    ext === nothing && error("Load CUDA and cuDNN before preparing CUDA LightGlue")
    weights = _lg_checkpoint(spec,path)
    return Base.invokelatest(ext.prepare_lightglue_cuda,spec,ctx,weights)
end

function lightglue_workspace(model::PreparedModel{LightGlue,CPU,FP32}, cap_a::Int, cap_b::Int)
    return LightGlueCPUWorkspace(cap_a,cap_b,descriptor_dim(model.spec))
end

function lightglue_workspace(model::PreparedModel{LightGlue,CUDABackend}, cap_a::Int, cap_b::Int)
    ext = _cuda_ext()
    ext === nothing && error("Load CUDA and cuDNN before creating CUDA LightGlue workspaces")
    return Base.invokelatest(ext.lightglue_cuda_workspace,model,cap_a,cap_b)
end

"""
    workspace(model::PreparedModel{LightGlue}; max_keypoints_a=4096, max_keypoints_b=max_keypoints_a, max_points=nothing)

Allocate reusable buffers for one feature pair. Set `max_points` to give both sides
the same capacity. The standard `height` and `width` keywords are accepted here.
"""
function workspace(model::PreparedModel{LightGlue}; max_keypoints_a::Int=4096, max_keypoints_b::Int=max_keypoints_a,
                   max_points::Union{Nothing,Int}=nothing, height::Int=0, width::Int=0, batch::Int=1)
    batch == 1 || throw(ArgumentError("LightGlue takes one feature pair per workspace"))
    min(height,width) >= 0 || throw(ArgumentError("workspace image sizes must be nonnegative"))
    a,b = max_points === nothing ? (max_keypoints_a,max_keypoints_b) : (max_points,max_points)
    return lightglue_workspace(model,a,b)
end

function _lg_validate_features(spec::LightGlue, features::Features)
    features.family === descriptor_family(spec) || throw(ArgumentError("feature family does not match LightGlue checkpoint"))
    n = size(features.descriptors,2)
    size(features.descriptors,1) == descriptor_dim(spec) || throw(ArgumentError("incorrect LightGlue descriptor width"))
    size(features.keypoints) == (2,n) && length(features.scores) == n || throw(DimensionMismatch("misaligned feature arrays"))
    min(features.image_size...) > 0 || throw(ArgumentError("LightGlue feature image size must be positive"))
    n <= typemax(Int32) || throw(ArgumentError("too many LightGlue keypoints"))
    Base.require_one_based_indexing(features.keypoints,features.descriptors)
    return n
end

function _lg_count_low(::CPU, side::_LGSide, n::Int, limit::Float32, status)
    low = 0
    @inbounds for i in 1:n
        low += _lg_sigmoid(side.confidence[1,i]) < limit
    end
    return low
end

function _lg_prune!(::CPU, side::_LGSide, n::Int, match_limit::Float32, confidence_limit::Float32,
                    use_confidence::Bool, status)
    kept = 0
    @inbounds for i in 1:n
        if _lg_sigmoid(side.z[1,i]) > match_limit ||
           (use_confidence && _lg_sigmoid(side.confidence[1,i]) <= confidence_limit)
            kept += 1
            if kept != i
                for d in axes(side.tokens,1)
                    side.tokens[d,kept] = side.tokens[d,i]
                end
                for d in axes(side.cosines,1)
                    side.cosines[d,kept] = side.cosines[d,i]
                    side.sines[d,kept] = side.sines[d,i]
                end
                side.original[kept] = side.original[i]
            end
        end
    end
    return kept
end

@inline _lg_better(s::Float32, best::Float32, idx::Int32) = s > best || (s == best && iszero(idx))

function _lg_assignment_reduce!(::CPU, a::_LGSide, b::_LGSide, sim, m::Int, cols::Int, offset::Int)
    @inbounds for j in 1:cols
        high, sumexp = -Inf32, 0.0f0
        for i in 1:m
            s = sim[i,j]
            a.lse[i], a.total[i] = _lg_lse_step(a.lse[i],a.total[i],s)
            high,sumexp = _lg_lse_step(high,sumexp,s)
        end
        b.lse[offset+j] = high + log(sumexp)
    end
    return nothing
end

function _lg_assignment_max!(::CPU, a::_LGSide, b::_LGSide, sim, m::Int, cols::Int, offset::Int)
    @inbounds for j in 1:cols
        other = offset+j
        for i in 1:m
            s = _lg_logscore_certainty(sim[i,j],a.lse[i],b.lse[other],a.total[i],b.total[other])
            if _lg_better(s,a.best[i],a.argmax[i])
                a.best[i],a.argmax[i] = s,Int32(other)
            end
            if _lg_better(s,b.best[other],b.argmax[other])
                b.best[other],b.argmax[other] = s,Int32(i)
            end
        end
    end
    return nothing
end

function _lg_finish_lse!(::CPU, a::_LGSide, m::Int)
    @inbounds for i in 1:m
        a.lse[i] += log(a.total[i])
    end
    return nothing
end

function _lg_certainties!(::CPU, side::_LGSide, n::Int)
    @inbounds for i in 1:n
        side.total[i] = _lg_logsigmoid(side.z[1,i])
    end
    return nothing
end

function _lg_collect_matches!(::CPU, ws::LightGlueWorkspace, m::Int, threshold::Float32)
    a,b = ws.a,ws.b
    count = 0
    @inbounds for i in 1:m
        j = a.argmax[i]
        if j != 0 && b.argmax[j] == i
            score = exp(a.best[i])
            if score > threshold
                count += 1
                ws.idx_a[count],ws.idx_b[count],ws.scores[count] = a.original[i],b.original[j],score
            end
        end
    end
    return count
end

function lightglue_log_assignment!(ws::LightGlueWorkspace, m::Int, n::Int; filter_threshold::Float32=0.1f0)
    0 <= m <= size(ws.a.projected,2) && 0 <= n <= size(ws.b.projected,2) ||
        throw(DimensionMismatch("LightGlue assignment workspace capacity exceeded"))
    m > 0 && n > 0 || return 0
    backend,a,b = ws.backend,ws.a,ws.b
    fill!(_lg_prefix(a.lse,m),-Inf32)
    fill!(_lg_prefix(a.total,m),0.0f0)
    tile = size(ws.similarity,2)
    left = transpose(_lg_cols(a.projected,m))
    for j in 1:tile:n
        last = min(n,j+tile-1)
        sim = view(ws.similarity,1:m,1:(last-j+1))
        _lg_mul!(backend,sim,left,view(b.projected,:,j:last))
        _lg_assignment_reduce!(backend,a,b,sim,m,last-j+1,j-1)
    end
    _lg_finish_lse!(backend,a,m)
    # Reuse the reduction buffers to cache one log-certainty per point.
    _lg_certainties!(backend,a,m)
    _lg_certainties!(backend,b,n)
    fill!(_lg_prefix(a.best,m),-Inf32)
    fill!(_lg_prefix(b.best,n),-Inf32)
    fill!(_lg_prefix(a.argmax,m),Int32(0))
    fill!(_lg_prefix(b.argmax,n),Int32(0))
    for j in 1:tile:n
        last = min(n,j+tile-1)
        sim = view(ws.similarity,1:m,1:(last-j+1))
        _lg_mul!(backend,sim,left,view(b.projected,:,j:last))
        _lg_assignment_max!(backend,a,b,sim,m,last-j+1,j-1)
    end
    return _lg_collect_matches!(backend,ws,m,filter_threshold)
end

function _lg_run!(ws::LightGlueWorkspace, weights::LightGlueWeights, spec::LightGlue,
                  fa::Features, fb::Features, m::Int, n::Int)
    ws.stop_layer, ws.active_a, ws.active_b = 0,m,n
    m > 0 && n > 0 || return 0
    backend,a,b = ws.backend,ws.a,ws.b
    _lg_init_side!(backend,a,fa,weights,m)
    _lg_init_side!(backend,b,fb,weights,n)
    original_count = m+n
    use_depth = spec.depth_confidence > 0
    use_width = spec.width_confidence > 0
    for layer in 1:_LG_LAYERS
        params = weights.layers[layer]
        _lg_layer!(ws,params,m,n)
        ws.stop_layer = layer
        layer == _LG_LAYERS && break
        lim = weights.confidence_thresholds[layer]
        if use_depth
            token = weights.token_confidence[layer]
            _lg_linear!(backend,_lg_cols(a.confidence,m),_lg_fp32!(backend,a,m),token)
            _lg_linear!(backend,_lg_cols(b.confidence,n),_lg_fp32!(backend,b,n),token)
            low = _lg_count_low(backend,a,m,lim,ws.status) + _lg_count_low(backend,b,n,lim,ws.status)
            1.0f0 - Float32(low)/Float32(original_count) > spec.depth_confidence && break
        end
        if use_width
            # Apply upstream CPU-oracle pruning on both backends. Its CUDA
            # performance cutoff changes adaptive stops and match results.
            match_limit = 1.0f0 - spec.width_confidence
            _lg_linear!(backend,_lg_cols(a.z,m),_lg_fp32!(backend,a,m),params.matchability)
            m = _lg_prune!(backend,a,m,match_limit,lim,use_depth,ws.status)
            _lg_linear!(backend,_lg_cols(b.z,n),_lg_fp32!(backend,b,n),params.matchability)
            n = _lg_prune!(backend,b,n,match_limit,lim,use_depth,ws.status)
            ws.active_a, ws.active_b = m,n
            (m == 0 || n == 0) && return 0
        end
    end
    params = weights.layers[ws.stop_layer]
    _lg_assignment_project!(backend,a,params,m)
    _lg_assignment_project!(backend,b,params,n)
    return lightglue_log_assignment!(ws,m,n;filter_threshold=spec.filter_threshold)
end

_lg_activate!(::CPU) = nothing
_lg_complete!(::CPU) = nothing

function _lg_owned_matches(ws::LightGlueCPUWorkspace, n::Int)
    return SparseMatches(copy(_lg_prefix(ws.idx_a,n)),copy(_lg_prefix(ws.idx_b,n)),copy(_lg_prefix(ws.scores,n)))
end

function _lg_validate_output(::CPU, out::SparseMatches)
    Base.require_one_based_indexing(out.indices_a,out.indices_b,out.scores)
    return nothing
end

function _lg_copy_matches!(out::SparseMatches, ws::LightGlueWorkspace, n::Int)
    min(length(out.indices_a),length(out.indices_b),length(out.scores)) >= n || throw(DimensionMismatch("LightGlue output capacity is too small"))
    a,b,s = _lg_prefix(out.indices_a,n),_lg_prefix(out.indices_b,n),_lg_prefix(out.scores,n)
    if n > 0
        copyto!(a,_lg_prefix(ws.idx_a,n))
        copyto!(b,_lg_prefix(ws.idx_b,n))
        copyto!(s,_lg_prefix(ws.scores,n))
    end
    return SparseMatches(a,b,s)
end

function _lg_match!(finish::F, ws::LightGlueWorkspace{B}, model::PreparedModel{LightGlue,B},
                    a::Features, b::Features) where {F,B}
    m,n = _lg_validate_features(model.spec,a),_lg_validate_features(model.spec,b)
    ws.backend == model.context.backend || throw(ArgumentError("LightGlue workspace backend or device differs"))
    size(ws.a.input,1) == size(ws.b.input,1) == descriptor_dim(model.spec) &&
        eltype(ws.a.tokens) === eltype(model.weights.layers[1].qkv.weight) ||
        throw(ArgumentError("LightGlue workspace descriptor width or precision differs"))
    m <= size(ws.a.tokens,2) && n <= size(ws.b.tokens,2) || throw(DimensionMismatch("LightGlue workspace capacity exceeded"))
    return _with_lease(ws) do leased
        _lg_activate!(leased.backend)
        try
            count = _lg_run!(leased,model.weights,model.spec,a,b,m,n)
            return finish(leased,count)
        finally
            _lg_complete!(leased.backend)
        end
    end
end

function match_features(model::PreparedModel{LightGlue}, a::Features, b::Features)
    m,n = _lg_validate_features(model.spec,a),_lg_validate_features(model.spec,b)
    return match_features!(lightglue_workspace(model,m,n),model,a,b)
end

match_features!(ws::LightGlueWorkspace{B}, model::PreparedModel{LightGlue,B}, a::Features, b::Features) where {B} =
    _lg_match!(_lg_owned_matches,ws,model,a,b)

function match_features!(out::SparseMatches, ws::LightGlueWorkspace{B}, model::PreparedModel{LightGlue,B},
                         a::Features, b::Features) where {B<:AbstractBackend}
    _lg_validate_output(ws.backend,out)
    return _lg_match!(ws,model,a,b) do leased,n
        _lg_copy_matches!(out,leased,n)
    end
end

function match_features!(out::SparseMatches, ws::AbstractWorkspace, model::PreparedModel{LightGlue},
                         a::Features, b::Features)
    throw(ArgumentError("expected a LightGlue workspace for the matcher's backend"))
end
