# Phase 2A's golden export includes I32 indices. The runtime checkpoint reader
# supports model dtypes only, so decode those test tensors by reinterpreting the
# same four-byte payloads in memory.
function _lg_test_golden(path)
    st = NeuralFeatures.SafeTensors
    bytes = read(path)
    hlen = Int(ltoh(only(reinterpret(UInt64,view(bytes,1:8)))))
    header = String(bytes[9:8+hlen])
    adapted = replace(header,"\"dtype\":\"I32\"" => "\"dtype\":\"F32\"")
    @assert ncodeunits(adapted) == hlen
    copyto!(bytes,9,codeunits(adapted),1,hlen)
    md,ts,names = st._parse_header(bytes,9,8+hlen)
    return st.SafeTensorsFile(path,bytes,9+hlen,md,ts,names)
end

_lg_test_float(g,key) = NeuralFeatures.SafeTensors.read_tensor(g,key)
_lg_test_int(g,key) = reinterpret(Int32,_lg_test_float(g,key))

function _lg_test_features(g, family, left::Bool)
    if family === :superpoint
        suffix = left ? "a" : "b"
        xy = _lg_test_float(g,"sp_case1_kpts_$suffix")
        desc = _lg_test_float(g,"sp_case1_descs_$suffix")
        tag = NeuralFeatures.SuperPointDescriptor()
    else
        suffix = left ? "0" : "1"
        xy = _lg_test_float(g,"lg_al_kpts$suffix")
        desc = _lg_test_float(g,"lg_al_descs$suffix")
        tag = NeuralFeatures.ALIKEDDescriptor()
    end
    return NeuralFeatures.Features(tag,xy .+ 1.0f0,zeros(Float32,size(desc,2)),desc,(128,160))
end

function _lg_test_alloc(f::F) where {F}
    f()
    f()
    return @allocated f()
end

function _lg_test_match_alloc(out, ws, model, a, b)
    NeuralFeatures.match_features!(out,ws,model,a,b)
    return @allocated NeuralFeatures.match_features!(out,ws,model,a,b)
end

_lg_test_erf(x::Float32) = ccall((:erff,Base.Math.libm),Float32,(Float32,),x)

function _lg_test_attention(q,k,v,heads)
    out = similar(q)
    hd = size(q,1)÷heads
    for h in 1:heads, j in axes(q,2)
        rows = (h-1)*hd+1:h*hd
        logits = [sum(Float64(q[i,j])*k[i,t] for i in rows)/sqrt(hd) for t in axes(k,2)]
        p = exp.(logits .- maximum(logits))
        p ./= sum(p)
        for i in rows
            out[i,j] = sum(p[t]*v[i,t] for t in axes(v,2))
        end
    end
    return out
end

function _lg_test_assignment(sim,za,zb)
    m,n = size(sim)
    mat = zeros(Float64,m+1,n+1)
    for i in 1:m, j in 1:n
        a = exp(Float64(sim[i,j]))
        pa = a / sum(exp(Float64(s)) for s in sim[i,:])
        pb = a / sum(exp(Float64(s)) for s in sim[:,j])
        mat[i,j] = log(pa*pb / (1+exp(-Float64(za[i]))) / (1+exp(-Float64(zb[j]))))
    end
    for i in 1:m
        mat[i,n+1] = -log1p(exp(Float64(za[i])))
    end
    for j in 1:n
        mat[m+1,j] = -log1p(exp(Float64(zb[j])))
    end
    return mat
end

@testset "LightGlue CPU transformer primitives" begin
    nf = NeuralFeatures
    x = reshape(Float32[-2,3,-1,2,0.1,-0.2,6,8,3,3,3,3],4,3)
    out = similar(x)
    gamma = Float32[1,-0.5,2,1.5]
    beta = Float32[0.25,0,-1,0.5]
    expected = similar(x)
    for j in axes(x,2)
        values = Float64.(x[:,j])
        delta = values .- sum(values)/length(values)
        expected[:,j] .= delta ./ sqrt(sum(abs2,delta)/length(delta)+1f-5) .* gamma .+ beta
    end
    @test nf.layernorm!(out,x,gamma,beta) === out
    @test out ≈ expected atol=2f-6
    @test _lg_test_alloc(() -> nf.layernorm!(out,x,gamma,beta)) == 0
    @test maximum(x -> abs(nf.erff(x)-_lg_test_erf(x)), range(-5f0,5f0;length=4001)) <= 1f-7
    @test isequal(nf.erff(-0f0),-0f0)
    @test nf.erff(Inf32) == 1f0 && nf.erff(-Inf32) == -1f0 && isnan(nf.erff(NaN32))
    @test nf.gelu!(out,x) === out
    @test out ≈ 0.5f0 .* x .* (1f0 .+ _lg_test_erf.(x .* 0.70710678f0)) atol=1f-7
    @test _lg_test_alloc(() -> nf.gelu!(out,x)) == 0
    @test nf.layernorm_gelu!(out,x,gamma,beta) ≈ nf.gelu!(similar(out),expected) atol=2f-6
    @test _lg_test_alloc(() -> nf.layernorm_gelu!(out,x,gamma,beta)) == 0

    q = reshape(Float32.(1:18),6,3)
    ct,st = reshape(Float32[0,1,0],1,3),reshape(Float32[1,0,-1],1,3)
    target = similar(q)
    for j in 1:3, i in 1:2:6
        target[i,j] = q[i,j]*ct[j]-q[i+1,j]*st[j]
        target[i+1,j] = q[i+1,j]*ct[j]+q[i,j]*st[j]
    end
    rotated = copy(q)
    @test nf.rotary_embed_2d!(rotated,ct,st;head_dim=2,num_heads=3) == target
    r3 = reshape(copy(q),2,3,3)
    @test reshape(nf.rotary_embed_2d!(r3,ct,st;head_dim=2,num_heads=3),6,3) == target
    @test _lg_test_alloc(() -> nf.rotary_embed_2d!(rotated,ct,st;head_dim=2,num_heads=3)) == 0

    qa = q ./ 5f0
    kb = reshape(Float32.(1:24),6,4) ./ 6f0
    vb = reverse(kb;dims=1) .- 2f0
    sdpa_scratch = zeros(Float32,5,2)
    for (query,key,value) in ((qa,kb,vb),(kb,qa,qa),(qa,qa,qa))
        o = similar(query)
        @test nf.sdpa!(o,query,key,value,sdpa_scratch;num_heads=3) ≈ _lg_test_attention(query,key,value,3) atol=2f-6
        @test _lg_test_alloc(() -> nf.sdpa!(o,query,key,value,sdpa_scratch;num_heads=3)) == 0
    end
    @test all(iszero,nf.sdpa!(similar(qa),qa,zeros(Float32,6,0),zeros(Float32,6,0),sdpa_scratch;num_heads=3))

    sim = Float32[1 4 -2; 2 0 1]
    za,zb = Float32[0,-1],Float32[0.5,-1,1]
    assignment = zeros(Float32,3,4)
    ra,rb = zeros(Float32,2),zeros(Float32,3)
    @test nf.lightglue_log_assignment!(assignment,sim,za,zb,ra,rb) ≈ _lg_test_assignment(sim,za,zb) atol=2f-6
    @test _lg_test_alloc(() -> nf.lightglue_log_assignment!(assignment,sim,za,zb,ra,rb)) == 0

    # Equal scores spanning two stripes still choose the smallest index.
    ws = nf.LightGlueCPUWorkspace(4,130)
    fill!(ws.a.projected,0); fill!(ws.b.projected,0)
    fill!(ws.a.z,0); fill!(ws.b.z,0)
    ws.a.original .= 10:13
    ws.b.original .= 20:149
    @test nf.lightglue_log_assignment!(ws,4,130;filter_threshold=0f0) == 1
    @test (ws.idx_a[1],ws.idx_b[1]) == (10,20)
    @test ws.scores[1] ≈ 0.25f0/(4*130) atol=1f-9
    @test _lg_test_alloc(() -> nf.lightglue_log_assignment!(ws,4,130;filter_threshold=0f0)) == 0
end

function _lg_test_full_stages!(ws,model,a,b,g,prefix,m,n)
    nf = NeuralFeatures
    w = model.weights
    nf._lg_init_side!(ws.backend,ws.a,a,w,m)
    nf._lg_init_side!(ws.backend,ws.b,b,w,n)
    @test ws.a.normalized ≈ _lg_test_float(g,prefix*"nkpts0") atol=1f-6
    @test ws.b.normalized ≈ _lg_test_float(g,prefix*"nkpts1") atol=1f-6
    @test ws.a.cosines[:, 1:m] ≈ _lg_test_float(g, prefix*"pos0_cos") atol=1f-6
    @test ws.a.sines[:, 1:m] ≈ _lg_test_float(g, prefix*"pos0_sin") atol=1f-6
    nf._lg_layer!(ws,w.layers[1],m,n)
    @test maximum(abs,ws.a.tokens-_lg_test_float(g,prefix*"layer0_desc0")) < 5f-4
    @test maximum(abs,ws.b.tokens-_lg_test_float(g,prefix*"layer0_desc1")) < 5f-4
end

function _lg_test_weight_layout(path)
    st = NeuralFeatures.SafeTensors
    current = st.load_safetensors(path)
    layouts = current.tensors
    legacy_layouts = Dict(
        replace(name,"transformers.0.self_attn."=>"self_attn.0.",
                     "transformers.0.cross_attn."=>"cross_attn.0.") => info for (name,info) in layouts
    )
    legacy = st.SafeTensorsFile(current.path,current.buffer,current.data_start,current.metadata,
                                legacy_layouts,collect(keys(legacy_layouts)))
    canonical = NeuralFeatures._lg_load_layer(current,0)
    converted = NeuralFeatures._lg_load_layer(legacy,0)
    @test converted.qkv.weight == canonical.qkv.weight
    @test converted.qkv.bias == canonical.qkv.bias
    @test converted.cross_v.weight == canonical.cross_v.weight
    w = st.read_tensor(current,"transformers.0.self_attn.Wqkv.weight")
    b = st.read_tensor(current,"transformers.0.self_attn.Wqkv.bias")
    @test all(view(canonical.qkv.weight,(p-1)*256+1:p*256,:) == transpose(view(w,:,p:3:768)) for p in 1:3)
    @test all(view(canonical.qkv.bias,(p-1)*256+1:p*256) == view(b,p:3:768) for p in 1:3)
end

function _lg_test_pair(g,root,key,adaptive::Bool)
    nf = NeuralFeatures
    prefix = (key === :superpoint ? "lg_sp_" : "lg_al_") * (adaptive ? "adapt_" : "full_")
    spec = nf.LightGlue(key; depth_confidence=(adaptive ? 0.95f0 : -1f0),
                       width_confidence=(adaptive ? 0.99f0 : -1f0))
    model = nf.prepare(spec;checkpoint_path=joinpath(root,"lightglue_$(key).safetensors"))
    a,b = _lg_test_features(g,key,true),_lg_test_features(g,key,false)
    m,n = size(a.keypoints,2),size(b.keypoints,2)
    ws = nf.workspace(model;max_keypoints_a=m,max_keypoints_b=n,height=128,width=160)
    out = nf.SparseMatches(zeros(Int32,m),zeros(Int32,m),zeros(Float32,m))
    if !adaptive
        _lg_test_full_stages!(ws,model,a,b,g,prefix,m,n)
    end
    matches = nf.match_features!(out,ws,model,a,b)
    @test ws.stop_layer == only(_lg_test_int(g,prefix*"stop_layer"))
    @test matches.indices_a == _lg_test_int(g,prefix*"idx_a") .+ Int32(1)
    @test matches.indices_b == _lg_test_int(g,prefix*"idx_b") .+ Int32(1)
    @test matches.scores ≈ _lg_test_float(g,prefix*"scores") atol=5f-5 rtol=5f-4
    if !adaptive
        @test maximum(abs,ws.a.tokens-_lg_test_float(g,prefix*"final_desc0")) < 5f-4
        @test maximum(abs,ws.b.tokens-_lg_test_float(g,prefix*"final_desc1")) < 5f-4
        sim = transpose(ws.a.projected)*ws.b.projected
        assignment = zeros(Float32,m+1,n+1)
        nf.lightglue_log_assignment!(assignment,sim,vec(ws.a.z),vec(ws.b.z),zeros(Float32,m),zeros(Float32,n))
        @test all(isapprox.(assignment,_lg_test_float(g,prefix*"log_assignment");atol=5f-4,rtol=5f-5))
    end
    owned = nf.match_features!(ws,model,a,b)
    @test owned.indices_a == matches.indices_a && owned.indices_b == matches.indices_b && owned.scores == matches.scores
    @test _lg_test_match_alloc(out,ws,model,a,b) == 0

    empty = nf.Features(a.family,zeros(Float32,2,0),Float32[],zeros(Float32,size(a.descriptors,1),0),a.image_size)
    @test isempty(nf.match_features!(out,ws,model,empty,b).scores)
    @test ws.stop_layer == 0
    @test isempty(nf.match_features(model,a,empty).indices_a)
    wrong = nf.Features(nf.XFeatDescriptor(),a.keypoints,a.scores,a.descriptors,a.image_size)
    @test_throws ArgumentError nf.match_features!(out,ws,model,wrong,b)
    bad_width = nf.Features(a.family,a.keypoints,a.scores,zeros(Float32,64,m),a.image_size)
    @test_throws ArgumentError nf.match_features!(out,ws,model,bad_width,b)
    @test_throws DimensionMismatch nf.match_features!(out,nf.workspace(model;max_points=1),model,a,b)
    nf._acquire_lease!(ws)
    try
        @test_throws ErrorException nf.match_features!(out,ws,model,a,b)
    finally
        nf._release_lease!(ws)
    end
    @test nf.match_features!(out,ws,model,a,b).indices_a == owned.indices_a
    if !adaptive
        @test_throws DimensionMismatch nf.match_features!(nf.SparseMatches(Int32[],Int32[],Float32[]),ws,model,a,b)
        prune_only = nf.PreparedModel(nf.LightGlue(key;depth_confidence=-1f0),model.context,model.weights)
        bias = first(model.weights.layers).matchability.bias
        old = only(bias)
        try
            fill!(bias,-1000f0)
            @test isempty(nf.match_features!(out,ws,prune_only,a,b).scores)
            @test (ws.stop_layer,ws.active_a,ws.active_b) == (1,0,0)
        finally
            fill!(bias,old)
        end
    end
end

@testset "LightGlue CPU checkpoint parity" begin
    root = joinpath(@__DIR__,"fixtures","downloads")
    golden = joinpath(root,"phase2a_golden.safetensors")
    for key in (:superpoint,:aliked)
        @testset "$key" begin
            checkpoint = joinpath(root,"lightglue_$(key).safetensors")
            if isfile(golden) && isfile(checkpoint)
                g = _lg_test_golden(golden)
                _lg_test_weight_layout(checkpoint)
                for adaptive in (false,true)
                    @testset "adaptive=$adaptive" begin
                        _lg_test_pair(g,root,key,adaptive)
                    end
                end
            else
                _record_skip!("LightGlue CPU checkpoint parity ($key)", "downloaded fixtures not present in $root")
            end
        end
    end
end
