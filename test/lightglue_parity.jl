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

# Largest error of the attention exponential in units of the Float32 spacing at the exact value.
function _lg_test_exp_error(bits)
    worst = 0.0
    for u in bits
        x = reinterpret(Float32,u)
        exact = exp(Float64(x))
        worst = max(worst,abs(NeuralFeatures._exp_nonpositive(x)-exact)/eps(Float32(exact)))
    end
    return worst
end

_lg_test_flush(x) = issubnormal(x) ? 0f0 : x

function _lg_test_softmax(scores,scale)
    p = similar(scores)
    for j in axes(scores,2)
        scaled = scores[:,j] .* scale
        weights = _lg_test_flush.(exp.(scaled .- maximum(scaled)))
        p[:,j] .= _lg_test_flush.(weights .* inv(Float32(sum(Float64,weights))))
    end
    return p
end

# Same NaN positions, and at most two Float32 steps apart elsewhere.
_lg_test_close(a,b) = all(zip(a,b)) do (x,y)
    isnan(y) ? isnan(x) : abs(x-y) <= 2eps(max(abs(x),abs(y)))
end

@testset "CPU attention softmax" begin
    nf = NeuralFeatures
    # Exact to one step down to the smallest normal result, and zero below it.
    lowest = nextfloat(log(floatmin(Float32)))
    @test _lg_test_exp_error(0x80000000:UInt32(97):reinterpret(UInt32,lowest)) <= 1
    @test _lg_test_exp_error(reinterpret(UInt32,-87f0):UInt32(1):reinterpret(UInt32,lowest)) <= 1
    @test nf._exp_nonpositive(lowest) >= floatmin(Float32)
    @test nf._exp_nonpositive(0f0) == nf._exp_nonpositive(-0f0) == 1f0
    @test all(iszero,nf._exp_nonpositive.(Float32[nextfloat(lowest,-1),-95,-104,-1000,-1f30,-Inf]))
    @test isnan(nf._exp_nonpositive(NaN32))

    rng = Random.MersenneTwister(7)
    scores = randn(rng,Float32,640,64)
    scores[:,17:40] .*= 60f0
    scores[9,3] = NaN32
    scores[9,20] = Inf32
    scores[9,21] = -Inf32
    scores[:,22] .= -Inf32
    scores[:,23] .= NaN32
    padded = fill(-7f0,700,66)
    padded[1:640,1:64] .= scores
    serial,threaded = copy(padded),copy(padded)
    nf._attention_softmax_cols!(1,64,serial,640,0.5f0)
    nf._attention_softmax!(threaded,640,64,0.5f0)
    Threads.threadpoolsize() == 1 || @test !isempty(nf._ATTENTION_SOFTMAX_COLS.wake)
    @test isequal(threaded,serial)
    @test all(==(-7f0),threaded[641:end,:]) && all(==(-7f0),threaded[:,65:end])
    p = threaded[1:640,1:64]
    @test _lg_test_close(p,_lg_test_softmax(scores,0.5f0))
    @test all(j -> all(isnan,p[:,j]),(3,20,22,23)) && count(isnan,p) == 4*640
    @test p[9,21] == 0 && !any(issubnormal,p)
    @test any(x -> 0 < x < 1f-37,p)

    # Huge equal scores and a scale that rounds: subtracting the maximum must still give zero.
    for s in (-1f10,1f10,2.3f20)
        flat = fill(s,40,2)
        nf._attention_softmax!(flat,40,2,0.3f0)
        @test all(==(1f0/40),flat)
    end

    # Each small weight is below half an ulp of the large one, but together they count.
    tail = fill(-17f0,8192,2)
    tail[1,:] .= 0f0
    nf._attention_softmax!(tail,8192,2,1f0)
    @test all(x -> abs(x-1/(1+8191*exp(-17.0))) <= eps(1f0),tail[1,:])
end

@testset "CPU attention on large inputs" begin
    rng = Random.MersenneTwister(11)
    d,nq,nk,tile = 32,150,700,64
    q,k,v = randn(rng,Float32,d,nq),randn(rng,Float32,d,nk),randn(rng,Float32,d,nk)
    scratch = fill(NaN32,nk+50,tile)
    out = similar(q)
    # Naming the module keeps the call static, so views are not boxed.
    attend!(o,q,k,v,s) = NeuralFeatures.sdpa!(o,q,k,v,s;num_heads=4)
    @test attend!(out,q,k,v,scratch) === out
    @test maximum(abs,out-_lg_test_attention(q,k,v,4)) <= 2f-6
    @test _lg_test_alloc(() -> attend!(out,q,k,v,scratch)) == 0
    # A scratch view takes the serial path.
    @test attend!(similar(q),q,k,v,view(scratch,:,:)) == out
    @test maximum(abs,attend!(similar(q),q,k,v,zeros(Float32,nk,7))-out) <= 2f-6
    @test maximum(abs,attend!(similar(k),k,q,q,scratch)-_lg_test_attention(k,q,q,4)) <= 2f-6
    @test maximum(abs,attend!(similar(k),k,k,v,scratch)-_lg_test_attention(k,k,v,4)) <= 2f-6

    # Views into buffers with spare rows and columns, as LightGlue passes them.
    function spare(x)
        buffer = fill(-7f0,size(x) .+ (3,20))
        return copyto!(view(buffer,axes(x)...),x)
    end
    oview,qview,kview,vview = spare(q),spare(q),spare(k),spare(v)
    @test maximum(abs,attend!(oview,qview,kview,vview,scratch)-out) <= 2f-6
    @test all(==(-7f0),parent(oview)[d+1:end,:]) && all(==(-7f0),parent(oview)[:,nq+1:end])
    @test _lg_test_alloc(() -> attend!(oview,qview,kview,vview,scratch)) == 0

    # One key wins by more than the exponential can represent, so its value is copied.
    onehot = zeros(Float32,d,d)
    for i in 1:d
        onehot[i,i] = 40f0
    end
    keys,values = zeros(Float32,d,nk),copy(v)
    keys[:,1:d] .= onehot
    query = repeat(onehot[:,1:8] .+ onehot[:,9:16] .+ onehot[:,17:24] .+ onehot[:,25:32],1,20)
    winner(row,j) = 8*((row-1)÷8)+mod1(j,8)
    @test attend!(similar(query),query,keys,values,scratch) == [values[i,winner(i,j)] for i in 1:d, j in axes(query,2)]

    # Subnormal weights count as zero, which still turns an infinite value into NaN.
    far = zeros(Float32,d,nk)
    far[1,:] .= -95f0
    far[1,3] = 0f0
    first_only = zeros(Float32,d,nq)
    first_only[1,:] .= 1f0
    huge = fill(1f0,d,nk)
    huge[1,3] = 0f0
    huge[1,4:end] .= 1f38
    small(o,values) = NeuralFeatures.sdpa!(o,first_only,far,values,scratch;num_heads=4,scale=1f0)
    @test all(iszero,small(similar(q),huge)[1,:])
    huge[1,9] = Inf32
    @test all(isnan,small(similar(q),huge)[1,:])

    # A non-finite query or key spoils only its own head, and a query only its own column.
    for bad in (NaN32,Inf32,-Inf32)
        q2,k2 = copy(q),copy(k)
        q2[2,70] = bad
        @test isequal(isnan.(attend!(similar(q),q2,k,v,scratch)),[i <= 8 && j == 70 for i in 1:d, j in 1:nq])
        k2[10,5] = bad
        o = attend!(similar(q),q,k2,v,scratch)
        @test all(isfinite,o[[1:8;17:d],:])
        isnan(bad) ? (@test all(isnan,o[9:16,:])) : (@test any(isnan,o[9:16,:]) && any(isfinite,o[9:16,:]))
    end

    @test size(attend!(zeros(Float32,d,0),zeros(Float32,d,0),k,v,scratch)) == (d,0)
    @test all(iszero,attend!(fill(1f0,d,nq),q,zeros(Float32,d,0),zeros(Float32,d,0),scratch))
    @test_throws DimensionMismatch attend!(out,q,k,v,zeros(Float32,nk-1,tile))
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
        # Float32 rounding grows over the nine layers and depends on the CPU and on the number of
        # BLAS threads. The PyTorch values have such errors too: for ALIKED they are up to 4f-4
        # from a Float64 run. These limits are about 1.5 times the largest differences seen on
        # five CPU types with 1 to 32 BLAS threads. The relative error also catches small errors
        # that are spread over all values, which the largest difference can miss.
        limit = key === :superpoint ? 5f-4 : 1.5f-3
        for (tokens,name) in ((ws.a.tokens,"final_desc0"),(ws.b.tokens,"final_desc1"))
            expected = _lg_test_float(g,prefix*name)
            @test maximum(abs,tokens-expected) < limit
            @test tokens ≈ expected rtol=3f-5
        end
        sim = transpose(ws.a.projected)*ws.b.projected
        assignment = zeros(Float32,m+1,n+1)
        nf.lightglue_log_assignment!(assignment,sim,vec(ws.a.z),vec(ws.b.z),zeros(Float32,m),zeros(Float32,n))
        @test all(isapprox.(assignment,_lg_test_float(g,prefix*"log_assignment");atol=1f-3,rtol=1f-4))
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
