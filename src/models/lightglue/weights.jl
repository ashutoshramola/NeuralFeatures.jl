const _LG_DIM = 256
const _LG_HEADS = 4
const _LG_HEAD_DIM = _LG_DIM ÷ _LG_HEADS
const _LG_LAYERS = 9

struct _LGLinear{M,V}
    weight::M
    bias::V
end

struct _LGFFN{L,V}
    input::L
    gamma::V
    beta::V
    output::L
end

struct _LGLayer{L,F,S}
    qkv::L
    self_out::L
    self_ffn::F
    cross_qk::L
    cross_v::L
    cross_out::L
    cross_ffn::F
    final_proj::S
    matchability::S
end

struct LightGlueWeights{L,S,F,I}
    layers::NTuple{_LG_LAYERS,L}
    token_confidence::NTuple{_LG_LAYERS-1,S}
    confidence_thresholds::NTuple{_LG_LAYERS,Float32}
    posenc::F
    input_proj::I
end

function _lg_tensor(sf::SafeTensors.SafeTensorsFile, name::String, shape::NTuple{N,Int}) where {N}
    desc = SafeTensors.tensor_info(sf, name)
    desc.dtype === :F32 && desc.shape == shape || throw(ArgumentError("invalid LightGlue tensor $name, expected F32 with shape $shape"))
    return SafeTensors.read_tensor(sf, name)::Array{Float32,N}
end

function _lg_load_linear(sf::SafeTensors.SafeTensorsFile, key::String, dout::Int, din::Int)
    raw = _lg_tensor(sf, "$key.weight", (dout,din))
    return _LGLinear(collect(transpose(raw)), _lg_tensor(sf, "$key.bias", (dout,)))
end

function _lg_load_qkv(sf::SafeTensors.SafeTensorsFile, key::String)
    raw = _lg_tensor(sf, "$key.weight", (_LG_DIM*3,_LG_DIM))
    bias = _lg_tensor(sf, "$key.bias", (_LG_DIM*3,))
    w, b = Matrix{Float32}(undef, 3*_LG_DIM, _LG_DIM), similar(bias)
    # The source interleaves Q, K, V within each head dimension.
    @inbounds for p in 1:3, i in 1:_LG_DIM
        src, dst = 3*(i-1)+p, (p-1)*_LG_DIM+i
        b[dst] = bias[src]
        for j in 1:_LG_DIM
            w[dst,j] = raw[j,src]
        end
    end
    return _LGLinear(w, b)
end

function _lg_load_ffn(sf::SafeTensors.SafeTensorsFile, key::String)
    return _LGFFN(_lg_load_linear(sf, "$key.0", 512, 512),
                 _lg_tensor(sf, "$key.1.weight", (512,)), _lg_tensor(sf, "$key.1.bias", (512,)),
                 _lg_load_linear(sf, "$key.3", 256, 512))
end

function _lg_load_layer(sf::SafeTensors.SafeTensorsFile, i::Int)
    self = haskey(sf.tensors, "transformers.$i.self_attn.Wqkv.weight") ? "transformers.$i.self_attn" : "self_attn.$i"
    cross = haskey(sf.tensors, "transformers.$i.cross_attn.to_qk.weight") ? "transformers.$i.cross_attn" : "cross_attn.$i"
    final = "log_assignment.$i"
    return _LGLayer(_lg_load_qkv(sf, "$self.Wqkv"), _lg_load_linear(sf, "$self.out_proj", 256, 256),
                    _lg_load_ffn(sf, "$self.ffn"), _lg_load_linear(sf, "$cross.to_qk", 256, 256),
                    _lg_load_linear(sf, "$cross.to_v", 256, 256), _lg_load_linear(sf, "$cross.to_out", 256, 256),
                    _lg_load_ffn(sf, "$cross.ffn"), _lg_load_linear(sf, "$final.final_proj", 256, 256),
                    _lg_load_linear(sf, "$final.matchability", 1, 256))
end

function load_lightglue_weights(path::AbstractString, input_dim::Int)
    input_dim in (128,256) || throw(ArgumentError("unsupported LightGlue input descriptor width $input_dim"))
    sf = SafeTensors.load_safetensors(path)
    layers = ntuple(i -> _lg_load_layer(sf, i-1), Val(_LG_LAYERS))
    confidence = ntuple(i -> _lg_load_linear(sf, "token_confidence.$(i-1).token.0", 1, _LG_DIM), Val(_LG_LAYERS-1))
    limits = if haskey(sf.tensors, "confidence_thresholds")
        thresholds = _lg_tensor(sf, "confidence_thresholds", (_LG_LAYERS,))
        ntuple(i -> thresholds[i], Val(_LG_LAYERS))
    else
        # Original release files may omit the registered buffer.
        ntuple(i -> Float32(0.8 + 0.1 * exp(-4.0 * (i-1) / _LG_LAYERS)), Val(_LG_LAYERS))
    end
    if input_dim == 256 && haskey(sf.tensors, "input_proj.weight")
        throw(ArgumentError("LightGlue SuperPoint expects an identity input projection"))
    end
    projection = input_dim == 256 ? nothing : _lg_load_linear(sf, "input_proj", 256, 128)
    return LightGlueWeights(layers, confidence, limits,
                            collect(transpose(_lg_tensor(sf, "posenc.Wr.weight", (_LG_HEAD_DIM÷2,2)))), projection)
end
