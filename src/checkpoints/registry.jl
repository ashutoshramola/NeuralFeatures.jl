"""
    CheckpointSpec

Metadata descriptor for a supported pretrained model checkpoint, including upstream revision,
SHA-256 verification digests, and explicit licensing/redistribution metadata.
"""
struct CheckpointSpec
    id::Symbol
    architecture::Symbol
    variant::Symbol
    upstream_repo::String
    upstream_commit::String
    source_sha256::String
    safetensors_sha256::String
    format::Symbol
    license_spdx::String
    commercial_use::Bool
    terms_url::String
    artifact_name::Union{Nothing,String}
    implemented::Bool
end

const _CHECKPOINT_REGISTRY = (
    CheckpointSpec(
        :xfeat,
        :xfeat,
        :default,
        "verlab/accelerated_features",
        "e92685f57f8318b18725c5c8c0bd28c7fe188d9a",
        "0f5187fd7bedd26c7fe6acc9685444493a165a35ecc087b33c2db3627f3ea10b",
        "d094564230ecab7d3984c0fae055dce9e80050c0fd2fdcf96b165576af5e8571",
        :safetensors,
        "Apache-2.0",
        true,
        "https://github.com/verlab/accelerated_features/blob/e92685f57f8318b18725c5c8c0bd28c7fe188d9a/LICENSE",
        "xfeat",
        false,
    ),
    CheckpointSpec(
        :aliked_n16,
        :aliked,
        :n16,
        "Shiaoming/ALIKED",
        "main",
        "",
        "",
        :safetensors,
        "BSD-3-Clause",
        true,
        "https://github.com/Shiaoming/ALIKED/blob/main/LICENSE",
        "aliked_n16",
        false,
    ),
    CheckpointSpec(
        :superpoint,
        :superpoint,
        :default,
        "magicleap/SuperPointPretrainedNetwork",
        "master",
        "",
        "",
        :safetensors,
        "LicenseRef-MagicLeap-NonCommercial",
        false,
        "https://github.com/magicleap/SuperPointPretrainedNetwork/blob/master/LICENSE",
        nothing,
        false,
    ),
    CheckpointSpec(
        :lightglue_aliked,
        :lightglue,
        :aliked,
        "cvg/LightGlue",
        "main",
        "",
        "",
        :safetensors,
        "Apache-2.0",
        true,
        "https://github.com/cvg/LightGlue/blob/main/LICENSE",
        "lightglue_aliked",
        false,
    ),
    CheckpointSpec(
        :lightglue_superpoint,
        :lightglue,
        :superpoint,
        "cvg/LightGlue",
        "main",
        "",
        "",
        :safetensors,
        "LicenseRef-LightGlue-SuperPoint-Weights",
        false,
        "https://github.com/cvg/LightGlue/blob/main/README.md#license",
        nothing,
        false,
    ),
    CheckpointSpec(
        :loftr_outdoor,
        :loftr,
        :outdoor,
        "zju3dv/LoFTR",
        "master",
        "",
        "",
        :safetensors,
        "Apache-2.0",
        true,
        "https://github.com/zju3dv/LoFTR/blob/master/LICENSE",
        "loftr_outdoor",
        false,
    ),
    CheckpointSpec(
        :eloftr_outdoor,
        :eloftr,
        :outdoor,
        "zju3dv/EfficientLoFTR",
        "main",
        "",
        "",
        :safetensors,
        "LicenseRef-EfficientLoFTR-Registration",
        false,
        "https://github.com/zju3dv/EfficientLoFTR/blob/main/LICENSE",
        nothing,
        false,
    ),
    CheckpointSpec(
        :tiny_roma,
        :tiny_roma,
        :outdoor,
        "Parskatt/RoMa",
        "main",
        "",
        "",
        :safetensors,
        "MIT",
        true,
        "https://github.com/Parskatt/RoMa/blob/main/LICENSE",
        "tiny_roma",
        false,
    ),
    CheckpointSpec(
        :roma_outdoor,
        :roma,
        :outdoor,
        "Parskatt/RoMa",
        "main",
        "",
        "",
        :safetensors,
        "MIT",
        true,
        "https://github.com/Parskatt/RoMa/blob/main/LICENSE",
        "roma_outdoor",
        false,
    ),
)

"""
    checkpoints() -> Tuple{Vararg{CheckpointSpec}}

Return all registered model checkpoint descriptors with provenance and licensing metadata.
"""
checkpoints() = _CHECKPOINT_REGISTRY

"""
    checkpoint_info(id::Symbol) -> CheckpointSpec

Look up the [`CheckpointSpec`](@ref) for `id` (e.g., `:xfeat`, `:aliked_n16`, `:roma_outdoor`).
"""
function checkpoint_info(id::Symbol)::CheckpointSpec
    for spec in _CHECKPOINT_REGISTRY
        spec.id === id && return spec
    end
    throw(ArgumentError("Unknown checkpoint id :$id"))
end
