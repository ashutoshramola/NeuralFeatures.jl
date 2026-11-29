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
        true,
    ),
    CheckpointSpec(
        :aliked_n16,
        :aliked,
        :n16,
        "cvg/LightGlue",
        "5a650c444718caffc2669dc0094cde908f42dd73",
        "5be8704840ed662d9d8c561bf7279c222092674e7eb05fd0feab94899e9d82f2",
        "fbb02706435956e59b97a6292463758f55452655cd635a87a9142f649b7a4cad",
        :safetensors,
        "BSD-3-Clause",
        true,
        "https://github.com/Shiaoming/ALIKED/blob/main/LICENSE",
        "aliked_n16",
        true,
    ),
    CheckpointSpec(
        :superpoint,
        :superpoint,
        :default,
        "cvg/LightGlue",
        "5a650c444718caffc2669dc0094cde908f42dd73",
        "52b6708629640ca883673b5d5c097c4ddad37d8048b33f09c8ca0d69db12c40e",
        "10655614d53f43e5f2fb292db9f5af706cd6bad87d2d15eed144743c31ca8e63",
        :safetensors,
        "LicenseRef-MagicLeap-NonCommercial",
        false,
        "https://github.com/magicleap/SuperPointPretrainedNetwork/blob/master/LICENSE",
        nothing,
        true,
    ),
    CheckpointSpec(
        :lightglue_aliked,
        :lightglue,
        :aliked,
        "cvg/LightGlue",
        "5a650c444718caffc2669dc0094cde908f42dd73",
        "d975e965b105311a6143194852297dff4f02aea5cc2e10cecfed966ca0e22503",
        "80fbcccc76bca95fd8b4e5fd91a8772e95526745dd6b742b2362bacefea6ec1d",
        :safetensors,
        "Apache-2.0",
        true,
        "https://github.com/cvg/LightGlue/blob/5a650c444718caffc2669dc0094cde908f42dd73/LICENSE",
        "lightglue_aliked",
        true,
    ),
    CheckpointSpec(
        :lightglue_superpoint,
        :lightglue,
        :superpoint,
        "cvg/LightGlue",
        "5a650c444718caffc2669dc0094cde908f42dd73",
        "6ff7040d0a497fc6639337946d7538dae07428c18f77a067a0b5a960e7cc551a",
        "19fd4cc78b3366314de3a57b187e0884963418632c6f3e4e085fa057d614567f",
        :safetensors,
        "Apache-2.0",
        true,
        "https://github.com/cvg/LightGlue/blob/5a650c444718caffc2669dc0094cde908f42dd73/LICENSE",
        "lightglue_superpoint",
        true,
    ),
    CheckpointSpec(
        :loftr_outdoor,
        :loftr,
        :outdoor,
        "zju3dv/LoFTR",
        "df7ca80f917334b94cfbe32cc2901e09a80e70a8",
        "21f5bec5968178e8bc8b7633441836fe5de4f47d861dd2cd7dc38e271b0479ec",
        "9858df7af6cda49e6c6c09ed844d5a700d28cdf94ea24bdd445415b249cb5a9a",
        :safetensors,
        "Apache-2.0",
        true,
        "https://github.com/zju3dv/LoFTR/blob/df7ca80f917334b94cfbe32cc2901e09a80e70a8/LICENSE",
        "loftr_outdoor",
        true,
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
        "77f8d68803526dcddfd9b7a46bc76125bdc25f15",
        "3e2ac3481f754243eb3f5c8ea0358667561f1ce139c3edd03d7d21927ffba30c",
        "e973b79e28dcd7da5be2cb04ca684a58ba090878a0f274cba862d4bac378aeac",
        :safetensors,
        "MIT",
        true,
        "https://github.com/Parskatt/RoMa/blob/77f8d68803526dcddfd9b7a46bc76125bdc25f15/LICENSE",
        "tiny_roma",
        true,
    ),
    CheckpointSpec(
        :roma_outdoor,
        :roma,
        :outdoor,
        "Parskatt/RoMa",
        "77f8d68803526dcddfd9b7a46bc76125bdc25f15",
        "c7a45c80d41ad788a63c641d1b686d7cb3f297f40097c6f4e75039889e5cc8ba",
        "c5ca4adcec6a1204cc45480586105f97594880dcb19dca7a66c4e572beddbfc7",
        :safetensors,
        "MIT",
        true,
        "https://github.com/Parskatt/RoMa/blob/77f8d68803526dcddfd9b7a46bc76125bdc25f15/LICENSE",
        "roma_outdoor",
        true,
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
