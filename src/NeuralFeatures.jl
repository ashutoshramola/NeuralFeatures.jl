"""
    NeuralFeatures

Pure Julia deep-learning feature extraction and image matching (`Julia >= 1.13`).
"""
module NeuralFeatures

using Artifacts: Artifacts
using LazyArtifacts: LazyArtifacts
using LinearAlgebra: LinearAlgebra
using Mmap: Mmap
using SHA: SHA
using Base.ScopedValues: ScopedValue

export prepare, extract, match_features, match_images

public AbstractModelSpec,
    AbstractExtractorSpec,
    AbstractFeatureMatcherSpec,
    AbstractImageMatcherSpec,
    XFeat,
    XFeatStar,
    ALIKED,
    SuperPoint,
    LightGlue,
    LoFTR,
    EfficientLoFTR,
    TinyRoMa,
    RoMa,
    MutualNearestNeighbors,
    FeaturePipeline,
    AdaptivePipeline,
    MultiScaleMatcher,
    EncodedImage,
    encode_image,
    match_encoded,
    FeatureCache,
    match_cached,
    match_many,
    AbstractBackend,
    CPU,
    CUDABackend,
    AbstractPrecision,
    FP32,
    FP16,
    MixedPrecision,
    InferenceContext,
    ImageTensor,
    DescriptorFamily,
    XFeatDescriptor,
    ALIKEDDescriptor,
    SuperPointDescriptor,
    Features,
    SparseMatches,
    CoordinateMatches,
    DenseWarp,
    GeometricVerification,
    RelativePose,
    estimate_essential,
    recover_pose,
    homography_corner_error,
    pose_angular_error,
    compute_auc,
    spatial_coverage,
    estimate_homography,
    estimate_fundamental,
    verify_matches,
    filter_inliers,
    sample_matches,
    to_host,
    PreparedModel,
    AbstractWorkspace,
    CPUWorkspace,
    workspace,
    extract!,
    match_features!,
    match_images!,
    CheckpointSpec,
    checkpoints,
    checkpoint_info,
    DIAGNOSTICS

include("execution/backends.jl")
include("execution/precision.jl")
include("execution/workspace.jl")
include("api/types.jl")
include("api/inference.jl")
include("checkpoints/registry.jl")
include("checkpoints/resolve.jl")
include("checkpoints/safetensors.jl")
include("cpu/convolution.jl")
include("cpu/normalization.jl")
include("cpu/spatial.jl")
include("cpu/selection.jl")
include("cpu/matching.jl")
include("cpu/transformer.jl")
include("cpu/deform_conv.jl")
include("cpu/loftr_ops.jl")
include("cpu/dense_warp.jl")
include("cpu/tiny_roma_ops.jl")
include("cpu/roma_ops.jl")
include("cpu/geometry.jl")
include("cpu/pose.jl")
include("models/xfeat/weights.jl")
include("models/xfeat/network.jl")
include("models/xfeat/sparse.jl")
include("models/xfeat/semidense.jl")
include("models/superpoint/weights.jl")
include("models/superpoint/network.jl")
include("models/superpoint/extractor.jl")
include("models/lightglue/weights.jl")
include("models/lightglue/network.jl")
include("models/lightglue/matcher.jl")
include("models/aliked/weights.jl")
include("models/aliked/network.jl")
include("models/aliked/extractor.jl")
include("models/loftr/weights.jl")
include("models/loftr/network.jl")
include("models/loftr/matcher.jl")
include("models/tiny_roma/weights.jl")
include("models/tiny_roma/network.jl")
include("models/tiny_roma/matcher.jl")
include("models/roma/weights.jl")
include("models/roma/network.jl")
include("models/roma/matcher.jl")
include("models/pipeline.jl")
include("models/adaptive.jl")
include("models/multiscale.jl")
include("models/cache.jl")

function __init__()
    for team in (
        _CONV3_ROWS,
        _INSTANCENORM_PLANES,
        _L2_CHANNEL_ROWS,
        _ROMA_BICUBIC_ROWS,
        _ROMA_DEPTHWISE_ROWS,
        _ROMA_CORR_ROWS,
        _ROMA_PACK_ROWS,
        _MAXPOOL5_ROWS,
        _RESIZE_ROWS,
        _KEYPOINT_HEATMAP_ROWS,
        _ATTENTION_SOFTMAX_COLS,
    )
        _cpu_reset_rows!(team)
    end
    return nothing
end

end
