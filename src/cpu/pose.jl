"""
    RelativePose

Calibrated pose from camera A to camera B, with `X_b = R * X_a + t`. `R` is
the 3×3 rotation, `t` a unit translation direction, and `essential` the
unit-Frobenius essential matrix. `inliers` marks input correspondences with
positive triangulated depth in both cameras. A zero `num_inliers` signals
failure, with identity rotation and a placeholder unit translation direction.
"""
struct RelativePose
    R::Matrix{Float64}
    t::Vector{Float64}
    essential::Matrix{Float64}
    inliers::Vector{Bool}
    num_inliers::Int
end

function _pose_intrinsics(input::AbstractMatrix{<:Real})
    size(input) == (3, 3) || throw(DimensionMismatch("camera intrinsics must be 3×3"))
    k = _geometry_points(input)
    all(isfinite, k) || throw(ArgumentError("camera intrinsics must be finite"))
    fact = LinearAlgebra.lu(k; check=false)
    LinearAlgebra.issuccess(fact) || throw(ArgumentError("camera intrinsics must be invertible"))
    ki = inv(fact)
    all(isfinite, ki) || throw(ArgumentError("camera intrinsics must have a finite inverse"))
    return k, ki
end

function _pose_essential(raw::Matrix{Float64})
    all(isfinite, raw) || return nothing
    magnitude = maximum(abs, raw)
    magnitude > 0 || return nothing
    sv = LinearAlgebra.svd!(raw ./ magnitude)
    sv.S[2] > eps(Float64) * sv.S[1] || return nothing
    # Setting the two singular values to their mean and dividing by the
    # Frobenius norm makes both equal to 1/sqrt(2).
    u, vt = sv.U, sv.Vt
    if LinearAlgebra.det(u) < 0
        @views u[:, 3] .*= -1.0
    end
    if LinearAlgebra.det(vt) < 0
        @views vt[3, :] .*= -1.0
    end
    s = inv(sqrt(2.0))
    e = u * LinearAlgebra.Diagonal([s, s, 0.0]) * vt
    return e, u, vt
end

function _pose_check_points(a, b)
    size(a, 1) == size(b, 1) == 2 && size(a, 2) == size(b, 2) ||
        throw(DimensionMismatch("correspondence matrices must both have shape (2, M)"))
    return nothing
end

"""
    estimate_essential(pts_a, pts_b, K_a, K_b; threshold=1.0, max_iters=2000,
                       confidence=0.995, seed=UInt64(0x9e3779b97f4a7c15), refine=true, lo_iters=10)

Fit pixel-space correspondences with [`estimate_fundamental`](@ref), then project
`K_b' * F * K_a` onto the essential manifold. The returned
[`GeometricVerification`](@ref) has `model == :essential`, a matrix of unit
Frobenius norm, and a mask rescored using pixel-space Sampson distance at the
given pixel threshold. Calibration must be finite and invertible. Failure
returns a zero matrix and an all-false mask.
"""
function estimate_essential(pts_a::AbstractMatrix{<:Real}, pts_b::AbstractMatrix{<:Real},
                            K_a::AbstractMatrix{<:Real}, K_b::AbstractMatrix{<:Real};
                            threshold::Real=1.0, max_iters::Int=2000, confidence::Real=0.995,
                            seed::UInt64=_GEOMETRY_SEED, refine::Bool=true, lo_iters::Int=10)
    _pose_check_points(pts_a, pts_b)
    ka, iai = _pose_intrinsics(K_a)
    kb, ibi = _pose_intrinsics(K_b)
    a, b = _geometry_points(pts_a), _geometry_points(pts_b)
    base = estimate_fundamental(a, b; threshold, max_iters, confidence, seed, refine, lo_iters)
    m = size(a, 2)
    base.num_inliers == 0 && return _geometry_failure(:essential, m)
    model = _pose_essential(transpose(kb) * base.matrix * ka)
    model === nothing && return _geometry_failure(:essential, m)
    e = first(model)
    f = transpose(ibi) * e * iai
    norm_f = LinearAlgebra.norm(f)
    isfinite(norm_f) && norm_f > 0 || return _geometry_failure(:essential, m)
    f ./= norm_f
    mask = fill(false, m)
    _, count = _geometry_score!(mask, Val(:fundamental), (f, f), a, b, axes(a, 2), abs2(Float64(threshold)))
    count >= 8 || return _geometry_failure(:essential, m)
    return GeometricVerification(:essential, e, mask, count, Float32(count / m), 0.0f0)
end

@inline function _pose_project(mat::Matrix{Float64}, x::Float64, y::Float64, min_denom::Float64=0.0)
    @inbounds begin
        a, b, c = mat[3, 1] * x, mat[3, 2] * y, mat[3, 3]
        den = a + b + c
        tolerance = max(min_denom, 1.0e-12 * (abs(a) + abs(b) + abs(c)))
        isfinite(den) && abs(den) > tolerance || return (NaN, NaN)
        return (mat[1, 1] * x + mat[1, 2] * y + mat[1, 3]) / den,
               (mat[2, 1] * x + mat[2, 2] * y + mat[2, 3]) / den
    end
end

function _pose_failure(n::Int, essential::Matrix{Float64}=zeros(3, 3))
    return RelativePose(Matrix{Float64}(LinearAlgebra.I, 3, 3), [1.0, 0.0, 0.0], essential, fill(false, n), 0)
end

function _pose_rays(a, b, ka, kb, mask)
    rays = NTuple{4,Float64}[]
    ids = Int[]
    @inbounds for i in axes(a, 2)
        mask !== nothing && !mask[i] && continue
        x, y = _pose_project(ka, a[1, i], a[2, i])
        u, v = _pose_project(kb, b[1, i], b[2, i])
        if isfinite(x) && isfinite(y) && isfinite(u) && isfinite(v)
            push!(ids, i)
            push!(rays, (x, y, u, v))
        end
    end
    return rays, ids
end

function _pose_cheirality!(mask::Vector{Bool}, angles::Vector{Float64}, dlt::Matrix{Float64},
                          rays::Vector{NTuple{4,Float64}}, ids::Vector{Int}, r::Matrix{Float64}, t::Vector{Float64})
    fill!(mask, false)
    empty!(angles)
    @inbounds for i in eachindex(ids)
        x, y, u, v = rays[i]
        dlt[1, 1], dlt[1, 2], dlt[1, 3], dlt[1, 4] = -1.0, 0.0, x, 0.0
        dlt[2, 1], dlt[2, 2], dlt[2, 3], dlt[2, 4] = 0.0, -1.0, y, 0.0
        for j in 1:3
            dlt[3, j], dlt[4, j] = u*r[3, j] - r[1, j], v*r[3, j] - r[2, j]
        end
        dlt[3, 4], dlt[4, 4] = u*t[3] - t[1], v*t[3] - t[2]
        all(isfinite, dlt) || continue
        sv = LinearAlgebra.svd!(dlt)
        sv.S[3] > eps(Float64) * sv.S[1] || continue
        p = sv.Vt
        w = p[4, 4]
        abs(w) > 1.0e-12 || continue
        z_a = p[4, 3] / w
        z_b = (r[3, 1]*p[4, 1] + r[3, 2]*p[4, 2] + r[3, 3]*p[4, 3]) / w + t[3]
        if z_a > 0 && z_b > 0 && isfinite(z_a) && isfinite(z_b)
            mask[ids[i]] = true
            rx = r[1, 1]*x + r[1, 2]*y + r[1, 3]
            ry = r[2, 1]*x + r[2, 2]*y + r[2, 3]
            rz = r[3, 1]*x + r[3, 2]*y + r[3, 3]
            cosine = (rx*u + ry*v + rz) / (hypot(hypot(x, y), 1.0) * hypot(hypot(u, v), 1.0))
            push!(angles, isfinite(cosine) ? clamp(cosine, -1.0, 1.0) : 1.0)
        end
    end
    n = length(angles)
    n == 0 && return 0, Inf
    sort!(angles)
    return n, (angles[(n + 1) ÷ 2] + angles[n ÷ 2 + 1]) / 2
end

"""
    recover_pose(F_or_E, pts_a, pts_b, K_a, K_b; mask=nothing, is_essential=false) -> RelativePose
    recover_pose(verification::GeometricVerification, matches::CoordinateMatches, K_a, K_b) -> RelativePose

Recover a calibrated A-to-B pose from a fundamental or essential matrix and
original-image pixel correspondences. Select the decomposition with the most
positive-depth triangulations in both cameras. The optional mask restricts
the triangulations, and the verification overload uses its inlier mask and
model type. Estimation runs on the host for both CPU and CUDA inputs.
"""
function recover_pose(F_or_E::AbstractMatrix{<:Real}, pts_a::AbstractMatrix{<:Real}, pts_b::AbstractMatrix{<:Real},
                      K_a::AbstractMatrix{<:Real}, K_b::AbstractMatrix{<:Real};
                      mask::Union{Nothing,AbstractVector{Bool}}=nothing, is_essential::Bool=false)
    _pose_check_points(pts_a, pts_b)
    size(F_or_E) == (3, 3) || throw(DimensionMismatch("fundamental or essential matrix must be 3×3"))
    m = size(pts_a, 2)
    mask === nothing || length(mask) == m || throw(DimensionMismatch("pose mask length must match correspondences"))
    ka, iai = _pose_intrinsics(K_a)
    kb, ibi = _pose_intrinsics(K_b)
    f = _geometry_points(F_or_E)
    model = _pose_essential(is_essential ? f : transpose(kb) * f * ka)
    model === nothing && return _pose_failure(m)
    e, u, vt = model
    selected = mask === nothing ? nothing : _geometry_host(mask)
    rays, ids = _pose_rays(_geometry_points(pts_a), _geometry_points(pts_b), iai, ibi, selected)
    isempty(ids) && return _pose_failure(m, e)
    w = [0.0 -1.0 0.0; 1.0 0.0 0.0; 0.0 0.0 1.0]
    t = u[:, 3]
    best = _pose_failure(m, e)
    best_cosine = Inf
    depth_mask, angles, dlt = fill(false, m), Float64[], Matrix{Float64}(undef, 4, 4)
    for r in (u * w * vt, u * transpose(w) * vt), direction in (t, -t)
        count, cosine = _pose_cheirality!(depth_mask, angles, dlt, rays, ids, r, direction)
        if count > 0 && (count > best.num_inliers || (count == best.num_inliers && cosine < best_cosine))
            best = RelativePose(r, direction, e, copy(depth_mask), count)
            best_cosine = cosine
        end
    end
    return best
end

function recover_pose(ver::GeometricVerification, matches::CoordinateMatches,
                      K_a::AbstractMatrix{<:Real}, K_b::AbstractMatrix{<:Real})
    ver.model in (:fundamental, :essential) ||
        throw(ArgumentError("pose recovery requires a fundamental or essential matrix"))
    _geometry_check_matches(matches)
    host = to_host(matches)
    return recover_pose(ver.matrix, host.keypoints_a, host.keypoints_b, K_a, K_b;
                        mask=ver.inliers, is_essential=ver.model === :essential)
end

"""
    homography_corner_error(H_est, H_gt, image_size) -> Float64

Mean Euclidean distance in pixels between the estimated and reference
projections of the four original-image pixel-center corners. `image_size` is
`(height, width)`. Returns `Inf` when a corner projection is undefined.
"""
function homography_corner_error(H_est::AbstractMatrix{<:Real}, H_gt::AbstractMatrix{<:Real},
                                 image_size::Tuple{Int,Int})
    size(H_est) == size(H_gt) == (3, 3) || throw(DimensionMismatch("homographies must both be 3×3"))
    h, w = image_size
    min(h, w) > 0 || throw(ArgumentError("image dimensions must be positive"))
    a, b = _geometry_points(H_est), _geometry_points(H_gt)
    # Compare denominator magnitudes in units of each homography's scale.
    ta, tb = 1.0e-12 * maximum(abs, a), 1.0e-12 * maximum(abs, b)
    total = 0.0
    for (x, y) in ((1.0, 1.0), (Float64(w), 1.0), (Float64(w), Float64(h)), (1.0, Float64(h)))
        ax, ay = _pose_project(a, x, y, ta)
        bx, by = _pose_project(b, x, y, tb)
        err = hypot(ax - bx, ay - by)
        isfinite(err) || return Inf
        total += err / 4
    end
    return total
end

"""
    pose_angular_error(R_est, t_est, R_gt, t_gt) -> (rotation_degrees, translation_degrees)

Return the rotation geodesic error and the sign-invariant angle between
translation directions. A missing direction represented by a zero vector has
translation error 180°.
"""
function pose_angular_error(R_est::AbstractMatrix{<:Real}, t_est::AbstractVector{<:Real},
                            R_gt::AbstractMatrix{<:Real}, t_gt::AbstractVector{<:Real})
    size(R_est) == size(R_gt) == (3, 3) || throw(DimensionMismatch("rotations must both be 3×3"))
    length(t_est) == length(t_gt) == 3 || throw(DimensionMismatch("translations must both have length three"))
    a, b = _geometry_points(R_est), _geometry_points(R_gt)
    c = (LinearAlgebra.tr(transpose(a) * b) - 1.0) / 2.0
    rot = acosd(clamp(c, -1.0, 1.0))
    te, tg = Float64.(_geometry_host(t_est)), Float64.(_geometry_host(t_gt))
    ne, ng = LinearAlgebra.norm(te), LinearAlgebra.norm(tg)
    isfinite(ne) && isfinite(ng) && min(ne, ng) > 0 || return rot, 180.0
    cosine = LinearAlgebra.dot(te ./ ne, tg ./ ng)
    return rot, acosd(clamp(abs(cosine), 0.0, 1.0))
end

"""
    compute_auc(errors, thresholds::Tuple) -> Vector{Float64}

Integrate the empirical recall step curve up to each positive finite threshold
and divide by that threshold. Recall is normalized by the total number of trials.
Nonfinite and negative errors count as failed trials. An empty input gives zero
at each threshold.
"""
function compute_auc(errors::AbstractVector{<:Real}, thresholds::Tuple{Vararg{Real}})
    out = Vector{Float64}(undef, length(thresholds))
    finite = Float64[]
    for value in _geometry_host(errors)
        e = Float64(value)
        isfinite(e) && e >= 0.0 && push!(finite, e)
    end
    sort!(finite)
    for (i, value) in enumerate(thresholds)
        t = Float64(value)
        isfinite(t) && t > 0 || throw(ArgumentError("AUC thresholds must be positive and finite"))
        area = 0.0
        for j in 1:searchsortedlast(finite, t)
            area += 1.0 - finite[j] / t
        end
        out[i] = isempty(errors) ? 0.0 : clamp(area / length(errors), 0.0, 1.0)
    end
    return out
end
