"""
    GeometricVerification

Result of geometric verification in original 1-based pixel coordinates. `model`
is `:homography`, `:fundamental`, or `:essential`. The `matrix` maps A to B
for a homography, obeys `x_b' * F * x_a = 0` in pixels for a fundamental
matrix, and obeys the same constraint in camera coordinates for an essential
matrix. All three report inliers using pixel-space errors. Estimation failure returns
a zero 3×3 matrix and an all-false `inliers` mask. The mask follows input match
order. `num_inliers` and `inlier_ratio` summarize it, and `coverage` reports
the smaller of the two occupied image-grid fractions when image sizes are given.
"""
struct GeometricVerification
    model::Symbol
    matrix::Matrix{Float64}
    inliers::Vector{Bool}
    num_inliers::Int
    inlier_ratio::Float32
    coverage::Float32
end

const _GEOMETRY_SEED = UInt64(0x9e3779b97f4a7c15)

mutable struct _SplitMix64
    state::UInt64
end

@inline function _splitmix_next!(rng::_SplitMix64)
    rng.state += _GEOMETRY_SEED
    z = rng.state
    z = (z ⊻ (z >> 30)) * UInt64(0xbf58476d1ce4e5b9)
    z = (z ⊻ (z >> 27)) * UInt64(0x94d049bb133111eb)
    return z ⊻ (z >> 31)
end

function _geometry_sample!(sample::Vector{Int}, valid::Vector{Int}, rng::_SplitMix64)
    bound = UInt64(length(valid))
    cutoff = rem(-bound, bound)
    @inbounds for i in eachindex(sample)
        while true
            bits = _splitmix_next!(rng)
            bits < cutoff && continue
            idx = valid[Int(rem(bits, bound)) + 1]
            duplicate = false
            for j in 1:(i - 1)
                duplicate |= sample[j] == idx
            end
            if !duplicate
                sample[i] = idx
                break
            end
        end
    end
    return sample
end

_geometry_host(a::Array) = a
_geometry_host(a::AbstractArray) = Array(a)

"""
    spatial_coverage(keypoints, image_size; grid=(8, 8)) -> Float32
    spatial_coverage(keypoints, mask, image_size; grid=(8, 8)) -> Float32

Return the fraction of grid cells containing a finite point from the `2×M`
coordinate matrix, optionally restricted to columns selected by a Boolean mask.
`image_size` is `(height, width)` and `grid` is `(columns, rows)`. The inclusive
pixel footprint is `[0.5, width + 0.5] × [0.5, height + 0.5]`. Points on the
right or bottom edge count in the last cell. Device arrays are copied to the host.
"""
function spatial_coverage(keypoints::AbstractMatrix{<:Real}, image_size::Tuple{Int,Int};
                          grid::Tuple{Int,Int}=(8, 8))
    return _spatial_coverage(keypoints, nothing, image_size, grid)
end

function spatial_coverage(keypoints::AbstractMatrix{<:Real}, mask::AbstractVector{Bool},
                          image_size::Tuple{Int,Int}; grid::Tuple{Int,Int}=(8, 8))
    length(mask) == size(keypoints, 2) || throw(DimensionMismatch("mask length must match keypoint count"))
    return _spatial_coverage(keypoints, _geometry_host(mask), image_size, grid)
end

function _spatial_coverage(keypoints, mask::Union{Nothing,Vector{Bool}}, image_size, grid)
    size(keypoints, 1) == 2 || throw(DimensionMismatch("keypoints must have two rows"))
    h, w = image_size
    nx, ny = grid
    min(h, w, nx, ny) > 0 || throw(ArgumentError("image and coverage grid dimensions must be positive"))
    isempty(keypoints) && return 0.0f0
    points = _geometry_host(keypoints)
    occupied = falses(nx, ny)
    n = 0
    @inbounds for i in axes(points, 2)
        mask !== nothing && !mask[i] && continue
        x, y = Float64(points[1, i]), Float64(points[2, i])
        if 0.5 <= x <= w + 0.5 && 0.5 <= y <= h + 0.5
            ix = min(nx, floor(Int, ((x - 0.5) / w) * nx) + 1)
            iy = min(ny, floor(Int, ((y - 0.5) / h) * ny) + 1)
            if !occupied[ix, iy]
                occupied[ix, iy] = true
                n += 1
            end
        end
    end
    return Float32(n / length(occupied))
end

function _geometry_normalize(points::Matrix{Float64}, indices::Vector{Int})
    n = length(indices)
    cx, cy = 0.0, 0.0
    @inbounds for j in indices
        cx += points[1, j] / n
        cy += points[2, j] / n
    end
    xy = Matrix{Float64}(undef, 2, n)
    radius = 0.0
    @inbounds for (i, j) in enumerate(indices)
        x, y = points[1, j] - cx, points[2, j] - cy
        xy[1, i], xy[2, i] = x, y
        radius += hypot(x, y) / n
    end
    isfinite(radius) && radius > 0 || return nothing
    scale = sqrt(2.0) / radius
    isfinite(scale) || return nothing
    xy .*= scale
    transform = [scale 0.0 -scale*cx; 0.0 scale -scale*cy; 0.0 0.0 1.0]
    all(isfinite, transform) || return nothing
    return xy, transform
end

function _geometry_quad_valid(xy::Matrix{Float64})
    @inbounds for a in 1:2, b in (a + 1):3, c in (b + 1):4
        dx, dy = xy[1, b] - xy[1, a], xy[2, b] - xy[2, a]
        ex, ey = xy[1, c] - xy[1, a], xy[2, c] - xy[2, a]
        abs(dx * ey - dy * ex) > 1.0e-8 || return false
    end
    return true
end

function _geometry_null_matrix(design::Matrix{Float64})
    s = LinearAlgebra.svd!(design; full = size(design, 1) < 9)
    s.S[8] > s.S[1] * (max(size(design)...) * eps(Float64)) || return nothing
    return reshape(s.Vt[end, :], 3, 3)
end

function _geometry_fit(::Val{:homography}, a::Matrix{Float64}, b::Matrix{Float64},
                       ta::Matrix{Float64}, tb::Matrix{Float64}, weights::Union{Nothing,Vector{Float64}})
    n = size(a, 2)
    if n == 4 && !(_geometry_quad_valid(a) && _geometry_quad_valid(b))
        return nothing
    end
    design = Matrix{Float64}(undef, 2n, 9)
    @inbounds for i in 1:n
        x, y, u, v = a[1, i], a[2, i], b[1, i], b[2, i]
        r = 2i - 1
        row_x = (x, 0.0, -u*x, y, 0.0, -u*y, 1.0, 0.0, -u)
        row_y = (0.0, x, -v*x, 0.0, y, -v*y, 0.0, 1.0, -v)
        weight = weights === nothing ? 1.0 : weights[i]
        for j in 1:9
            design[r, j], design[r + 1, j] = weight * row_x[j], weight * row_y[j]
        end
    end
    h = _geometry_null_matrix(design)
    h === nothing && return nothing
    matrix = (tb \ h) * ta
    scale = abs(matrix[3, 3]) < 1.0e-12 ? LinearAlgebra.norm(matrix) : matrix[3, 3]
    (isfinite(scale) && scale != 0) || return nothing
    matrix ./= scale
    return matrix
end

function _geometry_fit(::Val{:fundamental}, a::Matrix{Float64}, b::Matrix{Float64},
                       ta::Matrix{Float64}, tb::Matrix{Float64}, weights::Union{Nothing,Vector{Float64}})
    n = size(a, 2)
    design = Matrix{Float64}(undef, n, 9)
    @inbounds for i in 1:n
        x, y, u, v = a[1, i], a[2, i], b[1, i], b[2, i]
        row = (u*x, v*x, x, u*y, v*y, y, u, v, 1.0)
        weight = weights === nothing ? 1.0 : weights[i]
        for j in 1:9
            design[i, j] = weight * row[j]
        end
    end
    f = _geometry_null_matrix(design)
    f === nothing && return nothing
    s = LinearAlgebra.svd!(f)
    s.S[3] = 0.0
    matrix = transpose(tb) * (s.U * LinearAlgebra.Diagonal(s.S) * s.Vt) * ta
    scale = LinearAlgebra.norm(matrix)
    isfinite(scale) && scale > 0 || return nothing
    matrix ./= scale
    return matrix
end

function _geometry_candidate(model, a, b, indices, weights::Union{Nothing,Vector{Float64}}=nothing)
    na = _geometry_normalize(a, indices)
    na === nothing && return nothing
    nb = _geometry_normalize(b, indices)
    nb === nothing && return nothing
    matrix = _geometry_fit(model, na[1], nb[1], na[2], nb[2], weights)
    matrix === nothing && return nothing
    all(isfinite, matrix) || return nothing
    return _geometry_scoring_matrices(model, matrix)
end

function _geometry_scoring_matrices(::Val{:homography}, matrix::Matrix{Float64})
    a, b, c, d, e, f, g, h, i = matrix
    ca, cb, cc = e*i - h*f, g*f - d*i, d*h - g*e
    cd, ce, cf = h*c - b*i, a*i - g*c, g*b - a*h
    cg, ch, ci = b*f - e*c, d*c - a*f, a*e - d*b
    t1, t2, t3 = a*ca, b*cb, c*cc
    det = t1 + t2 + t3
    abs(det) > eps(Float64) * (abs(t1) + abs(t2) + abs(t3)) || return nothing
    # The adjugate represents the inverse projective map up to a scalar.
    inverse = [ca cb cc; cd ce cf; cg ch ci]
    all(isfinite, inverse) || return nothing
    return matrix, inverse
end

_geometry_scoring_matrices(::Val{:fundamental}, matrix::Matrix{Float64}) = (matrix, matrix)

@inline function _geometry_project_error(h, x, y, u, v)
    @inbounds begin
        dx, dy, dz = h[3, 1] * x, h[3, 2] * y, h[3, 3]
        denom = dx + dy + dz
        abs(denom) > 1.0e-12 * (abs(dx) + abs(dy) + abs(dz)) || return Inf
        px = (h[1, 1] * x + h[1, 2] * y + h[1, 3]) / denom
        py = (h[2, 1] * x + h[2, 2] * y + h[2, 3]) / denom
        return abs2(px - u) + abs2(py - v)
    end
end

@inline function _geometry_error(::Val{:homography}, matrices, x, y, u, v)
    h, inverse = matrices
    return 0.5 * (_geometry_project_error(h, x, y, u, v) + _geometry_project_error(inverse, u, v, x, y))
end

@inline function _geometry_error(::Val{:fundamental}, matrices, x, y, u, v)
    f = matrices[1]
    @inbounds begin
        a = f[1, 1] * x + f[1, 2] * y + f[1, 3]
        b = f[2, 1] * x + f[2, 2] * y + f[2, 3]
        c = f[3, 1] * x + f[3, 2] * y + f[3, 3]
        d = f[1, 1] * u + f[2, 1] * v + f[3, 1]
        e = f[1, 2] * u + f[2, 2] * v + f[3, 2]
        denom = abs2(a) + abs2(b) + abs2(d) + abs2(e)
        return denom > 1.0e-18 ? abs2(a*u + b*v + c) / denom : Inf
    end
end

function _geometry_score!(mask::Union{Nothing,Vector{Bool}}, model, matrices, a, b, valid, cap)
    cost, n = 0.0, 0
    @inbounds for i in valid
        err = _geometry_error_at(model, matrices, a, b, i)
        if !isfinite(err)
            err = Inf
        end
        keep = isfinite(err) && err <= cap
        mask === nothing || (mask[i] = keep)
        n += keep
        cost += min(err, cap)
    end
    return cost, n
end

@inline function _geometry_error_at(model, matrices, a, b, i::Int)
    @inbounds return _geometry_error(model, matrices, a[1, i], a[2, i], b[1, i], b[2, i])
end

@inline _geometry_better(c, n, cost, count, minimum_count) =
    n >= minimum_count && (c < cost || (c == cost && n > count))

function _geometry_local_optimize(model, a, b, valid, best, cost, count, cap, sample_size, lo_iters, rng)
    inliers, subset, nearby = Int[], Int[], Int[]
    weights = Float64[]
    for step in 1:lo_iters
        empty!(inliers)
        for i in valid
            err = _geometry_error_at(model, best, a, b, i)
            isfinite(err) && err <= cap && push!(inliers, i)
        end
        n_subset = min(length(inliers), max(sample_size + 2, 16))
        # Drawing every inlier always produces the same unweighted fit.
        if n_subset == length(inliers)
            candidate = _geometry_candidate(model, a, b, inliers)
        else
            resize!(subset, n_subset)
            _geometry_sample!(subset, inliers, rng)
            candidate = _geometry_candidate(model, a, b, subset)
        end
        improved = false
        if candidate !== nothing
            c, n = _geometry_score!(nothing, model, candidate, a, b, valid, cap)
            if _geometry_better(c, n, cost, count, sample_size)
                best, cost, count = candidate, c, n
                improved = true
            end
        end

        # Refit from the current winner. The wider cutoff lets nearby
        # correspondences rejoin the consensus with a small Cauchy weight.
        if (step == 1 || improved) && isfinite(cap) && cap > 0
            current = best
            for _ in 1:3
                empty!(nearby)
                empty!(weights)
                for i in valid
                    e = _geometry_error_at(model, current, a, b, i) / cap
                    if e <= 4
                        push!(nearby, i)
                        push!(weights, inv(sqrt(1.0 + e)))
                    end
                end
                length(nearby) >= sample_size || break
                weighted = _geometry_candidate(model, a, b, nearby, weights)
                weighted === nothing && break
                current = weighted
                c, n = _geometry_score!(nothing, model, weighted, a, b, valid, cap)
                if _geometry_better(c, n, cost, count, sample_size)
                    best, cost, count = weighted, c, n
                end
            end
        end
        count <= sample_size && break
        n_subset == length(inliers) == count && break
    end
    return best, cost, count
end

function _geometry_iteration_limit(limit::Int, n::Int, total::Int, sample_size::Int, confidence::Float64)
    n < sample_size && return limit
    n >= total && return 1
    p = 1.0
    @inbounds for k in 0:(sample_size - 1)
        p *= (n - k) / (total - k)
    end
    p <= 0.0 && return limit
    p >= 1.0 && return 1
    bound = log1p(-confidence) / log1p(-p)
    return 1.0 <= bound < limit ? ceil(Int, bound) : bound < 1.0 ? 1 : limit
end

function _geometry_failure(model::Symbol, n::Int)
    return GeometricVerification(model, zeros(Float64, 3, 3), fill(false, n), 0, 0.0f0, 0.0f0)
end

function _estimate_geometry(model::Val{S}, sample_size::Int, pts_a, pts_b, threshold::Real,
                            max_iters::Int, confidence::Real, seed::UInt64, refine::Bool, lo_iters::Int) where {S}
    size(pts_a, 1) == size(pts_b, 1) == 2 && size(pts_a, 2) == size(pts_b, 2) ||
        throw(DimensionMismatch("correspondence matrices must both have shape (2, M)"))
    tol, conf = Float64(threshold), Float64(confidence)
    isfinite(tol) && tol > 0 || throw(ArgumentError("threshold must be positive and finite"))
    max_iters > 0 || throw(ArgumentError("max_iters must be positive"))
    lo_iters >= 0 || throw(ArgumentError("lo_iters must be nonnegative"))
    0 < conf < 1 || throw(ArgumentError("confidence must be strictly between zero and one"))
    m = size(pts_a, 2)
    m < sample_size && return _geometry_failure(S, m)
    a, b = _geometry_points(pts_a), _geometry_points(pts_b)
    valid = Int[]
    @inbounds for i in 1:m
        if isfinite(a[1, i]) && isfinite(a[2, i]) && isfinite(b[1, i]) && isfinite(b[2, i])
            push!(valid, i)
        end
    end
    length(valid) < sample_size && return _geometry_failure(S, m)
    rng = _SplitMix64(seed)
    local_rng = _SplitMix64(seed ⊻ UInt64(0xd1b54a32d192ed03))
    sample = Vector{Int}(undef, sample_size)
    best, cost, count = nothing, Inf, 0
    iter, limit, cap = 0, max_iters, abs2(tol)
    while iter < limit
        iter += 1
        _geometry_sample!(sample, valid, rng)
        candidate = _geometry_candidate(model, a, b, sample)
        candidate === nothing && continue
        c, n = _geometry_score!(nothing, model, candidate, a, b, valid, cap)
        if _geometry_better(c, n, cost, count, sample_size)
            best, cost, count = candidate, c, n
            if lo_iters > 0 && count > sample_size
                best, cost, count = _geometry_local_optimize(model, a, b, valid, best, cost, count,
                                                              cap, sample_size, lo_iters, local_rng)
            end
            limit = _geometry_iteration_limit(limit, count, length(valid), sample_size, conf)
        end
    end
    best === nothing && return _geometry_failure(S, m)
    mask = fill(false, m)
    _geometry_score!(mask, model, best, a, b, valid, cap)
    if refine
        candidate = _geometry_candidate(model, a, b, findall(mask))
        if candidate !== nothing
            c, n = _geometry_score!(nothing, model, candidate, a, b, valid, cap)
            if lo_iters == 0 ? (n >= sample_size && (n >= count || c < cost)) : _geometry_better(c, n, cost, count, sample_size)
                best, count = candidate, n
                _geometry_score!(mask, model, best, a, b, valid, cap)
            end
        end
    end
    return GeometricVerification(S, best[1], mask, count, Float32(count / m), 0.0f0)
end

_geometry_points(a::Matrix{Float64}) = a
_geometry_points(a::AbstractMatrix{<:Real}) = Matrix{Float64}(_geometry_host(a))

"""
    estimate_homography(pts_a, pts_b; threshold=3.0, max_iters=2000,
                        confidence=0.995, seed=UInt64(0x9e3779b97f4a7c15), refine=true, lo_iters=10)

Estimate a homography from corresponding columns of two `2×M` matrices of
original-image pixel coordinates. Uses deterministic MSAC with Hartley-normalized
four-point DLT and symmetric transfer error. `threshold` is in pixels and
`confidence` controls the adaptive iteration bound. `lo_iters` sets the local
consensus-sampling and robust refit budget per winning hypothesis. Set it to
zero for plain MSAC. If `refine` is true, try a final DLT fit on all inliers.
Nonfinite correspondences are treated as outliers.
Returns a [`GeometricVerification`](@ref), with a zero matrix if estimation fails.
"""
function estimate_homography(pts_a::AbstractMatrix{<:Real}, pts_b::AbstractMatrix{<:Real};
                             threshold::Real=3.0, max_iters::Int=2000, confidence::Real=0.995,
                             seed::UInt64=_GEOMETRY_SEED, refine::Bool=true, lo_iters::Int=10)
    return _estimate_geometry(Val(:homography), 4, pts_a, pts_b, threshold, max_iters, confidence, seed, refine, lo_iters)
end

"""
    estimate_fundamental(pts_a, pts_b; threshold=3.0, max_iters=2000,
                         confidence=0.995, seed=UInt64(0x9e3779b97f4a7c15), refine=true, lo_iters=10)

Estimate a rank-two fundamental matrix from corresponding columns of two
`2×M` matrices of original-image pixel coordinates. Uses deterministic MSAC
with the Hartley-normalized eight-point algorithm and Sampson error.
`threshold` is in pixels and `confidence` controls the adaptive iteration bound.
`lo_iters` sets the local consensus-sampling and robust refit budget per
winning hypothesis. Set it to zero for plain MSAC.
If `refine` is true, try a final rank-two fit on all inliers. Nonfinite pairs are
treated as outliers. Returns a [`GeometricVerification`](@ref), with a zero matrix on failure.
"""
function estimate_fundamental(pts_a::AbstractMatrix{<:Real}, pts_b::AbstractMatrix{<:Real};
                              threshold::Real=3.0, max_iters::Int=2000, confidence::Real=0.995,
                              seed::UInt64=_GEOMETRY_SEED, refine::Bool=true, lo_iters::Int=10)
    return _estimate_geometry(Val(:fundamental), 8, pts_a, pts_b, threshold, max_iters, confidence, seed, refine, lo_iters)
end

function _geometry_check_model(model::Symbol)
    model in (:fundamental, :homography) || throw(ArgumentError("geometry model must be :fundamental or :homography"))
    return nothing
end

function _geometry_check_matches(matches::CoordinateMatches)
    m = length(matches.scores)
    size(matches.keypoints_a) == size(matches.keypoints_b) == (2, m) ||
        throw(DimensionMismatch("coordinate matches require two (2, M) matrices and M scores"))
    return nothing
end

"""
    verify_matches(matches; model=:fundamental, image_size_a=nothing,
                   image_size_b=image_size_a, threshold=3.0, max_iters=2000,
                   confidence=0.995, grid=(8, 8), seed=UInt64(0x9e3779b97f4a7c15), refine=true, lo_iters=10)

Fit the selected geometry to [`CoordinateMatches`](@ref) and return a
[`GeometricVerification`](@ref). Estimation runs on the CPU, including for
device-resident input. If both original `(height, width)` sizes are provided,
coverage is the smaller of the two inlier-grid fractions. Otherwise it is zero.
Match scores are carried by the original matches and do not weight the fit.
`lo_iters` controls the local-optimization budget of the selected estimator.
"""
function verify_matches(matches::CoordinateMatches; model::Symbol=:fundamental,
                        image_size_a::Union{Nothing,Tuple{Int,Int}}=nothing,
                        image_size_b::Union{Nothing,Tuple{Int,Int}}=image_size_a,
                        threshold::Real=3.0, max_iters::Int=2000, confidence::Real=0.995,
                        grid::Tuple{Int,Int}=(8, 8), seed::UInt64=_GEOMETRY_SEED,
                        refine::Bool=true, lo_iters::Int=10)
    _geometry_check_model(model)
    _geometry_check_matches(matches)
    hm = to_host(matches)
    estimate = model === :homography ? estimate_homography : estimate_fundamental
    result = estimate(hm.keypoints_a, hm.keypoints_b; threshold, max_iters, confidence, seed, refine, lo_iters)
    (image_size_a === nothing || image_size_b === nothing) && return result
    ca = spatial_coverage(hm.keypoints_a, result.inliers, image_size_a; grid)
    cb = spatial_coverage(hm.keypoints_b, result.inliers, image_size_b; grid)
    return GeometricVerification(result.model, result.matrix, result.inliers,
                                 result.num_inliers, result.inlier_ratio, min(ca, cb))
end

"""
    filter_inliers(matches::CoordinateMatches, verification::GeometricVerification) -> CoordinateMatches

Gather the matches selected by `verification.inliers`, preserving input order,
coordinates, scores, and device residency. The mask must have one entry per match.
"""
function filter_inliers(matches::CoordinateMatches, verification::GeometricVerification)
    _geometry_check_matches(matches)
    mask = verification.inliers
    length(mask) == length(matches.scores) || throw(DimensionMismatch("inlier mask length must match scores"))
    return _gather_geometry_inliers(matches, findall(mask))
end

function _gather_geometry_inliers(matches::CoordinateMatches, indices::Vector{Int})
    return CoordinateMatches(matches.keypoints_a[:, indices], matches.keypoints_b[:, indices], matches.scores[indices])
end
