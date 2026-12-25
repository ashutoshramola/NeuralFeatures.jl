@inline function erff(x::Float32)
    # Cephes rational approximations with a Float32 result. Evaluate in double
    # so rounding the polynomial does not consume the Float32 error budget.
    a = Float64(abs(x))
    y = if a <= 1.0
        z = a * a
        p = evalpoly(z, (55592.3013010395, 7003.325141128051, 2232.005345946843,
                         90.02601972038427, 9.604973739870516))
        q = evalpoly(z, (49267.39426086359, 22629.00006138909, 4594.3238297098,
                         521.3579497801527, 33.56171416475031, 1.0))
        a * p / q
    elseif a < 4.0
        p = evalpoly(a, (557.5353353693993, 1027.5518868951572, 934.5285271719576,
                         526.4451949954774, 196.5208329560771, 48.63719709856814,
                         7.463210564422699, 0.5641895648310688, 2.461969814735305e-10))
        q = evalpoly(a, (557.5353408177277, 1656.6630919416136, 2246.33760818711,
                         1823.9091668790973, 975.7085017432055, 354.9377788878199,
                         86.70721408870982, 13.228195115474499, 1.0))
        1.0 - exp(-a * a) * p / q
    elseif isnan(a)
        a
    else
        1.0
    end
    return copysign(Float32(y), x)
end

@inline _gelu_exact(x::Float32) = 0.5f0 * x * (1.0f0 + erff(x * 0.70710678f0))

function gelu!(out::AbstractMatrix{Float32}, x::AbstractMatrix{Float32})
    size(out) == size(x) || throw(DimensionMismatch("GELU input and output shapes differ"))
    Base.require_one_based_indexing(out, x)
    @inbounds for j in axes(x, 2), i in axes(x, 1)
        out[i, j] = _gelu_exact(x[i, j])
    end
    return out
end

function _layernorm!(out::AbstractMatrix{Float32}, x::AbstractMatrix{Float32},
                     gamma::AbstractVector{Float32}, beta::AbstractVector{Float32}, eps::Float32, act::F) where {F}
    d, n = size(x)
    size(out) == (d, n) && length(gamma) == length(beta) == d || throw(DimensionMismatch("invalid layer norm shapes"))
    Base.require_one_based_indexing(out, x, gamma, beta)
    d == 0 && return out
    @inbounds for j in 1:n
        total = 0.0f0
        @simd for i in 1:d
            total += x[i, j]
        end
        mu = total / Float32(d)
        sumsq = 0.0f0
        @simd for i in 1:d
            v = x[i, j] - mu
            sumsq += v * v
        end
        invstd = inv(sqrt(sumsq / Float32(d) + eps))
        for i in 1:d
            out[i, j] = act((x[i, j] - mu) * invstd * gamma[i] + beta[i])
        end
    end
    return out
end

layernorm!(out::AbstractMatrix{Float32}, x::AbstractMatrix{Float32}, gamma::AbstractVector{Float32},
           beta::AbstractVector{Float32}; eps::Float32=1f-5) = _layernorm!(out, x, gamma, beta, eps, identity)

layernorm_gelu!(out::AbstractMatrix{Float32}, x::AbstractMatrix{Float32}, gamma::AbstractVector{Float32},
                beta::AbstractVector{Float32}; eps::Float32=1f-5) = _layernorm!(out, x, gamma, beta, eps, _gelu_exact)

function _check_rotary(d::Int, n::Int, ct::AbstractMatrix, st::AbstractMatrix, hd::Int, h::Int)
    hd > 0 && iseven(hd) && h > 0 || throw(ArgumentError("rotary embedding requires positive even head_dim and positive num_heads"))
    d == hd * h && size(ct) == size(st) == (hd ÷ 2, n) || throw(DimensionMismatch("invalid rotary embedding shapes"))
    return nothing
end

function rotary_embed_2d!(x::AbstractMatrix{Float32}, ct::AbstractMatrix{Float32}, st::AbstractMatrix{Float32};
                           head_dim::Int=64, num_heads::Int=4)
    _check_rotary(size(x)..., ct, st, head_dim, num_heads)
    Base.require_one_based_indexing(x, ct, st)
    @inbounds for j in axes(x, 2), h in 0:(num_heads - 1), i in 1:(head_dim ÷ 2)
        k = h * head_dim + 2i - 1
        a, b = x[k, j], x[k+1, j]
        c, s = ct[i, j], st[i, j]
        x[k, j], x[k+1, j] = a * c - b * s, b * c + a * s
    end
    return x
end

function rotary_embed_2d!(x::AbstractArray{Float32,3}, ct::AbstractMatrix{Float32}, st::AbstractMatrix{Float32};
                           head_dim::Int=64, num_heads::Int=4)
    size(x, 1) == head_dim && size(x, 2) == num_heads || throw(DimensionMismatch("expected (head_dim, heads, tokens)"))
    _check_rotary(head_dim * num_heads, size(x, 3), ct, st, head_dim, num_heads)
    Base.require_one_based_indexing(x, ct, st)
    @inbounds for j in axes(x, 3), h in axes(x, 2), i in 1:(head_dim ÷ 2)
        k = 2i - 1
        a, b = x[k, h, j], x[k+1, h, j]
        c, s = ct[i, j], st[i, j]
        x[k, h, j], x[k+1, h, j] = a * c - b * s, b * c + a * s
    end
    return x
end

function _check_sdpa(out, q, k, v, scratch, heads::Int)
    d, nq = size(q)
    nk = size(k, 2)
    heads > 0 && d > 0 && d % heads == 0 || throw(ArgumentError("invalid attention head count"))
    size(out) == (d, nq) && size(k) == size(v) == (d, nk) || throw(DimensionMismatch("invalid attention shapes"))
    (nq == 0 || nk == 0 || (size(scratch, 1) >= nk && size(scratch, 2) >= 1)) ||
        throw(DimensionMismatch("attention scratch must fit at least one query against all keys"))
    return d ÷ heads, nq, nk
end

# `exp` for x <= 0 or NaN without branches, so loops over it vectorize. The reduction and
# polynomial are those of `exp(::Float32)` in Base, and so are the results, except that
# subnormal ones become zero: they are common in trained models, never change a sum of
# ordinary values, and make the following matrix product many times slower.
@inline function _exp_nonpositive(x::Float32)
    tiny = x < -87.33654f0  # log(floatmin(Float32))
    shifted = x * 1.442695f0 + 1.2582912f7  # adding 1.5 * 2^23 leaves n in the low bits
    n = shifted - 1.2582912f7
    r = muladd(n, -0.69314575f0, x)
    r = muladd(n, -1.4286068f-6, r)
    p = evalpoly(r, (1.0f0, 1.0f0, 0.5f0, 0.16666667f0, 0.041666217f0, 0.008333249f0,
                     0.001394858f0, 0.00019924171f0))
    biased = reinterpret(Int32, shifted) + Int32(127)
    return ifelse(tiny, 0.0f0, p * reinterpret(Float32, biased << 23))
end

function _attention_softmax_cols!(lo::Int, hi::Int, scores::AbstractMatrix{Float32}, nk::Int, scale::Float32)
    @inbounds for j in lo:hi
        high = -Inf32
        @simd for i in 1:nk
            high = max(high, scores[i, j] * scale)
        end
        # Round the sum once, even when a long string of small weights follows
        # a large weight. Scores and probabilities remain Float32.
        total = 0.0
        @simd for i in 1:nk
            v = _exp_nonpositive(scores[i, j] * scale - high)
            scores[i, j] = v
            total += v
        end
        reciprocal = inv(Float32(total))
        @simd for i in 1:nk
            v = scores[i, j] * reciprocal
            scores[i, j] = ifelse(v < floatmin(Float32), 0.0f0, v)
        end
    end
    return nothing
end

const _ATTENTION_SOFTMAX_COLS = _CPUStaticRows(_attention_softmax_cols!,
    (Ref(Matrix{Float32}(undef, 0, 0)), Ref(0), Ref(1.0f0)))

_attention_softmax!(scores::Matrix{Float32}, nk::Int, cols::Int, scale::Float32) =
    _cpu_rows!(_ATTENTION_SOFTMAX_COLS, cols, nk * cols >= 16_384, scores, nk, scale)

# The worker slots hold a plain matrix, so other scratch types stay on this thread.
_attention_softmax!(scores::AbstractMatrix{Float32}, nk::Int, cols::Int, scale::Float32) =
    _attention_softmax_cols!(1, cols, scores, nk, scale)

# Scratch is (key capacity, query tile width). Only one head and query tile
# occupy the score buffer at once, including for rectangular cross attention.
function sdpa!(out::AbstractMatrix{Float32}, q::AbstractMatrix{Float32}, k::AbstractMatrix{Float32},
               v::AbstractMatrix{Float32}, scratch::AbstractMatrix{Float32}; num_heads::Int=4,
               scale::Float32=inv(sqrt(Float32(size(q, 1) ÷ max(num_heads, 1)))))
    hd, nq, nk = _check_sdpa(out, q, k, v, scratch, num_heads)
    Base.require_one_based_indexing(out, q, k, v, scratch)
    nq == 0 && return out
    nk == 0 && return fill!(out, 0.0f0)
    tile = size(scratch, 2)
    for h in 1:num_heads
        rows = ((h - 1) * hd + 1):(h * hd)
        kh, vh = view(k, rows, :), view(v, rows, :)
        for lo in 1:tile:nq
            hi = min(lo + tile - 1, nq)
            scores = view(scratch, 1:nk, 1:(hi-lo+1))
            LinearAlgebra.mul!(scores, transpose(kh), view(q, rows, lo:hi))
            _attention_softmax!(scratch, nk, hi - lo + 1, scale)
            LinearAlgebra.mul!(view(out, rows, lo:hi), vh, scores)
        end
    end
    return out
end

@inline _lg_logsigmoid(x::Float32) = min(x, 0.0f0) - log1p(exp(-abs(x)))
@inline _lg_sigmoid(x::Float32) = inv(1.0f0 + exp(-x))
@inline _lg_logscore_certainty(s::Float32, ra::Float32, rb::Float32, ca::Float32, cb::Float32) =
    ((s - ra) + (s - rb)) + (ca + cb)
@inline _lg_logscore(s::Float32, ra::Float32, rb::Float32, za::Float32, zb::Float32) =
    _lg_logscore_certainty(s, ra, rb, _lg_logsigmoid(za), _lg_logsigmoid(zb))

@inline function _lg_lse_step(high::Float32, sumexp::Float32, s::Float32)
    s == -Inf32 && return high, sumexp
    if s > high
        return s, sumexp * exp(high - s) + 1.0f0
    end
    return high, sumexp + exp(s - high)
end

function lightglue_log_assignment!(out::AbstractMatrix{Float32}, sim::AbstractMatrix{Float32},
                                   za::AbstractVector{Float32}, zb::AbstractVector{Float32},
                                   row_lse::AbstractVector{Float32}, col_lse::AbstractVector{Float32})
    m, n = size(sim)
    size(out) == (m+1,n+1) && length(za) == m && length(zb) == n && length(row_lse) >= m && length(col_lse) >= n ||
        throw(DimensionMismatch("invalid LightGlue assignment shapes"))
    Base.require_one_based_indexing(out, sim, za, zb, row_lse, col_lse)
    @inbounds for i in 1:m
        high, total = -Inf32, 0.0f0
        for j in 1:n
            high, total = _lg_lse_step(high, total, sim[i,j])
        end
        row_lse[i] = high + log(total)
        out[i,n+1] = _lg_logsigmoid(-za[i])
    end
    @inbounds for j in 1:n
        high, total = -Inf32, 0.0f0
        for i in 1:m
            high, total = _lg_lse_step(high, total, sim[i,j])
        end
        col_lse[j] = high + log(total)
        out[m+1,j] = _lg_logsigmoid(-zb[j])
        for i in 1:m
            out[i,j] = _lg_logscore(sim[i,j], row_lse[i], col_lse[j], za[i], zb[j])
        end
    end
    out[m+1,n+1] = 0.0f0
    return out
end
