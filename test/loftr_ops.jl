function _loftr_ops_allocated(f::F) where {F}
    f()
    return @allocated f()
end

function _loftr_ops_attention_data()
    q = reshape(Float32.(1:12) ./ 8 .+ 1.0f0, 4, 3)
    k = reshape(Float32[mod(i, 7) + 1 for i in 0:19] ./ 8 .+ 1.0f0, 4, 5)
    v = reshape(Float32[mod(i, 11) - 4 for i in 0:19] ./ 4, 4, 5)
    # Pinned upstream LinearAttention with raw inputs before its ELU+1 feature map.
    expected = reshape(Float32[
        -0.117608115, 0.13239187, 0.45317107, 0.11910028,
        -0.117619626, 0.13238035, 0.45322758, 0.11952952,
        -0.117625907, 0.13237411, 0.45326087, 0.11978261,
    ], 4, 3)
    return q, k, v, expected
end

function _loftr_ops_position_data()
    feat = reshape(Float32.(0:47) ./ 16, 3, 2, 8, 1)
    # PositionEncodingSine values at the two opposite corners, both frequency modes.
    old = reshape(Float32[
        0.84147096, 0.91530234, 1.591471, 1.6653023, 1.6349225, 2.8658562, 2.3849225, 3.6158562,
        0.45362002, -0.3024925, 1.9717975, 1.0213531, 2.207443, 3.1062055, 2.8298776, 3.9010918,
    ], 8, 2)
    fixed = reshape(Float32[
        0.84147096, 0.91530234, 1.591471, 1.6653023, 1.5099999, 2.87495, 2.2599998, 3.62495,
        0.45362002, -0.3024925, 1.9717975, 1.0213531, 1.8424954, 3.1870501, 2.5824986, 3.9373,
    ], 8, 2)
    return feat, old, fixed
end

function _loftr_ops_fine_data()
    a = reshape(Float32[mod(i, 13) - 6 for i in 0:149] ./ 8, 3, 25, 2)
    b = reshape(Float32[mod(i, 17) - 8 for i in 0:149] ./ 8, 3, 25, 2)
    # Pinned upstream FineMatching spatial expectation before pixel rescaling.
    expected = reshape(Float32[-0.06472271, 0.041613016, 0.053050414, -0.018446952], 2, 2)
    return a, b, expected
end

function _loftr_ops_windows_reference(feat, ids, W, stride, w_c)
    out = zeros(Float32, size(feat, 3), W * W, length(ids))
    r = W ÷ 2
    for (m, id) in enumerate(ids)
        row, col = divrem(id - 1, w_c)
        for dy in -r:r, dx in -r:r
            y, x = row * stride + dy + 1, col * stride + dx + 1
            if 1 <= x <= size(feat, 1) && 1 <= y <= size(feat, 2)
                out[:, (dy + r) * W + dx + r + 1, m] .= feat[x, y, :, 1]
            end
        end
    end
    return out
end

function _loftr_ops_match_buffers(La, Lb; capacity=La)
    return (fill(Int32(-8), capacity), fill(Int32(-8), capacity), fill(-8.0f0, capacity),
            fill(-8.0f0, La + 1, Lb + 2), fill(-8.0f0, La + 1, Lb + 2),
            fill(-8.0f0, La + 1), fill(-8.0f0, Lb + 1))
end

function _loftr_ops_golden_tokens(file, key, ntokens::Int)
    tokens = NeuralFeatures.SafeTensors.read_tensor(file, key)::Matrix{Float32}
    size(tokens) == (256, ntokens) && return tokens
    size(tokens) == (ntokens, 256) || throw(DimensionMismatch("incorrect LoFTR oracle token shape for $key"))
    return copy(transpose(tokens))
end

function _loftr_ops_golden(func::F) where {F}
    path = joinpath(@__DIR__, "fixtures", "downloads", "phase3a_golden.safetensors")
    if !isfile(path)
        @test_skip isfile(path)
        return
    end
    st = NeuralFeatures.SafeTensors
    file = st.load_safetensors(path)
    for (case, grids) in enumerate(((20, 16, 20, 16), (24, 16, 16, 20), (12, 12, 12, 12)))
        p = "loftr_case$(case)_"
        a = _loftr_ops_golden_tokens(file, p * "feat_c0_tf", grids[1] * grids[2])
        b = _loftr_ops_golden_tokens(file, p * "feat_c1_tf", grids[3] * grids[4])
        ia = Int32.(st.read_tensor(file, p * "coarse_idx_a")) .+ 1
        ib = Int32.(st.read_tensor(file, p * "coarse_idx_b")) .+ 1
        scores = st.read_tensor(file, p * "mconf")
        func(a, b, grids, ia, ib, scores)
    end
end

@testset "LoFTR CPU operators" begin
    @testset "Activations and position encoding" begin
        x = Float32[-Inf, -16, -3, -0.0, 0.0, 1, Inf, NaN]
        out = similar(x)
        @test NeuralFeatures.loftr_leaky_relu!(out, x; slope=0.125f0) === out
        @test isequal(out, Float32[-Inf, -2, -0.375, -0.0, 0.0, 1, Inf, NaN])
        @test _loftr_ops_allocated(() -> NeuralFeatures.loftr_leaky_relu!(out, x)) == 0
        @test NeuralFeatures.loftr_elu_plus_one!(out, x) === out
        @test isequal(out, Float32[0, exp(-16.0f0), exp(-3.0f0), 1, 1, 2, Inf, NaN])
        @test _loftr_ops_allocated(() -> NeuralFeatures.loftr_elu_plus_one!(out, x)) == 0
        @test isequal(NeuralFeatures.loftr_elu_plus_one!(x, x), out)
        @test_throws DimensionMismatch NeuralFeatures.loftr_leaky_relu!(out, zeros(Float32, 2, 4))

        feat, old, fixed = _loftr_ops_position_data()
        packed = zeros(Float32, 8, 6)
        for (mode, oracle) in ((false, old), (true, fixed))
            @test NeuralFeatures.loftr_pack_posenc2d!(packed, feat; temp_bug_fix=mode) === packed
            @test packed[:, [1, 6]] ≈ oracle atol=3f-7
            @test packed[1, 1:3] ≈ vec(feat[:, 1, 1, 1]) .+ sin.(Float32[1, 2, 3])
            @test _loftr_ops_allocated(() ->
                NeuralFeatures.loftr_pack_posenc2d!(packed, feat; temp_bug_fix=mode)) == 0
        end
        @test_throws ArgumentError NeuralFeatures.loftr_pack_posenc2d!(zeros(Float32, 3, 6), zeros(Float32, 3, 2, 3, 1))
        @test_throws DimensionMismatch NeuralFeatures.loftr_pack_posenc2d!(zeros(Float32, 8, 5), feat)
    end

    @testset "Linear attention" begin
        q, k, v, ref = _loftr_ops_attention_data()
        out = similar(q)
        kv, sums, z = zeros(Float32, 2, 2, 2), zeros(Float32, 2, 2), zeros(Float32, 2, 3)
        @test NeuralFeatures.loftr_linear_attention!(out, q, k, v, kv, sums, z; num_heads=2) === out
        @test out ≈ ref atol=2f-7
        @test sums ≈ reshape(vec(sum(k; dims=2)), 2, 2)
        @test kv[:, :, 2] ≈ k[3:4, :] * transpose(v[3:4, :] ./ 5)
        @test z[2, :] ≈ vec(inv.(transpose(sums[:, 2]) * q[3:4, :] .+ 1f-6))
        @test _loftr_ops_allocated(() ->
            NeuralFeatures.loftr_linear_attention!(out, q, k, v, kv, sums, z; num_heads=2)) == 0
        @test_throws ArgumentError NeuralFeatures.loftr_linear_attention!(out, q, k, v, kv, sums, z; num_heads=3)
        @test_throws DimensionMismatch NeuralFeatures.loftr_linear_attention!(out, q, k, v, kv, sums, z[:, 1:2]; num_heads=2)
        empty = zeros(Float32, 4, 0)
        @test all(iszero, NeuralFeatures.loftr_linear_attention!(out, q, empty, empty, kv, sums, z; num_heads=2))
        @test all(iszero, kv) && all(iszero, sums) && all(==(inv(1.0f-6)), z)

        qb, kb, vb = cat(q, q, q; dims=3), cat(k, k, k; dims=3), cat(v, 2v, v; dims=3)
        ob = fill(-8.0f0, 4, 3, 3)
        work = (zeros(Float32, 2, 2, 2, 3), zeros(Float32, 2, 2, 3), zeros(Float32, 2, 3, 3))
        @test NeuralFeatures.loftr_linear_attention_batched!(ob, qb, kb, vb, work..., 0; num_heads=2) === ob
        @test all(==(-8.0f0), ob)
        @test NeuralFeatures.loftr_linear_attention_batched!(ob, qb, kb, vb, work..., 2; num_heads=2) === ob
        @test ob[:, :, 1] ≈ ref atol=2f-7
        @test ob[:, :, 2] ≈ 2ref atol=4f-7
        @test all(==(-8.0f0), ob[:, :, 3])
        @test _loftr_ops_allocated(() ->
            NeuralFeatures.loftr_linear_attention_batched!(ob, qb, kb, vb, work..., 2; num_heads=2)) == 0
        @test_throws DimensionMismatch NeuralFeatures.loftr_linear_attention_batched!(ob, qb, kb, vb, work..., 4; num_heads=2)
    end

    @testset "Dual softmax" begin
        a, b = zeros(Float32, 4, 20), zeros(Float32, 4, 12)
        work = _loftr_ops_match_buffers(20, 12)
        ia, ib, scores, conf, sim, ra, cb = work
        n = NeuralFeatures.loftr_dual_softmax_match!(work..., a, b, 5, 4, 4, 3; border_rm=1, threshold=0.0f0)
        @test n == 6
        @test ia[1:n] == Int32[7, 8, 9, 12, 13, 14]
        @test ib[1:n] == fill(Int32(6), 6)
        @test scores[1:n] ≈ fill(1.0f0 / 240, n)
        @test all(==(scores[1]), ra[1:20]) && all(==(scores[1]), cb[1:12])
        @test sim[21, 1] == sim[1, 13] == conf[21, 1] == conf[1, 13] == -8.0f0
        @test _loftr_ops_allocated(() ->
            NeuralFeatures.loftr_dual_softmax_match!(work..., a, b, 5, 4, 4, 3; border_rm=1, threshold=0.0f0)) == 0
        @test NeuralFeatures.loftr_dual_softmax_match!(work..., a, b, 5, 4, 4, 3; border_rm=1, threshold=scores[1]) == 0
        @test NeuralFeatures.loftr_dual_softmax_match!(work..., zeros(Float32, 4, 0), b, 0, 4, 4, 3) == 0
        @test_throws DimensionMismatch NeuralFeatures.loftr_dual_softmax_match!(
            _loftr_ops_match_buffers(20, 12; capacity=2)..., a, b, 5, 4, 4, 3; border_rm=1, threshold=0.0f0)

        c, d = zeros(Float32, 1, 9), zeros(Float32, 1, 9)
        c[5], d[1] = 1.0f0, 1.0f0
        scratch = _loftr_ops_match_buffers(9, 9)
        # The border wins the full row maximum, making the sole interior cell ineligible.
        @test NeuralFeatures.loftr_dual_softmax_match!(scratch..., c, d, 3, 3, 3, 3; border_rm=1, threshold=0.0f0) == 0
        @test scratch[6][5] == scratch[4][5, 1] > scratch[4][5, 5]
        _loftr_ops_golden() do fa, fb, grids, expected_a, expected_b, expected_scores
            buffers = _loftr_ops_match_buffers(size(fa, 2), size(fb, 2))
            count = NeuralFeatures.loftr_dual_softmax_match!(buffers..., fa, fb, grids...)
            @test count == length(expected_a)
            @test buffers[1][1:count] == expected_a
            @test buffers[2][1:count] == expected_b
            @test maximum(abs, buffers[3][1:count] - expected_scores; init=0.0f0) <= 2f-5
        end
    end

    @testset "Window gathering and DSNT" begin
        feat = reshape(Float32.(1:60), 6, 5, 2, 1)
        ids = Int32[1, 5, 9]
        windows = fill(-8.0f0, 2, 25, 4)
        @test NeuralFeatures.loftr_unfold_windows!(windows, feat, ids, 3, 3; stride=2) === windows
        @test windows[:, :, 1:3] == _loftr_ops_windows_reference(feat, ids, 5, 2, 3)
        # PyTorch F.unfold with kernel_size=5, padding=2 and stride=2.
        @test windows[1, :, 1] == Float32[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 0, 0, 7, 8, 9, 0, 0, 13, 14, 15]
        @test windows[2, :, 3] == Float32[45, 46, 47, 48, 0, 51, 52, 53, 54, 0, 57, 58, 59, 60, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        @test windows[:, 13, 2] == feat[3, 3, :, 1]
        @test all(==(-8.0f0), windows[:, :, 4])
        @test _loftr_ops_allocated(() -> NeuralFeatures.loftr_unfold_windows!(windows, feat, ids, 3, 3; stride=2)) == 0
        @test_throws ArgumentError NeuralFeatures.loftr_unfold_windows!(windows, feat, ids, 3, 3; W=4)
        @test_throws DimensionMismatch NeuralFeatures.loftr_unfold_windows!(windows, feat, ids, 4, 3)

        a, b, ref = _loftr_ops_fine_data()
        xy = fill(-8.0f0, 2, 3)
        @test NeuralFeatures.loftr_dsnt_fine_match!(xy, a, b, 0) === xy
        @test all(==(-8.0f0), xy)
        @test NeuralFeatures.loftr_dsnt_fine_match!(xy, a, b, 2) === xy
        @test xy[:, 1:2] ≈ ref atol=1f-7
        @test xy[:, 3] == fill(-8.0f0, 2)
        @test _loftr_ops_allocated(() -> NeuralFeatures.loftr_dsnt_fine_match!(xy, a, b, 2)) == 0
        flat = zeros(Float32, 3, 25, 1)
        @test all(iszero, NeuralFeatures.loftr_dsnt_fine_match!(zeros(Float32, 2, 1), flat, flat, 1))
        singleton = zeros(Float32, 3, 1, 1)
        @test NeuralFeatures.loftr_dsnt_fine_match!(zeros(Float32, 2, 1), singleton, singleton, 1; W=1) ==
            fill(-1.0f0, 2, 1)
    end
end

# The CPU runner needs no CUDA dependency. The standalone CUDA runner loads the
# extension before including this file.
let ext = Base.get_extension(NeuralFeatures, :NeuralFeaturesCUDAExt)
    if ext !== nothing && ext.CUDA.functional()
        cuda = ext.CUDA
        cuda.allowscalar(false)
        @testset "LoFTR CUDA operators" begin
            dev(x) = cuda.CuArray(x)
            feat, old, fixed = _loftr_ops_position_data()
            for T in (Float32, Float16)
                x = dev(T[-3, -0.0, 0, 2])
                @test ext.cuda_loftr_leaky_relu!(x, x; slope=0.125f0) === x
                @test isequal(Array(x), T[-0.375, -0.0, 0, 2])
                for (mode, ref) in ((false, old), (true, fixed))
                    result = ext.cuda_loftr_pack_posenc2d!(cuda.zeros(Float32, 8, 6), dev(T.(feat)); temp_bug_fix=mode)
                    @test Array(result)[:, [1, 6]] ≈ ref atol=3f-7
                end
                map = reshape(T.(1:60), 6, 5, 2, 1)
                ids = Int32[1, 5, 9]
                out = dev(fill(-8.0f0, 2, 25, 4))
                @test ext.cuda_loftr_unfold_windows!(out, dev(map), dev(ids), 3, 3; stride=2) === out
                @test Array(out)[:, :, 1:3] == _loftr_ops_windows_reference(map, ids, 5, 2, 3)
                @test all(==(-8.0f0), Array(out)[:, :, 4])
            end
            x = dev(Float32[-16, -3, -0.0, 0.0, 2])
            @test Array(ext.cuda_loftr_elu_plus_one!(x, x)) ≈ Float32[exp(-16.0f0), exp(-3.0f0), 1, 1, 3]
            q, k, v, ref = _loftr_ops_attention_data()
            out = cuda.zeros(Float32, 4, 3)
            kv, sums, z = cuda.zeros(Float32, 2, 2, 2), cuda.zeros(Float32, 2, 2), cuda.zeros(Float32, 2, 4)
            @test ext.cuda_loftr_linear_attention!(out, dev(q), dev(k), dev(v), kv, sums, view(z, :, 1:3); num_heads=2) === out
            @test Array(out) ≈ ref atol=2f-7
            @test all(iszero, Array(z)[:, 4])
            qb, kb, vb = cat(q, q, q; dims=3), cat(k, k, k; dims=3), cat(v, 2v, v; dims=3)
            ob = dev(fill(-8.0f0, 4, 3, 3))
            work = (cuda.zeros(Float32, 2, 2, 2, 3), cuda.zeros(Float32, 2, 2, 3), cuda.zeros(Float32, 2, 3, 3))
            @test ext.cuda_loftr_linear_attention_batched!(ob, dev(qb), dev(kb), dev(vb), work..., 0; num_heads=2) === ob
            @test all(==(-8.0f0), Array(ob))
            @test ext.cuda_loftr_linear_attention_batched!(ob, dev(qb), dev(kb), dev(vb), work..., 2; num_heads=2) === ob
            @test Array(ob)[:, :, 1] ≈ ref atol=2f-7
            @test Array(ob)[:, :, 2] ≈ 2ref atol=4f-7
            @test all(==(-8.0f0), Array(ob)[:, :, 3])
            a, b, fine_ref = _loftr_ops_fine_data()
            fine = dev(fill(-8.0f0, 2, 3))
            @test ext.cuda_loftr_dsnt_fine_match!(fine, dev(a), dev(b), 2) === fine
            @test Array(fine)[:, 1:2] ≈ fine_ref atol=1f-7
            @test Array(fine)[:, 3] == fill(-8.0f0, 2)

            buffers = map(dev, _loftr_ops_match_buffers(20, 12))
            candidates = ntuple(_ -> cuda.zeros(Int32, 21), 3)
            count = ext.cuda_loftr_dual_softmax_match!(
                buffers..., candidates..., cuda.zeros(Float32, 4, 20), cuda.zeros(Float32, 4, 12),
                5, 4, 4, 3; border_rm=1, threshold=0.0f0)
            @test count == 6
            @test Array(buffers[1])[1:count] == Int32[7, 8, 9, 12, 13, 14]
            @test Array(buffers[2])[1:count] == fill(Int32(6), 6)
            @test Array(buffers[3])[1:count] ≈ fill(1.0f0 / 240, count)
            @test_throws DimensionMismatch ext.cuda_loftr_dual_softmax_match!(
                map(dev, _loftr_ops_match_buffers(20, 12; capacity=5))..., candidates...,
                cuda.zeros(Float32, 4, 20), cuda.zeros(Float32, 4, 12), 5, 4, 4, 3; border_rm=1, threshold=0.0f0)
            empty_candidates = ntuple(_ -> cuda.zeros(Int32, 0), 3)
            @test ext.cuda_loftr_dual_softmax_match!(
                map(dev, _loftr_ops_match_buffers(20, 0; capacity=0))..., empty_candidates...,
                cuda.zeros(Float32, 4, 20), cuda.zeros(Float32, 4, 0), 5, 4, 0, 3) == 0
            _loftr_ops_golden() do fa, fb, grids, expected_a, expected_b, expected_scores
                La = size(fa, 2)
                scratch = map(dev, _loftr_ops_match_buffers(La, size(fb, 2)))
                cand = ntuple(_ -> cuda.zeros(Int32, La), 3)
                n = ext.cuda_loftr_dual_softmax_match!(scratch..., cand..., dev(fa), dev(fb), grids...)
                @test n == length(expected_a)
                @test Array(scratch[1])[1:n] == expected_a
                @test Array(scratch[2])[1:n] == expected_b
                @test maximum(abs, Array(scratch[3])[1:n] - expected_scores; init=0.0f0) <= 2f-5
            end
        end
    end
end
