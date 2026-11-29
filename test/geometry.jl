@testset "Synthetic & Learned Geometry Checks" begin
    @testset "Synthetic MNN & Coordinate Orientation" begin
        kpts_a = Float32[10 30 50; 20 40 60]
        kpts_b = Float32[12 52 32; 25 65 45]
        descs_a = Float32[
            1 0 0;
            0 1 0;
            0 0 1;
            0 0 0
        ]
        descs_b = Float32[
            1 0 0;
            0 0 1;
            0 1 0;
            0 0 0
        ]
        fa = NeuralFeatures.Features(NeuralFeatures.XFeatDescriptor(), kpts_a, ones(Float32, 3), descs_a, (100, 100))
        fb = NeuralFeatures.Features(NeuralFeatures.XFeatDescriptor(), kpts_b, ones(Float32, 3), descs_b, (100, 100))

        m = match_features(NeuralFeatures.MutualNearestNeighbors(), fa, fb)
        @test m.indices_a == Int32[1, 2, 3]
        @test m.indices_b == Int32[1, 3, 2]
        @test m.scores == Float32[1, 1, 1]

        # Swapping pair order swaps indices cleanly
        m_rev = match_features(NeuralFeatures.MutualNearestNeighbors(), fb, fa)
        @test m_rev.indices_a == Int32[1, 2, 3]
        @test m_rev.indices_b == Int32[1, 3, 2]
    end

    @testset "ImageTensor Input Layout Consistency" begin
        # Grayscale Matrix (H, W) vs explicit :WHCB (W, H, 1, 1)
        h, w = 64, 80
        mat = Float32[0.5f0 + 0.4f0 * sin(0.2f0 * x + 0.1f0 * y) for y in 1:h, x in 1:w]
        whcb = reshape(permutedims(mat), w, h, 1, 1)
        @test NeuralFeatures._to_whcb_f32(mat) == whcb
        @test NeuralFeatures._to_whcb_f32(NeuralFeatures.ImageTensor(mat, :HW)) == whcb
    end

    dl_dir = joinpath(@__DIR__, "fixtures", "downloads")
    ckpt_path = joinpath(dl_dir, "xfeat.safetensors")
    golden_path = joinpath(dl_dir, "xfeat_golden.safetensors")
    if isfile(ckpt_path) && isfile(golden_path)
        @testset "Translated Pair Geometry Recovery" begin
            st = NeuralFeatures.SafeTensors
            sf = st.load_safetensors(golden_path)
            img_a = st.read_tensor(sf, "case1_img_a")::Array{Float32,4}
            img_b = st.read_tensor(sf, "case1_img_b")::Array{Float32,4}
            it_a = NeuralFeatures.ImageTensor(img_a, :WHCB)
            it_b = NeuralFeatures.ImageTensor(img_b, :WHCB)

            xf = prepare(NeuralFeatures.XFeat(); checkpoint_path = ckpt_path)
            xfs = prepare(NeuralFeatures.XFeatStar(); checkpoint_path = ckpt_path)

            sp_m = match_images(xf, it_a, it_b)
            dx_sp = sp_m.keypoints_b[1, :] .- sp_m.keypoints_a[1, :]
            dy_sp = sp_m.keypoints_b[2, :] .- sp_m.keypoints_a[2, :]
            med_dx_sp = sort(dx_sp)[cld(length(dx_sp), 2)]
            med_dy_sp = sort(dy_sp)[cld(length(dy_sp), 2)]
            @test length(dx_sp) >= 100
            @test abs(med_dx_sp - 12.0f0) < 0.25f0
            @test abs(med_dy_sp - (-7.0f0)) < 0.25f0

            star_m = match_images(xfs, it_a, it_b)
            pt_sa = st.read_tensor(sf, "case1_star_pts_a")::Matrix{Float32}
            pt_sb = st.read_tensor(sf, "case1_star_pts_b")::Matrix{Float32}
            dx_st = star_m.keypoints_b[1, :] .- star_m.keypoints_a[1, :]
            dy_st = star_m.keypoints_b[2, :] .- star_m.keypoints_a[2, :]
            dx_pt = pt_sb[1, :] .- pt_sa[1, :]
            dy_pt = pt_sb[2, :] .- pt_sa[2, :]
            med_dx_st = sort(dx_st)[cld(length(dx_st), 2)]
            med_dy_st = sort(dy_st)[cld(length(dy_st), 2)]
            med_dx_pt = sort(dx_pt)[cld(length(dx_pt), 2)]
            med_dy_pt = sort(dy_pt)[cld(length(dy_pt), 2)]
            @test length(dx_st) >= 100
            @test abs(med_dx_st - med_dx_pt) < 0.05f0
            @test abs(med_dy_st - med_dy_pt) < 0.05f0

            # Identity pair check
            id_sp = match_images(xf, it_a, it_a)
            @test !isempty(id_sp.scores)
            @test maximum(abs.(id_sp.keypoints_b .- id_sp.keypoints_a)) == 0.0f0
            id_star = match_images(xfs, it_a, it_a)
            @test !isempty(id_star.scores)
            dx_id = id_star.keypoints_b[1, :] .- id_star.keypoints_a[1, :]
            dy_id = id_star.keypoints_b[2, :] .- id_star.keypoints_a[2, :]
            # Upstream XFeat* fine_matcher exhibits ~0.7-0.8 px refiner bias on identical synthetic patches
            @test abs(sort(dx_id)[cld(length(dx_id), 2)]) < 1.0f0
            @test abs(sort(dy_id)[cld(length(dy_id), 2)]) < 1.0f0

            # Non-periodic multi-blob texture translated by (16, -8) recovers shift with XFeat*
            h2, w2 = 256, 320
            rng_tex = Random.Xoshiro(7)
            img2_a = fill(0.4f0, h2, w2)
            for _ in 1:60
                cx = rand(rng_tex, 32:(w2 - 32))
                cy = rand(rng_tex, 32:(h2 - 32))
                amp = rand(rng_tex, Bool) ? 0.55f0 : -0.35f0
                sig2 = Float32(rand(rng_tex, 8:20))
                for y in max(1, cy - 12):min(h2, cy + 12), x in max(1, cx - 12):min(w2, cx + 12)
                    img2_a[y, x] += amp * exp(-Float32((x - cx)^2 + (y - cy)^2) / sig2)
                end
            end
            img2_a .= clamp.(img2_a .+ 0.02f0 .* randn(rng_tex, Float32, h2, w2), 0.0f0, 1.0f0)
            img2_b = zeros(Float32, h2, w2)
            for y in 1:h2, x in 1:w2
                sx = x - 16
                sy = y + 8
                if 1 <= sx <= w2 && 1 <= sy <= h2
                    img2_b[y, x] = img2_a[sy, sx]
                end
            end
            star2 = match_images(xfs, img2_a, img2_b)
            dx2 = star2.keypoints_b[1, :] .- star2.keypoints_a[1, :]
            dy2 = star2.keypoints_b[2, :] .- star2.keypoints_a[2, :]
            @test length(dx2) >= 150
            @test abs(sort(dx2)[cld(length(dx2), 2)] - 16.0f0) < 1.5f0
            @test abs(sort(dy2)[cld(length(dy2), 2)] - (-8.0f0)) < 1.5f0
            verified = NeuralFeatures.verify_matches(star2; model=:homography, image_size_a=(h2, w2))
            @test verified.num_inliers >= 100
            @test verified.coverage > 0.1f0
            filtered = NeuralFeatures.filter_inliers(star2, verified)
            @test length(filtered.scores) == verified.num_inliers

            sf = nothing
            GC.gc()
        end
    end
end

function _test_homography_project(h, p)
    projected = h * vcat(p, ones(1, size(p, 2)))
    return projected[1:2, :] ./ projected[3:3, :]
end

function _test_stereo_case(rng, n)
    angle = 0.09
    t = [0.4, 0.06, 0.1]
    r = [cos(angle) 0 sin(angle); 0 1 0; -sin(angle) 0 cos(angle)]
    k = [520.0 0 320; 0 515.0 240; 0 0 1]
    world = vcat(3 .* rand(rng, 2, n) .- 1.5, 3 .+ 6 .* rand(rng, 1, n))
    a = k * world
    b = k * (r * world .+ t)
    tx = [0 -t[3] t[2]; t[3] 0 -t[1]; -t[2] t[1] 0]
    f = transpose(inv(k)) * tx * r * inv(k)
    f ./= NeuralFeatures.LinearAlgebra.norm(f)
    return a[1:2, :] ./ a[3:3, :], b[1:2, :] ./ b[3:3, :], f
end

function _test_sampson(f, a, b)
    fa = f * [a[1], a[2], 1]
    fb = transpose(f) * [b[1], b[2], 1]
    return (fa[1] * b[1] + fa[2] * b[2] + fa[3])^2 / (sum(abs2, fa[1:2]) + sum(abs2, fb[1:2]))
end

@testset "Geometric verification" begin
    @testset "Spatial coverage" begin
        cover = NeuralFeatures.spatial_coverage
        @test cover(zeros(Float32, 2, 0), (16, 20)) === 0f0
        @test cover(Float32[1 2 2; 2 1 2], (16, 20); grid=(2, 4)) === 0.125f0
        a = [0.5 10.5 0.5 20.5 NaN 2 20.51 1; 0.5 0.5 8.5 16.5 3 Inf 1 0.49]
        @test cover(a, (16, 20); grid=(2, 2)) === 1f0
        @test cover(a, BitVector([true,true,false,false,true,true,true,true]), (16, 20); grid=(2, 2)) === 0.5f0
        @test cover(view(a, :, 5:8), (16, 20); grid=(2, 2)) === 0f0
        @test_throws DimensionMismatch cover(zeros(3, 2), (16, 20))
        @test_throws DimensionMismatch cover(a, [true], (16, 20))
        @test_throws ArgumentError cover(a, (0, 20))
        @test_throws ArgumentError cover(a, (16, 20); grid=(2, -1))
    end

    @testset "Homography" begin
        rng = Random.Xoshiro(1504)
        h = [1.03 -0.04 13.0; 0.05 0.98 -9.0; 0.0003 -0.0002 1.0]
        a = vcat(40 .+ 550 .* rand(rng, 1, 100), 20 .+ 430 .* rand(rng, 1, 100))
        b = _test_homography_project(h, a)
        exact = NeuralFeatures.estimate_homography(a, b; threshold=1e-6)
        @test exact.model === :homography && exact.num_inliers == 100
        @test exact.inliers isa Vector{Bool} && exact.inlier_ratio == 1f0 && exact.coverage == 0f0
        @test exact.matrix ≈ h atol=1e-9
        @test NeuralFeatures.estimate_homography(a[:, 1:4], b[:, 1:4]; refine=false).matrix ≈ h atol=1e-8
        special = [1.0 0 0; 0 1 2; 0.01 0.001 0]
        unit = NeuralFeatures.estimate_homography(a, _test_homography_project(special, a); threshold=1e-6)
        @test unit.num_inliers == 100
        @test NeuralFeatures.LinearAlgebra.norm(unit.matrix) ≈ 1.0

        noisy = b .+ 0.25 .* randn(rng, size(b))
        noisy[:, 1:40] .= 30 .+ 450 .* rand(rng, 2, 40)
        noisy[1, 3] = NaN
        robust = NeuralFeatures.estimate_homography(a, noisy; threshold=1.3, seed=UInt64(10))
        @test count(robust.inliers[41:end]) >= 59
        @test count(robust.inliers[1:40]) <= 1
        @test maximum(abs, _test_homography_project(robust.matrix, a) - b) < 0.5
        repeat = NeuralFeatures.estimate_homography(a, noisy; threshold=1.3, seed=UInt64(10))
        @test robust.matrix == repeat.matrix && robust.inliers == repeat.inliers

        line = [1.0 2 3 4 5 6; 2 4 6 8 10 12]
        for x in (a[:, 1:3], line, [1.0 2 3 3; 1 1 1 4], fill(NaN, 2, 8))
            failed = NeuralFeatures.estimate_homography(x, x; max_iters=20)
            @test failed.num_inliers == 0 && iszero(failed.matrix)
            @test failed.inliers == falses(size(x, 2))
        end
    end

    @testset "Fundamental matrix and filtering" begin
        rng = Random.Xoshiro(517)
        a, b, true_f = _test_stereo_case(rng, 120)
        fit = NeuralFeatures.estimate_fundamental(a, b; threshold=1e-5)
        @test fit.model === :fundamental && fit.num_inliers == 120
        @test min(NeuralFeatures.LinearAlgebra.norm(fit.matrix - true_f),
                  NeuralFeatures.LinearAlgebra.norm(fit.matrix + true_f)) < 1e-10
        noisy_a = a .+ 0.12 .* randn(rng, size(a))
        noisy_b = b .+ 0.12 .* randn(rng, size(b))
        noisy_b[:, 1:42] .= 120 .+ 270 .* rand(rng, 2, 42)
        robust = NeuralFeatures.estimate_fundamental(noisy_a, noisy_b; threshold=0.85, seed=UInt64(991))
        @test NeuralFeatures.LinearAlgebra.rank(robust.matrix) == 2
        @test NeuralFeatures.LinearAlgebra.norm(robust.matrix) ≈ 1.0
        @test count(robust.inliers[43:end]) >= 76
        @test count(robust.inliers[1:42]) <= 3
        @test maximum(i -> _test_sampson(robust.matrix, a[:, i], b[:, i]), 43:120) < 0.35
        repeat = NeuralFeatures.estimate_fundamental(noisy_a, noisy_b; threshold=0.85, seed=UInt64(991))
        @test robust.matrix == repeat.matrix && robust.inliers == repeat.inliers
        fail = NeuralFeatures.estimate_fundamental(a[:, 1:7], b[:, 1:7])
        @test fail.num_inliers == 0 && iszero(fail.matrix) && fail.inliers == falses(7)
        @test iszero(NeuralFeatures.estimate_fundamental(ones(2, 8), ones(2, 8); max_iters=3).matrix)
        @test_throws DimensionMismatch NeuralFeatures.estimate_fundamental(a, b[:, 1:20])
        @test_throws DimensionMismatch NeuralFeatures.estimate_homography(zeros(3, 5), zeros(3, 5))
        @test_throws ArgumentError NeuralFeatures.estimate_homography(a, b; threshold=Inf)
        @test_throws ArgumentError NeuralFeatures.estimate_homography(a, b; max_iters=0)
        @test_throws ArgumentError NeuralFeatures.estimate_fundamental(a, b; confidence=1)

        for (model, pa, pb) in ((:fundamental, noisy_a, noisy_b), (:homography, a, a .+ [12.0; 0.0]))
            cm = NeuralFeatures.CoordinateMatches(Float32.(pa), Float32.(pb), Float32.(1:120) ./ 120f0)
            no_sizes = NeuralFeatures.verify_matches(cm; model)
            result = NeuralFeatures.verify_matches(cm; model, image_size_a=(480, 640), image_size_b=(240, 480))
            @test result.matrix == no_sizes.matrix && result.inliers == no_sizes.inliers
            @test result.coverage == min(
                NeuralFeatures.spatial_coverage(cm.keypoints_a, result.inliers, (480, 640)),
                NeuralFeatures.spatial_coverage(cm.keypoints_b, result.inliers, (240, 480)),
            )
            @test no_sizes.coverage == 0f0 && result.coverage > 0f0
            filtered = @inferred NeuralFeatures.filter_inliers(cm, result)
            @test filtered.keypoints_a == cm.keypoints_a[:, result.inliers]
            @test filtered.keypoints_b == cm.keypoints_b[:, result.inliers]
            @test filtered.scores == cm.scores[result.inliers]
            @test_throws ArgumentError NeuralFeatures.verify_matches(cm; model=:affine)
            @test_throws DimensionMismatch NeuralFeatures.filter_inliers(cm, fail)
        end
        empty = NeuralFeatures.CoordinateMatches(zeros(Float32, 2, 0), zeros(Float32, 2, 0), Float32[])
        verified = NeuralFeatures.verify_matches(empty)
        @test verified.inlier_ratio == 0f0 && isempty(NeuralFeatures.filter_inliers(empty, verified).scores)
    end
end
