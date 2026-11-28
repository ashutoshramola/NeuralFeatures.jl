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

            sf = nothing
            GC.gc()
        end
    end
end
