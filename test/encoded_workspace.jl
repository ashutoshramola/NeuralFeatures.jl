function _check_encoded_workspace(model, ea, eb, a, b, expected, compare)
    ha, wa = ea.image_size
    hb, wb = eb.image_size
    ws = if model.spec isa NeuralFeatures.FeaturePipeline
        NeuralFeatures.workspace(model; height=ha, width=wa, max_keypoints_a=model.spec.extractor.max_keypoints)
    else
        NeuralFeatures.workspace(model; height=ha, width=wa, height_b=hb, width_b=wb)
    end
    first = NeuralFeatures.match_encoded!(ws, model, ea, eb)
    # Change the source frame while preserving the A/B workspace dimensions.
    next_image = circshift(a, (3, 0))
    next = NeuralFeatures.encode_image(model, next_image)
    second = NeuralFeatures.match_encoded!(ws, model, next, eb)
    compare(NeuralFeatures.to_host(second), NeuralFeatures.to_host(match_images(model, next_image, b)))
    compare(NeuralFeatures.to_host(first), expected)
end
