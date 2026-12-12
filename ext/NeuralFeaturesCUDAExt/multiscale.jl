const _Phase5CuArray{T,N} = CUDA.CuArray{T,N,CUDA.CUDACore.default_memory}

_phase5_cuda_input(image::NeuralFeatures._InferenceImage) = CUDA.CuArray(NeuralFeatures._to_whcb_f32(image))
_phase5_cuda_input(image::CUDA.AnyCuArray{<:Real,2}) = _phase5_cuda_input(NeuralFeatures.ImageTensor(image))

function _phase5_cuda_input(image::NeuralFeatures.ImageTensor{T,N,A})::_Phase5CuArray{Float32,4} where {T<:Real,N,A<:CUDA.AnyCuArray{T,N}}
    source = image.data
    return CUDA.device!(_dense_warp_cuda_device(source)) do
        if image.layout === :WHCB && source isa _Phase5CuArray{Float32,4}
            return source
        end
        data = if source isa _Phase5CuArray{Float32,N}
            source
        elseif T === Float32
            CUDA.CuArray(source)
        else
            NeuralFeatures._img_f32.(source)
        end
        layout = image.layout
        out = if layout === :HW
            reshape(permutedims(data, (2, 1)), size(data, 2), size(data, 1), 1, 1)
        elseif layout === :HWC
            reshape(permutedims(data, (2, 1, 3)), size(data, 2), size(data, 1), size(data, 3), 1)
        elseif layout === :CHW
            reshape(permutedims(data, (3, 2, 1)), size(data, 3), size(data, 2), size(data, 1), 1)
        elseif layout === :WHC
            reshape(data, size(data, 1), size(data, 2), size(data, 3), 1)
        elseif layout === :NCHW
            permutedims(data, (4, 3, 2, 1))
        else
            data
        end
        return out isa _Phase5CuArray{Float32,4} ? out : CUDA.CuArray(out)
    end
end

NeuralFeatures._cuda_img_input(image::CUDA.AnyCuArray{<:Real,2}) = _phase5_cuda_input(image)
NeuralFeatures._cuda_img_input(image::NeuralFeatures.ImageTensor{T,N,A}) where {T<:Real,N,A<:CUDA.AnyCuArray{T,N}} =
    _phase5_cuda_input(image)

NeuralFeatures._multiscale_resize!(dst::CUDA.CuArray{Float32,4}, src::CUDA.CuArray{Float32,4}) =
    cuda_resize_bilinear!(dst, src)

NeuralFeatures._multiscale_pad!(dst::CUDA.CuArray{Float32,4}, src::CUDA.CuArray{Float32,4}, dx::Int, dy::Int) =
    cuda_replicate_pad2d!(dst, src, 0, dx, 0, dy)

function _multiscale_flip_kernel!(img, width::Int, half::Int, count::Int)
    i = _cuda_operator_index()
    if i <= count
        row, x = divrem(i - 1, half)
        ia, ib = row * width + x + 1, (row + 1) * width - x
        @inbounds img[ia], img[ib] = img[ib], img[ia]
    end
    return nothing
end

function NeuralFeatures._multiscale_flip!(img::CUDA.CuArray{Float32,4})
    w, h, c, b = size(img)
    half = w ÷ 2
    count = half * h * c * b
    if count != 0
        threads = _CUDA_OPERATOR_THREADS
        CUDA.@cuda threads=threads blocks=cld(count, threads) _multiscale_flip_kernel!(img, w, half, count)
    end
    return img
end

function _multiscale_cuda_workspace(model, a::Tuple{Int,Int}, b::Tuple{Int,Int})
    return NeuralFeatures._multiscale_workspace(CUDA.CuArray{Float32,4}(undef, 0, 0, 0, 0),
        length(model.spec.scales), a, b, model.context.backend.device)
end

function NeuralFeatures.workspace(model::NeuralFeatures.PreparedModel{<:NeuralFeatures.MultiScaleMatcher,NeuralFeatures.CUDABackend};
                                  height::Int, width::Int, batch::Int=1)
    batch == 1 || throw(ArgumentError("MultiScaleMatcher requires batch == 1"))
    return CUDA.device!(model.context.backend.device) do
        _multiscale_cuda_workspace(model, (height, width), (height, width))
    end
end

function NeuralFeatures.match_images(
    model::NeuralFeatures.PreparedModel{<:NeuralFeatures.MultiScaleMatcher,NeuralFeatures.CUDABackend},
    image_a::NeuralFeatures._InferenceImage, image_b::NeuralFeatures._InferenceImage,
)::_AdaptiveCUDAResult
    return CUDA.device!(model.context.backend.device) do
        a, b = _phase5_cuda_input(image_a), _phase5_cuda_input(image_b)
        _cuda_check_device(a, model.context.backend.device, "MultiScaleMatcher image A")
        _cuda_check_device(b, model.context.backend.device, "MultiScaleMatcher image B")
        ws = _multiscale_cuda_workspace(model, (size(a, 2), size(a, 1)), (size(b, 2), size(b, 1)))
        _adaptive_cuda_result(NeuralFeatures._multiscale_run!(ws, model, a, b), model.context.backend)
    end
end

function NeuralFeatures.match_images!(
    ws::NeuralFeatures.MultiScaleWorkspace{<:CUDA.CuArray},
    model::NeuralFeatures.PreparedModel{<:NeuralFeatures.MultiScaleMatcher,NeuralFeatures.CUDABackend},
    image_a::NeuralFeatures._InferenceImage, image_b::NeuralFeatures._InferenceImage,
)::_AdaptiveCUDAResult
    ws.device == model.context.backend.device || throw(ArgumentError("workspace resides on a different CUDA device"))
    return CUDA.device!(ws.device) do
        a, b = _phase5_cuda_input(image_a), _phase5_cuda_input(image_b)
        _cuda_check_device(a, ws.device, "MultiScaleMatcher image A")
        _cuda_check_device(b, ws.device, "MultiScaleMatcher image B")
        _adaptive_cuda_result(NeuralFeatures._multiscale_run!(ws, model, a, b), model.context.backend)
    end
end
