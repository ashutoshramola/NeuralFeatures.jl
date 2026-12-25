function conv2d_out_size(W::Int, H::Int, KW::Int, KH::Int;
                         stride::Tuple{Int,Int}=(1, 1), padding::Tuple{Int,Int}=(0, 0),
                         dilation::Tuple{Int,Int}=(1, 1))
    W > 0 && H > 0 && KW > 0 && KH > 0 || throw(ArgumentError("input and kernel sizes must be positive"))
    sx, sy = stride
    px, py = padding
    dx, dy = dilation
    sx > 0 && sy > 0 || throw(ArgumentError("strides must be positive"))
    px >= 0 && py >= 0 || throw(ArgumentError("padding must be nonnegative"))
    dx > 0 && dy > 0 || throw(ArgumentError("dilations must be positive"))

    padded_w = Base.checked_add(W, Base.checked_mul(2, px))
    padded_h = Base.checked_add(H, Base.checked_mul(2, py))
    Wout = fld(padded_w - Base.checked_mul(dx, KW - 1) - 1, sx) + 1
    Hout = fld(padded_h - Base.checked_mul(dy, KH - 1) - 1, sy) + 1
    Wout > 0 && Hout > 0 || throw(ArgumentError("convolution output size must be positive"))
    return Wout, Hout
end

function _check_channel_vector(v::Union{Nothing,AbstractVector{Float32}}, channels::Int, name::String)
    if v !== nothing
        Base.require_one_based_indexing(v)
        length(v) == channels || throw(DimensionMismatch("$name must have $channels entries"))
    end
    return nothing
end

function _check_bn_vectors(channels::Int, mean::Vector{Float32}, var::Vector{Float32},
                           γ::Union{Nothing,Vector{Float32}}, β::Union{Nothing,Vector{Float32}})
    _check_channel_vector(mean, channels, "mean")
    _check_channel_vector(var, channels, "variance")
    _check_channel_vector(γ, channels, "scale")
    _check_channel_vector(β, channels, "shift")
    return nothing
end

@inline function _fold_bn_channel(c::Int, b::Union{Nothing,Vector{Float32}},
                                  mean::Vector{Float32}, var::Vector{Float32},
                                  γ::Union{Nothing,Vector{Float32}}, β::Union{Nothing,Vector{Float32}},
                                  eps::Float32)
    gamma_c = γ === nothing ? 1.0 : Float64(γ[c])
    beta_c = β === nothing ? 0.0 : Float64(β[c])
    bias_c = b === nothing ? 0.0 : Float64(b[c])
    scale = gamma_c / sqrt(Float64(var[c]) + Float64(eps))
    return scale, Float32(beta_c + scale * (bias_c - Float64(mean[c])))
end

function fold_conv_bn(w::Array{Float32,4}, b::Union{Nothing,Vector{Float32}},
                      mean::Vector{Float32}, var::Vector{Float32},
                      γ::Union{Nothing,Vector{Float32}}, β::Union{Nothing,Vector{Float32}};
                      eps::Float32=1.0f-5)
    KW, KH, Cin, Cout = size(w)
    _check_bn_vectors(Cout, mean, var, γ, β)
    _check_channel_vector(b, Cout, "bias")
    weights = similar(w)
    bias = Vector{Float32}(undef, Cout)
    @inbounds for co in 1:Cout
        scale, bias[co] = _fold_bn_channel(co, b, mean, var, γ, β, eps)
        for ci in 1:Cin, ky in 1:KH, kx in 1:KW
            weights[kx, ky, ci, co] = Float32(Float64(w[kx, ky, ci, co]) * scale)
        end
    end
    return weights, bias
end

function fold_linear_bn(w::Matrix{Float32}, b::Union{Nothing,Vector{Float32}},
                        mean::Vector{Float32}, var::Vector{Float32},
                        γ::Union{Nothing,Vector{Float32}}, β::Union{Nothing,Vector{Float32}};
                        eps::Float32=1.0f-5)
    Dout, Din = size(w)
    _check_bn_vectors(Dout, mean, var, γ, β)
    _check_channel_vector(b, Dout, "bias")
    weights = similar(w)
    bias = Vector{Float32}(undef, Dout)
    @inbounds for co in 1:Dout
        scale, bias[co] = _fold_bn_channel(co, b, mean, var, γ, β, eps)
        for ci in 1:Din
            weights[co, ci] = Float32(Float64(w[co, ci]) * scale)
        end
    end
    return weights, bias
end

@inline _conv_activate(v::Float32, relu::Bool) = relu ? max(v, 0.0f0) : v

function _conv2d_pointwise!(out::Array{Float32,4}, x::Array{Float32,4}, w::Array{Float32,4},
                             b::Union{Nothing,Vector{Float32}}, relu::Bool)
    W, H, Cin, B = size(x)
    Cout = size(out, 3)
    positions = W * H
    # Reshaping a view avoids allocating a new dense array header for the weights.
    w_mat = reshape(view(w, :, :, :, :), Cin, Cout)
    for bi in 1:B
        x_mat = reshape(view(x, :, :, :, bi), positions, Cin)
        out_mat = reshape(view(out, :, :, :, bi), positions, Cout)
        LinearAlgebra.mul!(out_mat, x_mat, w_mat)
        if b !== nothing || relu
            @inbounds for co in 1:Cout, oy in 1:H, ox in 1:W
                v = out[ox, oy, co, bi]
                b === nothing || (v += b[co])
                out[ox, oy, co, bi] = _conv_activate(v, relu)
            end
        end
    end
    return out
end

function _conv2d_tiled!(out::Array{Float32,4}, x::Array{Float32,4}, w::Array{Float32,4},
                        b::Union{Nothing,Vector{Float32}}, scratch::Vector{Float32},
                        stride::Tuple{Int,Int}, padding::Tuple{Int,Int}, dilation::Tuple{Int,Int},
                        relu::Bool, tile_positions::Int)
    W, H, Cin, B = size(x)
    KW, KH, _, Cout = size(w)
    Wout, Hout = size(out, 1), size(out, 2)
    positions = Wout * Hout
    K = KW * KH * Cin
    col_capacity = Base.checked_mul(tile_positions, K)
    needed = Base.checked_add(col_capacity, Base.checked_mul(tile_positions, Cout))
    length(scratch) < needed && resize!(scratch, needed)
    w_mat = reshape(view(w, :, :, :, :), K, Cout)
    sx, sy = stride
    px, py = padding
    dx, dy = dilation

    for bi in 1:B, start in 0:tile_positions:(positions - 1)
        P = min(tile_positions, positions - start)
        col = reshape(view(scratch, 1:(P * K)), P, K)
        tile = reshape(view(scratch, (col_capacity + 1):(col_capacity + P * Cout)), P, Cout)
        @inbounds for ci in 1:Cin, ky in 1:KH, kx in 1:KW
            k = kx + KW * (ky - 1 + KH * (ci - 1))
            offset_x = (kx - 1) * dx - px + 1
            offset_y = (ky - 1) * dy - py + 1
            for p in 1:P
                oy, ox = divrem(start + p - 1, Wout)
                ix = ox * sx + offset_x
                iy = oy * sy + offset_y
                col[p, k] = 1 <= ix <= W && 1 <= iy <= H ? x[ix, iy, ci, bi] : 0.0f0
            end
        end

        LinearAlgebra.mul!(tile, col, w_mat)
        @inbounds for co in 1:Cout, p in 1:P
            oy, ox = divrem(start + p - 1, Wout)
            v = tile[p, co]
            b === nothing || (v += b[co])
            out[ox + 1, oy + 1, co, bi] = _conv_activate(v, relu)
        end
    end
    return out
end

# Bootstrap sticky workers with @threads :static once, then hand them new chunks
# through reusable events. The slots keep each argument concrete for inference.
# `pending`, not `done`, says whether workers have finished: an exception thrown into
# a waiting caller can consume the `done` wake-up. `epoch` numbers each call, and
# `gen` hands that number to a lane, so a repeated wake-up never runs a lane twice.
# Lane i belongs to the i-th thread of the default pool; a call uses `lanes` lanes from `first` on.
mutable struct _CPUStaticRows{F,R<:Tuple,A<:Tuple}
    const run::F
    const slots::R
    const idle::A
    const lock::ReentrantLock
    const done::Base.Event
    const pending::Threads.Atomic{Int}
    wake::Vector{Base.Event}
    gen::Vector{Threads.Atomic{Int}}
    errors::Vector{Any}
    items::Int
    first::Int
    lanes::Int
    epoch::Int
end

_CPUStaticRows(run::F, slots::R) where {F,R<:Tuple} =
    _CPUStaticRows(run, slots, map(getindex, slots), ReentrantLock(), Base.Event(true),
                   Threads.Atomic{Int}(0), Base.Event[], Threads.Atomic{Int}[], Any[], 0, 1, 0, 0)

const _CPU_EMPTY_IMAGE = Array{Float32,4}(undef, 0, 0, 0, 0)

@inline function _cpu_run_lane!(team::_CPUStaticRows, lane::Int)
    width, extra = divrem(team.items, team.lanes)
    k = lane - team.first + 1
    lo = (k - 1) * width + min(k - 1, extra) + 1
    hi = k * width + min(k, extra)
    team.run(lo, hi, map(getindex, team.slots)...)
    return nothing
end

function _cpu_row_worker!(team::_CPUStaticRows, lane::Int, wake::Base.Event, gen::Threads.Atomic{Int},
                          cancelled::Threads.Atomic{Bool})
    seen = 0
    while true
        wait(wake)
        cancelled[] && return nothing
        epoch = gen[]
        epoch == seen && continue
        seen = epoch
        try
            _cpu_run_lane!(team, lane)
        catch err
            team.errors[lane] = err
        finally
            Threads.atomic_add!(team.pending, -1) == 1 && notify(team.done)
        end
    end
end

function _cpu_pin_row_worker!(team::_CPUStaticRows, lane::Int, wake::Base.Event, gen::Threads.Atomic{Int},
                              cancelled::Threads.Atomic{Bool})
    # Task is sticky by default and schedule pins it to this bootstrap thread.
    schedule(Task(() -> _cpu_row_worker!(team, lane, wake, gen, cancelled)))
    return nothing
end

# Julia delivers Ctrl-C to whatever runs on thread 1, which could kill a worker idling there and
# hang the next call. Thread 1 is in the default pool only without an interactive pool; its lane
# then has no worker, and only a caller on thread 1 uses it.
_cpu_first_worker() = Threads.threadpoolsize(:interactive) == 0 ? 2 : 1

@noinline function _cpu_start_rows!(team::_CPUStaticRows, starter::F = _cpu_pin_row_worker!) where {F}
    ccall(:jl_in_threaded_region, Cint, ()) == 0 || return false
    lanes = Threads.threadpoolsize()
    lanes <= 1 && return false
    wakes = [Base.Event(true) for _ in 1:lanes]
    gens = [Threads.Atomic{Int}(0) for _ in 1:lanes]
    errs = Any[nothing for _ in 1:lanes]
    cancelled = Threads.Atomic{Bool}(false)
    try
        Threads.@threads :static for lane in 1:lanes
            lane >= _cpu_first_worker() && starter(team, lane, wakes[lane], gens[lane], cancelled)
        end
    catch err
        cancelled[] = true
        foreach(notify, wakes)
        # An unrelated @threads loop can start between the check and bootstrap.
        if err isa ErrorException
            message = err.msg
            message isa String && message == "`@threads :static` cannot be used concurrently or nested" && return false
        end
        rethrow()
    end
    team.errors = errs
    team.gen = gens
    team.epoch = 0
    team.wake = wakes
    return true
end

function _cpu_reset_rows!(team::_CPUStaticRows)
    empty!(team.wake)
    empty!(team.gen)
    empty!(team.errors)
    team.items = 0
    team.first = 1
    team.lanes = 0
    team.epoch = 0
    team.pending[] = 0
    Base.reset(team.done)
    _cpu_store_slots!(team.slots, team.idle)
    return nothing
end

@inline _cpu_store_slots!(slots::Tuple, args::Tuple) = map((slot, arg) -> (slot[] = arg; nothing), slots, args)

# Choose the lanes of a call and return the one the caller runs itself: on a worker thread the
# lane of that thread, which would otherwise have to wait for the caller, and elsewhere the first.
function _cpu_choose_lanes!(team::_CPUStaticRows, items::Int)
    lane = Threads.threadid() - Threads.threadpoolsize(:interactive)
    threads = length(team.wake)
    team.items = items
    team.first = 1 < lane <= threads ? _cpu_first_worker() : 1
    team.lanes = min(items, threads - team.first + 1)
    return team.first <= lane < team.first + team.lanes ? lane : team.first
end

# Wake every other lane of the current epoch, retrying a lane if an exception thrown
# into this task interrupts the call. Safe to repeat. Returns the first such exception.
function _cpu_wake_lanes!(team::_CPUStaticRows, own::Int)
    caught = nothing
    lane = team.first
    while lane < team.first + team.lanes
        if lane == own
            lane += 1
            continue
        end
        try
            team.gen[lane][] = team.epoch
            notify(team.wake[lane])
            lane += 1
        catch err
            caught === nothing && (caught = err)
        end
    end
    return caught
end

# Workers write into the caller's arrays, so never return while one is still running.
# Returns the first exception thrown into this task while it waited.
function _cpu_drain_lanes!(team::_CPUStaticRows)
    caught = nothing
    while team.pending[] != 0
        try
            wait(team.done)
        catch err
            caught === nothing && (caught = err)
        end
    end
    return caught
end

function _cpu_rows!(team::_CPUStaticRows, items::Int, parallel::Bool, args::Vararg{Any,N}) where {N}
    items == 0 && return nothing
    if !parallel || items == 1 || Threads.threadpoolsize() == 1 || !trylock(team.lock)
        team.run(1, items, args...)
        return nothing
    end
    try
        if isempty(team.wake) && !_cpu_start_rows!(team)
            team.run(1, items, args...)
            return nothing
        end
        own = _cpu_choose_lanes!(team, items)
        _cpu_store_slots!(team.slots, args)
        fill!(team.errors, nothing)
        team.epoch += 1
        team.pending[] = team.lanes - 1
        caught = nothing
        failure = nothing
        woken = false
        try
            caught = _cpu_wake_lanes!(team, own)
            woken = true
            caught === nothing && _cpu_run_lane!(team, own)
        finally
            # Ctrl-C can also strike on entry to a function, before its own `try`.
            while true
                try
                    woken || (caught = _cpu_wake_lanes!(team, own))
                    woken = true
                    interrupted = _cpu_drain_lanes!(team)
                    caught === nothing && (caught = interrupted)
                    break
                catch err
                    caught === nothing && (caught = err)
                end
            end
            _cpu_store_slots!(team.slots, team.idle)
            for lane in team.first:(team.first + team.lanes - 1)
                failure === nothing && (failure = team.errors[lane])
                team.errors[lane] = nothing
            end
        end
        caught === nothing || throw(caught)
        failure === nothing || throw(failure)
    finally
        unlock(team.lock)
    end
    return nothing
end

@inline function _conv3_border(x::Array{Float32,4}, w::Array{Float32,4}, ix::Int, iy::Int, co::Int, bi::Int)
    W, H, Cin, _ = size(x)
    acc = 0.0f0
    @inbounds for ci in 1:Cin, ky in 1:3, kx in 1:3
        xx, yy = ix + kx - 2, iy + ky - 2
        v = 1 <= xx <= W && 1 <= yy <= H ? x[xx, yy, ci, bi] : 0.0f0
        acc += v * w[kx, ky, ci, co]
    end
    return acc
end

function _conv3_row_padded!(out::Array{Float32,4}, x::Array{Float32,4}, w::Array{Float32,4},
                            b::Union{Nothing,Vector{Float32}}, oy::Int, iy::Int, bi::Int, relu::Bool,
                            ::Val{S}, ::Val{Above}, ::Val{Below}) where {S,Above,Below}
    W, _, Cin, _ = size(x)
    Wout, _, Cout, _ = size(out)
    interior_end = min(Wout, fld(W - 2, S) + 1)
    @inbounds for co in 1:Cout
        bias = b === nothing ? 0.0f0 : b[co]
        if interior_end >= 2
            v = _conv3_border(x, w, 1, iy, co, bi)
            out[1, oy, co, bi] = _conv_activate(b === nothing ? v : v + bias, relu)
            for ox in (interior_end + 1):Wout
                v = _conv3_border(x, w, (ox - 1) * S + 1, iy, co, bi)
                out[ox, oy, co, bi] = _conv_activate(b === nothing ? v : v + bias, relu)
            end
            for ox in 2:interior_end
                out[ox, oy, co, bi] = 0.0f0
            end
            for ci in 1:Cin
                a1, a2, a3 = w[1, 1, ci, co], w[2, 1, ci, co], w[3, 1, ci, co]
                b1, b2, b3 = w[1, 2, ci, co], w[2, 2, ci, co], w[3, 2, ci, co]
                c1, c2, c3 = w[1, 3, ci, co], w[2, 3, ci, co], w[3, 3, ci, co]
                @simd ivdep for ox in 2:interior_end
                    ix = (ox - 1) * S + 1
                    v = out[ox, oy, co, bi]
                    v += (Above ? x[ix - 1, iy - 1, ci, bi] : 0.0f0) * a1
                    v += (Above ? x[ix,     iy - 1, ci, bi] : 0.0f0) * a2
                    v += (Above ? x[ix + 1, iy - 1, ci, bi] : 0.0f0) * a3
                    v += x[ix - 1, iy,     ci, bi] * b1
                    v += x[ix,     iy,     ci, bi] * b2
                    v += x[ix + 1, iy,     ci, bi] * b3
                    v += (Below ? x[ix - 1, iy + 1, ci, bi] : 0.0f0) * c1
                    v += (Below ? x[ix,     iy + 1, ci, bi] : 0.0f0) * c2
                    v += (Below ? x[ix + 1, iy + 1, ci, bi] : 0.0f0) * c3
                    out[ox, oy, co, bi] = v
                end
            end
            if b !== nothing || relu
                @simd for ox in 2:interior_end
                    v = out[ox, oy, co, bi]
                    out[ox, oy, co, bi] = _conv_activate(b === nothing ? v : v + bias, relu)
                end
            end
        else
            for ox in 1:Wout
                v = _conv3_border(x, w, (ox - 1) * S + 1, iy, co, bi)
                out[ox, oy, co, bi] = _conv_activate(b === nothing ? v : v + bias, relu)
            end
        end
    end
    return nothing
end

@inline function _conv3_row!(out::Array{Float32,4}, x::Array{Float32,4}, w::Array{Float32,4},
                             b::Union{Nothing,Vector{Float32}}, oy::Int, bi::Int, relu::Bool, stride::Val{S}) where {S}
    iy = (oy - 1) * S + 1
    H = size(x, 2)
    if iy == 1
        if H == 1
            _conv3_row_padded!(out, x, w, b, oy, iy, bi, relu, stride, Val(false), Val(false))
        else
            _conv3_row_padded!(out, x, w, b, oy, iy, bi, relu, stride, Val(false), Val(true))
        end
    elseif iy == H
        _conv3_row_padded!(out, x, w, b, oy, iy, bi, relu, stride, Val(true), Val(false))
    else
        _conv3_row_padded!(out, x, w, b, oy, iy, bi, relu, stride, Val(true), Val(true))
    end
    return nothing
end

function _conv3_stride2_row4!(out::Array{Float32,4}, x::Array{Float32,4}, w::Array{Float32,4},
                              b::Union{Nothing,Vector{Float32}}, oy::Int, bi::Int, relu::Bool)
    W, H, Cin, _ = size(x)
    Wout, Hout, Cout, _ = size(out)
    iy = 2 * oy - 1
    interior_end = min(Wout, fld(W - 2, 2) + 1)
    if !(1 < iy < H && interior_end >= 2)
        return _conv3_row!(out, x, w, b, oy, bi, relu, Val(2))
    end

    # Four outputs share each strided input load while preserving the tap order.
    @inbounds for first_channel in 1:4:Cout
        dst = ntuple(j -> Wout * (oy - 1 + Hout * (first_channel + j - 2 + Cout * (bi - 1))), Val(4))
        for co in first_channel:(first_channel + 3)
            bias = b === nothing ? 0.0f0 : b[co]
            v = _conv3_border(x, w, 1, iy, co, bi)
            out[1, oy, co, bi] = _conv_activate(b === nothing ? v : v + bias, relu)
            for ox in 2:interior_end
                out[ox, oy, co, bi] = 0.0f0
            end
            for ox in (interior_end + 1):Wout
                v = _conv3_border(x, w, 2 * ox - 1, iy, co, bi)
                out[ox, oy, co, bi] = _conv_activate(b === nothing ? v : v + bias, relu)
            end
        end
        for ci in 1:Cin
            src = W * (iy - 2 + H * (ci - 1 + Cin * (bi - 1)))
            weights = ntuple(Val(4)) do j
                start = 9 * (ci - 1 + Cin * (first_channel + j - 2))
                ntuple(t -> @inbounds(w[start + t]), Val(9))
            end
            @simd ivdep for ox in 2:interior_end
                ix = src + 2 * (ox - 1)
                Base.Cartesian.@nexprs 4 j -> (v_j = out[dst[j] + ox])
                Base.Cartesian.@nexprs 9 t -> begin
                    tap = x[ix + (t - 1) % 3 + ((t - 1) ÷ 3) * W]
                    Base.Cartesian.@nexprs 4 j -> (v_j += tap * weights[j][t])
                end
                Base.Cartesian.@nexprs 4 j -> (out[dst[j] + ox] = v_j)
            end
        end
        if b !== nothing || relu
            for co in first_channel:(first_channel + 3)
                bias = b === nothing ? 0.0f0 : b[co]
                @simd for ox in 2:interior_end
                    v = out[ox, oy, co, bi]
                    out[ox, oy, co, bi] = _conv_activate(b === nothing ? v : v + bias, relu)
                end
            end
        end
    end
    return nothing
end

function _conv3_rows!(lo::Int, hi::Int, out::Array{Float32,4}, x::Array{Float32,4}, w::Array{Float32,4},
                      b::Union{Nothing,Vector{Float32}}, stride::Int, relu::Bool)
    Hout = size(out, 2)
    group_four = stride == 2 && size(out, 3) % 4 == 0
    for row in lo:hi
        bi, oy = divrem(row - 1, Hout)
        if stride == 1
            _conv3_row!(out, x, w, b, oy + 1, bi + 1, relu, Val(1))
        elseif group_four
            _conv3_stride2_row4!(out, x, w, b, oy + 1, bi + 1, relu)
        else
            _conv3_row!(out, x, w, b, oy + 1, bi + 1, relu, Val(2))
        end
    end
    return nothing
end

const _CONV3_ROWS = _CPUStaticRows(_conv3_rows!,
    (Ref(_CPU_EMPTY_IMAGE), Ref(_CPU_EMPTY_IMAGE), Ref(_CPU_EMPTY_IMAGE),
     Ref{Union{Nothing,Vector{Float32}}}(nothing), Ref(1), Ref(false)))

function _conv2d_3x3_direct!(out::Array{Float32,4}, x::Array{Float32,4}, w::Array{Float32,4},
                             b::Union{Nothing,Vector{Float32}}, stride::Int, relu::Bool)
    _cpu_rows!(_CONV3_ROWS, size(out, 2) * size(out, 4), length(out) * size(x, 3) >= 32_768,
               out, x, w, b, stride, relu)
    return out
end

function conv2d!(out::Array{Float32,4}, x::Array{Float32,4}, w::Array{Float32,4},
                 b::Union{Nothing,Vector{Float32}}, scratch::Vector{Float32};
                 stride::Tuple{Int,Int}=(1, 1), padding::Tuple{Int,Int}=(0, 0),
                 dilation::Tuple{Int,Int}=(1, 1), relu::Bool=false, tile_positions::Int=256)
    W, H, Cin, B = size(x)
    KW, KH, weight_cin, Cout = size(w)
    Cin == weight_cin || throw(DimensionMismatch("input and weight channel counts differ"))
    Cin > 0 && Cout > 0 || throw(ArgumentError("convolution channel counts must be positive"))
    Wout, Hout = conv2d_out_size(W, H, KW, KH; stride, padding, dilation)
    size(out) == (Wout, Hout, Cout, B) || throw(DimensionMismatch("incorrect convolution output shape"))
    _check_channel_vector(b, Cout, "bias")
    tile_positions > 0 || throw(ArgumentError("tile_positions must be positive"))
    if KW == KH == 1 && stride == (1, 1) && padding == (0, 0) && dilation == (1, 1)
        return _conv2d_pointwise!(out, x, w, b, relu)
    end
    if KW == KH == 3 && padding == (1, 1) && dilation == (1, 1) && (stride == (1, 1) || stride == (2, 2))
        return _conv2d_3x3_direct!(out, x, w, b, stride[1], relu)
    end
    return _conv2d_tiled!(out, x, w, b, scratch, stride, padding, dilation, relu, tile_positions)
end

function linear!(out::AbstractMatrix{Float32}, x::AbstractMatrix{Float32}, w::AbstractMatrix{Float32},
                 b::Union{Nothing,AbstractVector{Float32}}; relu::Bool=false)
    Base.require_one_based_indexing(out, x, w)
    Dout, Din = size(w)
    size(x, 1) == Din || throw(DimensionMismatch("linear input width and weight width differ"))
    size(out) == (Dout, size(x, 2)) || throw(DimensionMismatch("incorrect linear output shape"))
    _check_channel_vector(b, Dout, "bias")
    LinearAlgebra.mul!(out, w, x)
    if b !== nothing || relu
        @inbounds for j in axes(out, 2), i in axes(out, 1)
            v = out[i, j]
            b === nothing || (v += b[i])
            out[i, j] = _conv_activate(v, relu)
        end
    end
    return out
end
