module SafeTensors

import Mmap

struct SafeTensorsError <: Exception
    reason::Symbol
    message::String
    offset::Union{Nothing,Int}
    tensor::Union{Nothing,String}
end

function Base.showerror(io::IO, e::SafeTensorsError)
    print(io, "SafeTensors error (", e.reason, "): ", e.message)
    e.offset === nothing || print(io, " at byte ", e.offset)
    e.tensor === nothing || print(io, " for tensor ", repr(e.tensor))
    return nothing
end

@noinline _fail(reason::Symbol, message::String, offset::Union{Nothing,Int}=nothing,
                tensor::Union{Nothing,String}=nothing) =
    throw(SafeTensorsError(reason, message, offset, tensor))

struct TensorDescriptor
    name::String
    dtype::Symbol
    eltype::DataType
    shape::Tuple{Vararg{Int}}
    julia_shape::Tuple{Vararg{Int}}
    data_offsets::Tuple{Int,Int}
end

struct MappedTensor{T,N,A<:AbstractArray{T,N}} <: AbstractArray{T,N}
    data::A
    buffer::Vector{UInt8}
end

Base.size(t::MappedTensor) = size(t.data)
Base.IndexStyle(::Type{MappedTensor{T,N,A}}) where {T,N,A} = Base.IndexStyle(A)
@inline Base.getindex(t::MappedTensor, indices...) = getindex(t.data, indices...)
Base.axes(t::MappedTensor) = axes(t.data)
Base.strides(t::MappedTensor) = strides(t.data)
Base.elsize(::Type{<:MappedTensor{T}}) where {T} = sizeof(T)
Base.elsize(t::MappedTensor) = Base.elsize(typeof(t))
Base.parent(t::MappedTensor) = t.data

struct SafeTensorsFile
    path::String
    buffer::Vector{UInt8}
    data_start::Int
    metadata::Dict{String,String}
    tensors::Dict{String,TensorDescriptor}
    names::Vector{String}
end

include("header.jl")

function _map_file(path::String)
    return open(path, "r") do io
        file_bytes = filesize(io)
        file_bytes >= 8 || _fail(:truncated_file, "file is shorter than the header length prefix")
        file_bytes < typemax(Int) || _fail(:integer_overflow, "file and one-past-end offset do not fit in Int")

        prefix = read(io, 8)
        length(prefix) == 8 || _fail(:truncated_file, "incomplete header length prefix")
        header_len = zero(UInt64)
        for i in 1:8
            header_len |= UInt64(prefix[i]) << (8 * (i - 1))
        end
        0 < header_len <= UInt64(100_000_000) ||
            _fail(:invalid_header_size, "header length must be between 1 and 100000000 bytes", 1)
        header_len <= UInt64(file_bytes - 8) ||
            _fail(:truncated_header, "header extends past end of file", 9)

        buffer = Mmap.mmap(io, Vector{UInt8}, (Int(file_bytes),), 0; grow=false)
        return buffer, Base.checked_add(8, Int(header_len))
    end
end

function _expected_bytes(desc::TensorDescriptor)
    any(iszero, desc.shape) && return 0
    count = sizeof(desc.eltype)
    try
        for dim in desc.shape
            count = Base.checked_mul(count, dim)
        end
    catch err
        err isa OverflowError || rethrow()
        _fail(:integer_overflow, "tensor byte length does not fit in Int", nothing, desc.name)
    end
    return count
end

function _validate_spans(tensors::Dict{String,TensorDescriptor}, data_start::Int, data_len::Int)
    spans = collect(values(tensors))
    for desc in spans
        start, stop = desc.data_offsets
        0 <= start <= stop <= data_len ||
            _fail(:invalid_offsets, "tensor offsets are outside the data section or reversed", nothing, desc.name)
        stop - start == _expected_bytes(desc) ||
            _fail(:byte_length_mismatch, "tensor span length disagrees with dtype and shape",
                  data_start + start, desc.name)
    end

    # Sort empty spans before nonempty spans with the same start.
    sort!(spans; by = desc -> desc.data_offsets)
    cursor = 0
    for desc in spans
        start, stop = desc.data_offsets
        start < cursor && _fail(:data_overlap, "tensor spans overlap", data_start + start, desc.name)
        start > cursor && _fail(:data_gap, "gap before tensor span", data_start + cursor, desc.name)
        cursor = stop
    end
    cursor == data_len || _fail(:trailing_data, "unclaimed bytes at end of data section", data_start + cursor)
    return nothing
end

"""
    load_safetensors(path) -> SafeTensorsFile

Validate and memory-map a little-endian SafeTensors file. Keep the underlying
file immutable while any mapping or tensor view is live. Error offsets, when
available, are one-based file byte positions.
"""
function load_safetensors(path::AbstractString)
    Base.ENDIAN_BOM == 0x04030201 || _fail(:unsupported_endianness, "a little-endian host is required")
    filename = String(path)
    buffer, header_last = _map_file(filename)
    data_start = Base.checked_add(header_last, 1)
    metadata, tensors, names = _parse_header(buffer, 9, header_last)
    _validate_spans(tensors, data_start, length(buffer) - header_last)
    return SafeTensorsFile(filename, buffer, data_start, metadata, tensors, names)
end

"""Return the tensor names in header order."""
tensor_names(sf::SafeTensorsFile) = copy(sf.names)

"""Return the validated descriptor for `name`."""
function tensor_info(sf::SafeTensorsFile, name::AbstractString)
    key = String(name)
    desc = get(sf.tensors, key, nothing)
    desc === nothing && _fail(:missing_tensor, "tensor is absent from the file", nothing, key)
    return desc
end

"""Return a copy of the file's string metadata."""
metadata(sf::SafeTensorsFile) = copy(sf.metadata)

function _byte_range(sf::SafeTensorsFile, desc::TensorDescriptor)
    start, stop = desc.data_offsets
    return (sf.data_start + start):(sf.data_start - 1 + stop)
end

function _read_tensor(::Type{T}, shape::NTuple{N,Int}, buffer::Vector{UInt8}, bytes::UnitRange{Int}) where {T,N}
    data = Array{T,N}(undef, shape)
    if !isempty(bytes)
        # Copy bytes into naturally aligned storage, including for unaligned source offsets.
        copyto!(reinterpret(UInt8, vec(data)), 1, buffer, first(bytes), length(bytes))
    end
    return data
end

# Dispatch over the parser's finite rank and dtype ranges. Each selected kernel
# sees a concrete element type and shape even when the name is supplied at runtime.
function _tensor_for_rank(operation::F, ::Type{T}, shape::Tuple{Vararg{Int}},
                          buffer::Vector{UInt8}, bytes::UnitRange{Int}) where {F,T}
    rank = length(shape)
    Base.Cartesian.@nif 18 (i -> rank == i - 1) (
        i -> operation(T, shape::NTuple{i - 1,Int}, buffer, bytes)
    ) (i -> _fail(:rank_limit_exceeded, "tensor rank exceeds 16"))
end

function _tensor_data(operation::F, sf::SafeTensorsFile, desc::TensorDescriptor) where {F}
    bytes = _byte_range(sf, desc)
    shape = desc.julia_shape
    buffer = sf.buffer
    T = desc.eltype
    T === Float16 && return _tensor_for_rank(operation, Float16, shape, buffer, bytes)
    T === Float32 && return _tensor_for_rank(operation, Float32, shape, buffer, bytes)
    T === Float64 && return _tensor_for_rank(operation, Float64, shape, buffer, bytes)
    T === Int64 && return _tensor_for_rank(operation, Int64, shape, buffer, bytes)
    T === UInt8 && return _tensor_for_rank(operation, UInt8, shape, buffer, bytes)
    _fail(:unsupported_dtype, "unsupported tensor element type", nothing, desc.name)
end

"""Read `name` into an owning Julia array with reversed dimensions."""
function read_tensor(sf::SafeTensorsFile, name::AbstractString)
    return _tensor_data(_read_tensor, sf, tensor_info(sf, name))
end

@inline function _is_aligned(buffer::Vector{UInt8}, bytes::UnitRange{Int}, element_size::Int)
    (element_size == 1 || isempty(bytes)) && return true
    return GC.@preserve buffer iszero(UInt(pointer(buffer, first(bytes))) % element_size)
end

function _view_tensor(::Type{T}, shape::NTuple{N,Int}, buffer::Vector{UInt8}, bytes::UnitRange{Int}) where {T,N}
    if _is_aligned(buffer, bytes, sizeof(T))
        return MappedTensor(reshape(reinterpret(T, view(buffer, bytes)), shape), buffer)
    end
    return MappedTensor(_read_tensor(T, shape, buffer, bytes), buffer)
end

"""
Return a read-only tensor in Julia dimension order. Aligned payloads share the
file mapping. Unaligned payloads are copied into aligned storage.
"""
function view_tensor(sf::SafeTensorsFile, name::AbstractString)
    return _tensor_data(_view_tensor, sf, tensor_info(sf, name))
end

end # module SafeTensors
