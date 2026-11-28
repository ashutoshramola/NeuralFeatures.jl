mutable struct HeaderCursor{B<:AbstractVector{UInt8}}
    bytes::B
    pos::Int
    last::Int
end

@inline _peek(p::HeaderCursor) = p.pos <= p.last ? p.bytes[p.pos] : 0x00

@inline function _consume!(p::HeaderCursor, byte::UInt8)
    _peek(p) == byte || return false
    p.pos += 1
    return true
end

@inline _header_error(p::HeaderCursor, reason::Symbol, message::String, tensor) =
    _fail(reason, message, p.pos, tensor)

function _whitespace!(p::HeaderCursor)
    while _peek(p) in (0x20, 0x09, 0x0a, 0x0d)
        p.pos += 1
    end
    return nothing
end

function _expect!(p::HeaderCursor, byte::UInt8, message::String, tensor)
    _consume!(p, byte) || _header_error(p, :invalid_json, message, tensor)
    return nothing
end

function _hex_quad!(p::HeaderCursor, tensor)
    value = 0
    for _ in 1:4
        byte = _peek(p)
        digit = if 0x30 <= byte <= 0x39
            Int(byte - 0x30)
        elseif 0x41 <= byte <= 0x46
            Int(byte - 0x41) + 10
        elseif 0x61 <= byte <= 0x66
            Int(byte - 0x61) + 10
        else
            _header_error(p, :invalid_escape, "expected four hexadecimal digits", tensor)
        end
        value = 16 * value + digit
        p.pos += 1
    end
    return value
end

function _unicode_escape!(out::IOBuffer, p::HeaderCursor, tensor)
    start = p.pos
    codepoint = _hex_quad!(p, tensor)
    if 0xd800 <= codepoint <= 0xdbff
        if !(_consume!(p, 0x5c) && _consume!(p, 0x75))
            _header_error(p, :invalid_escape, "expected a low surrogate escape", tensor)
        end
        low_start = p.pos
        low = _hex_quad!(p, tensor)
        0xdc00 <= low <= 0xdfff ||
            _fail(:invalid_escape, "expected a low surrogate", low_start, tensor)
        codepoint = 0x10000 + ((codepoint - 0xd800) << 10) + (low - 0xdc00)
    elseif 0xdc00 <= codepoint <= 0xdfff
        _fail(:invalid_escape, "unexpected low surrogate", start, tensor)
    end
    write(out, Char(codepoint))
    return nothing
end

function _escape!(out::IOBuffer, p::HeaderCursor, tensor)
    byte = _peek(p)
    p.pos <= p.last || _header_error(p, :invalid_escape, "incomplete string escape", tensor)
    p.pos += 1
    if byte == 0x75  # u
        _unicode_escape!(out, p, tensor)
        return nothing
    end
    decoded = if byte in (0x22, 0x5c, 0x2f)  # quote, backslash, slash
        byte
    elseif byte == 0x62  # b
        0x08
    elseif byte == 0x66  # f
        0x0c
    elseif byte == 0x6e  # n
        0x0a
    elseif byte == 0x72  # r
        0x0d
    elseif byte == 0x74  # t
        0x09
    else
        _fail(:invalid_escape, "unknown string escape", p.pos - 1, tensor)
    end
    write(out, decoded)
    return nothing
end

function _string!(p::HeaderCursor, tensor)
    start = p.pos
    _expect!(p, 0x22, "expected a JSON string", tensor)
    out = IOBuffer()
    while p.pos <= p.last
        byte = _peek(p)
        p.pos += 1
        if byte == 0x22
            value = String(take!(out))
            isvalid(value) || _fail(:invalid_utf8, "invalid UTF-8 in string", start, tensor)
            return value
        elseif byte == 0x5c
            _escape!(out, p, tensor)
        elseif byte < 0x20
            _fail(:invalid_json, "unescaped control byte in string", p.pos - 1, tensor)
        else
            write(out, byte)
        end
    end
    _fail(:invalid_json, "unterminated JSON string", start, tensor)
end

@inline _is_digit(byte::UInt8) = 0x30 <= byte <= 0x39

function _integer!(p::HeaderCursor, tensor)
    first = _peek(p)
    _is_digit(first) || _header_error(p, :invalid_integer, "expected an unsigned decimal integer", tensor)
    p.pos += 1
    next = _peek(p)
    if first == 0x30 && _is_digit(next)
        _header_error(p, :invalid_integer, "leading zero in integer", tensor)
    end
    value = Int(first - 0x30)
    while _is_digit(next)
        digit = Int(next - 0x30)
        value <= (typemax(Int) - digit) ÷ 10 ||
            _header_error(p, :invalid_integer, "integer exceeds the supported range", tensor)
        value = 10 * value + digit
        p.pos += 1
        next = _peek(p)
    end
    if next in (0x2e, 0x65, 0x45)  # decimal point or exponent
        _header_error(p, :invalid_integer, "expected an integer without a fraction or exponent", tensor)
    end
    return value
end

function _integers!(p::HeaderCursor, tensor::String, limit::Int, limit_reason::Symbol)
    _expect!(p, 0x5b, "expected a JSON array", tensor)
    _whitespace!(p)
    values = Int[]
    _consume!(p, 0x5d) && return values
    while true
        length(values) < limit || _header_error(p, limit_reason, "too many array elements", tensor)
        push!(values, _integer!(p, tensor))
        _whitespace!(p)
        _consume!(p, 0x5d) && return values
        _expect!(p, 0x2c, "expected a comma or closing bracket", tensor)
        _whitespace!(p)
        _peek(p) == 0x5d && _header_error(p, :invalid_json, "trailing comma in array", tensor)
    end
end

function _colon!(p::HeaderCursor, tensor)
    _whitespace!(p)
    _expect!(p, 0x3a, "expected a colon after the object key", tensor)
    _whitespace!(p)
    return nothing
end

function _end_object!(p::HeaderCursor, tensor)
    _whitespace!(p)
    _consume!(p, 0x7d) && return true
    _expect!(p, 0x2c, "expected a comma or closing brace", tensor)
    _whitespace!(p)
    _peek(p) == 0x7d && _header_error(p, :invalid_json, "trailing comma in object", tensor)
    return false
end

function _metadata!(p::HeaderCursor)
    _expect!(p, 0x7b, "expected a metadata object", nothing)
    _whitespace!(p)
    result = Dict{String,String}()
    _consume!(p, 0x7d) && return result
    while true
        key_start = p.pos
        key = _string!(p, nothing)
        haskey(result, key) && _fail(:duplicate_key, "duplicate metadata key $(repr(key))", key_start)
        _colon!(p, nothing)
        result[key] = _string!(p, nothing)
        _end_object!(p, nothing) && return result
    end
end

function _dtype(code::String, offset::Int, tensor::String)
    code == "F16" && return (:F16, Float16)
    code == "F32" && return (:F32, Float32)
    code == "F64" && return (:F64, Float64)
    code == "I64" && return (:I64, Int64)
    code == "U8" && return (:U8, UInt8)
    _fail(:unsupported_dtype, "unsupported dtype $(repr(code))", offset, tensor)
end

function _descriptor!(p::HeaderCursor, tensor::String)
    start = p.pos
    _consume!(p, 0x7b) || _header_error(p, :invalid_descriptor, "expected a tensor descriptor object", tensor)
    _whitespace!(p)
    fields = Set{String}()
    code = ""
    code_start = start
    dims = Int[]
    offsets = (0, 0)
    if !_consume!(p, 0x7d)
        while true
            key_start = p.pos
            key = _string!(p, tensor)
            key in fields && _fail(:duplicate_key, "duplicate descriptor field $(repr(key))", key_start, tensor)
            push!(fields, key)
            _colon!(p, tensor)
            if key == "dtype"
                code_start = p.pos
                code = _string!(p, tensor)
            elseif key == "shape"
                dims = _integers!(p, tensor, 16, :rank_limit_exceeded)
            elseif key == "data_offsets"
                values = _integers!(p, tensor, 2, :invalid_offsets)
                length(values) == 2 || _header_error(p, :invalid_offsets, "expected two data offsets", tensor)
                offsets = (values[1], values[2])
            else
                _fail(:invalid_descriptor, "unknown descriptor field $(repr(key))", key_start, tensor)
            end
            _end_object!(p, tensor) && break
        end
    end
    length(fields) == 3 || _fail(:invalid_descriptor, "descriptor must contain dtype, shape, and data_offsets", start, tensor)
    dtype, element_type = _dtype(code, code_start, tensor)
    return TensorDescriptor(tensor, dtype, element_type, Tuple(dims), Tuple(Iterators.reverse(dims)), offsets)
end

function _parse_header(bytes::AbstractVector{UInt8}, start::Int, last::Int)
    isvalid(String, view(bytes, start:last)) || _fail(:invalid_utf8, "header is not valid UTF-8", start)
    p = HeaderCursor(bytes, start, last)
    _expect!(p, 0x7b, "header must begin with a JSON object", nothing)
    _whitespace!(p)
    metadata = Dict{String,String}()
    tensors = Dict{String,TensorDescriptor}()
    names = String[]
    has_metadata = false
    if !_consume!(p, 0x7d)
        while true
            key_start = p.pos
            key = _string!(p, nothing)
            if key == "__metadata__"
                has_metadata && _fail(:duplicate_key, "duplicate __metadata__ key", key_start)
                _colon!(p, nothing)
                metadata = _metadata!(p)
                has_metadata = true
            else
                haskey(tensors, key) && _fail(:duplicate_key, "duplicate tensor name", key_start, key)
                _colon!(p, key)
                tensors[key] = _descriptor!(p, key)
                push!(names, key)
            end
            _end_object!(p, nothing) && break
        end
    end
    while p.pos <= p.last
        _consume!(p, 0x20) || _header_error(p, :invalid_header_padding, "expected ASCII space padding", nothing)
    end
    return metadata, tensors, names
end
